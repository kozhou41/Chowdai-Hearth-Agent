use std::fs;
use std::io::Write;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::manifest::Manifest;
use crate::{Result, Stats, ffi};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Precision {
    Fp32 = 0,
    Fp16 = 1,
    Bf16 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Operation {
    PolicyValue,
    Value,
    Delta,
    Clock,
}

impl Operation {
    /// Value first, then padded policy logits or the delta advantage.
    pub fn stride(self) -> usize {
        match self {
            Self::PolicyValue => 65,
            Self::Value => 1,
            Self::Delta => 2,
            Self::Clock => 8,
        }
    }
}

#[derive(Clone)]
pub struct Engine(Arc<EngineHandle>);
struct EngineHandle {
    raw: NonNull<ffi::HpEngine>,
}

/// Clones pin one immutable generation even if its caller loads a replacement.
#[derive(Clone)]
pub struct Model(Arc<Generation>);
struct Generation {
    model: NonNull<ffi::HpModel>,
    slim_config_id: u64,
    vocab_size: usize,
    _engine: Engine,
}

// The shim serializes graph/stream mutation. CPU staging is per run and the
// shared buffer pool is synchronized. Arc pins the handles through each call.
unsafe impl Send for EngineHandle {}
unsafe impl Sync for EngineHandle {}
unsafe impl Send for Generation {}
unsafe impl Sync for Generation {}

impl Drop for Generation {
    fn drop(&mut self) {
        // The owning engine drops only after the native model is gone.
        if let Err(e) = unsafe { ffi::check(|err| ffi::hp_model_release(self.model.as_ptr(), err)) }
        {
            let _ = writeln!(std::io::stderr(), "hp_model_release failed: {e}");
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        if let Err(e) = unsafe { ffi::check(|err| ffi::hp_engine_release(self.raw.as_ptr(), err)) }
        {
            let _ = writeln!(std::io::stderr(), "hp_engine_release failed: {e}");
        }
    }
}

impl Engine {
    pub fn new(device: i32) -> Result<Self> {
        let mut raw = ptr::null_mut();
        unsafe { ffi::check(|e| ffi::hp_engine_create(device, &mut raw, e))? };
        Ok(Self(Arc::new(EngineHandle {
            raw: NonNull::new(raw).ok_or("hp_engine_create returned a null handle")?,
        })))
    }

    pub fn load(&self, directory: impl AsRef<Path>) -> Result<Model> {
        let directory = directory.as_ref();
        let manifest: Manifest =
            serde_json::from_slice(&fs::read(directory.join("manifest.json"))?)?;
        let config = manifest.config()?;
        let weights = fs::read(directory.join("weights.bin"))?;
        self.load_weights(&manifest, &config, &weights)
    }

    fn load_weights(
        &self,
        manifest: &Manifest,
        config: &ffi::Config,
        weights: &[u8],
    ) -> Result<Model> {
        let tensors = manifest.descriptors(weights)?;
        let mut raw = ptr::null_mut();
        // All descriptors borrow this manifest. The shim copies to CUDA before returning.
        unsafe {
            ffi::check(|e| {
                ffi::hp_model_load(
                    self.0.raw.as_ptr(),
                    config,
                    tensors.as_ptr(),
                    tensors.len(),
                    weights.as_ptr(),
                    weights.len(),
                    &mut raw,
                    e,
                )
            })?;
        }
        Ok(Model(Arc::new(Generation {
            model: NonNull::new(raw).ok_or("hp_model_load returned a null handle")?,
            slim_config_id: manifest.slim_config_id,
            vocab_size: config.vocab_size as usize,
            _engine: self.clone(),
        })))
    }

    /// Timing counters for this engine and allocator bytes for its CUDA device.
    pub fn stats(&self) -> Result<Stats> {
        let mut stats = Stats::default();
        unsafe { ffi::check(|e| ffi::hp_get_stats(self.0.raw.as_ptr(), &mut stats, e))? };
        Ok(stats)
    }

    pub fn reset_stats(&self) -> Result<()> {
        unsafe { ffi::check(|e| ffi::hp_reset_stats(self.0.raw.as_ptr(), e)) }
    }
}

impl Model {
    pub const DEFAULT_TIE_MARGIN: f64 = 0.00025;

    pub fn slim_config_id(&self) -> u64 {
        self.0.slim_config_id
    }

    pub fn vocab_size(&self) -> usize {
        self.0.vocab_size
    }

    /// Infer one HPB1 payload. `rows` counts root/EOT pairs for delta.
    /// Output is row-major and valid after a successful synchronous return.
    pub fn infer(
        &self,
        op: Operation,
        precision: Precision,
        margin: f64,
        rows: usize,
        input: &[u8],
        output: &mut [f32],
    ) -> Result<()> {
        if !(1..=1024).contains(&rows) || output.len() != rows * op.stride() {
            return Err("invalid row count or output capacity".into());
        }
        if input.is_empty() || !margin.is_finite() || margin < 0.0 {
            return Err("empty payload or invalid tie margin".into());
        }
        let batch = ffi::Batch {
            data: input.as_ptr(),
            nbytes: input.len(),
            rows,
            precision: precision as i32,
            flags: 0,
            margin,
            output: output.as_mut_ptr(),
            output_len: output.len(),
        };
        let infer = match op {
            Operation::PolicyValue => ffi::hp_infer_policy_value,
            Operation::Value => ffi::hp_infer_value,
            Operation::Delta => ffi::hp_infer_delta,
            Operation::Clock => ffi::hp_infer_clock,
        };
        // Input and output slices cannot alias or be released until sync.
        unsafe { ffi::check(|e| infer(self.0.model.as_ptr(), &batch, e)) }
    }

    /// Queue an HPB1 payload, retaining ownership of the snapshot and model.
    /// For eager FP32 policy, stride is 1 + max(64, number of actions).
    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &self,
        op: Operation,
        precision: Precision,
        margin: f64,
        rows: usize,
        input: Vec<u8>,
        stride: usize,
        eager: bool,
    ) -> Result<Pending> {
        self.prepare(op, precision, margin, rows, input, stride, eager)?
            .launch(false)
    }

    /// Validate and pack HPB1 rows for a later launch.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        op: Operation,
        precision: Precision,
        margin: f64,
        rows: usize,
        input: Vec<u8>,
        stride: usize,
        eager: bool,
    ) -> Result<Prepared> {
        self.prepare_rows(op, precision, margin, rows, input, stride, eager, 0)
    }

    /// Pack prevalidated server rows for a later launch.
    ///
    /// # Safety
    /// All HPB1 features, indices and action pointers must have passed wire
    /// validation for this generation.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_validated(
        &self,
        op: Operation,
        precision: Precision,
        margin: f64,
        rows: usize,
        input: Vec<u8>,
        stride: usize,
        eager: bool,
        paired_tokens: bool,
    ) -> Result<Prepared> {
        let mut flags = ffi::HP_BATCH_TRUSTED_VALIDATED;
        if paired_tokens {
            flags |= ffi::HP_BATCH_PAIRED_TOKENS;
        }
        self.prepare_rows(op, precision, margin, rows, input, stride, eager, flags)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_rows(
        &self,
        op: Operation,
        precision: Precision,
        margin: f64,
        rows: usize,
        input: Vec<u8>,
        stride: usize,
        eager: bool,
        flags: u32,
    ) -> Result<Prepared> {
        if !(1..=1024).contains(&rows)
            || !(op.stride()..=1 + (64 << 20) / 34).contains(&stride)
            || (stride != op.stride() && !(eager && op == Operation::PolicyValue))
            || stride * rows > (64 << 20) / size_of::<f32>()
        {
            return Err("invalid row count or output stride".into());
        }
        let mut output = vec![0.; stride * rows];
        let batch = ffi::Batch {
            data: input.as_ptr(),
            nbytes: input.len(),
            rows,
            precision: precision as i32,
            flags,
            margin,
            output: output.as_mut_ptr(),
            output_len: output.len(),
        };
        let mut raw = ptr::null_mut();
        // The descriptor is copied. Neither allocation is exposed or moved
        // until the native handle is released or the final poll succeeds.
        unsafe {
            ffi::check(|e| {
                ffi::hp_prepare(
                    self.0.model.as_ptr(),
                    &batch,
                    op as i32,
                    eager as i32,
                    &mut raw,
                    e,
                )
            })?
        };
        Ok(Prepared {
            raw: Some(NonNull::new(raw).ok_or("hp_prepare returned a null handle")?),
            _model: self.clone(),
            _input: input,
            output,
        })
    }
}

/// Packed rows and the allocations borrowed by native code through any FP32 retry.
pub struct Prepared {
    raw: Option<NonNull<ffi::HpPrepared>>,
    _model: Model,
    _input: Vec<u8>,
    output: Vec<f32>,
}

// The handle is exclusively owned. Its CPU buffers and model can move
// between threads, and native launch installs the engine's stream guard.
unsafe impl Send for Prepared {}

impl Prepared {
    pub fn launch(mut self, overlap_streams: bool) -> Result<Pending> {
        // hp_launch consumes the native handle even on failure. Keep both
        // borrowed allocations alive until it returns or Pending is released.
        let prepared = self.raw.take().unwrap();
        let mut raw = ptr::null_mut();
        unsafe {
            ffi::check(|e| ffi::hp_launch(prepared.as_ptr(), overlap_streams as i32, &mut raw, e))?
        };
        Ok(Pending {
            raw: NonNull::new(raw).ok_or("hp_launch returned a null handle")?,
            prepared: self,
            finished: false,
        })
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        if let Some(raw) = self.raw
            && let Err(e) = unsafe { ffi::check(|e| ffi::hp_prepared_release(raw.as_ptr(), e)) }
        {
            let _ = writeln!(std::io::stderr(), "hp_prepared_release failed: {e}");
        }
    }
}

pub struct Pending {
    raw: NonNull<ffi::HpPending>,
    prepared: Prepared,
    finished: bool,
}

impl Pending {
    /// Wait on the final CUDA event, including any FP32 retry.
    pub fn wait(mut self) -> Result<(Vec<f32>, Stats)> {
        if self.finished {
            return Err("submission already completed".into());
        }
        let mut stats = Stats::default();
        unsafe { ffi::check(|e| ffi::hp_wait(self.raw.as_ptr(), &mut stats, e))? };
        Ok((std::mem::take(&mut self.prepared.output), stats))
    }

    /// None indicates work in flight, including any FP32 retry.
    pub fn poll(&mut self) -> Result<Option<(Vec<f32>, Stats)>> {
        if self.finished {
            return Err("submission already completed".into());
        }
        let mut stats = Stats::default();
        let mut ready = 0;
        self.finished = true;
        unsafe {
            ffi::check(|e| ffi::hp_poll(self.raw.as_ptr(), &mut ready, &mut stats, e))?;
        }
        if ready == 0 {
            self.finished = false;
            return Ok(None);
        }
        Ok(Some((std::mem::take(&mut self.prepared.output), stats)))
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if let Err(e) = unsafe { ffi::check(|e| ffi::hp_pending_release(self.raw.as_ptr(), e)) } {
            let _ = writeln!(std::io::stderr(), "hp_pending_release failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};

    // A one-wide, single-layer v3 model without checkpoint or exporter dependencies.
    fn tiny_model(engine: &Engine) -> Model {
        let mut weights = Vec::new();
        let mut tensors = Vec::new();
        let mut add = |name: &str, shape: &[usize]| {
            let offset = weights.len().next_multiple_of(64);
            let nbytes = 4 * shape.iter().product::<usize>();
            weights.resize(offset, 0u8);
            let value = if name == "dense_std" { 1f32 } else { 0f32 };
            weights.extend(value.to_le_bytes().repeat(nbytes / 4));
            tensors.push(json!({"name":name, "shape":shape, "dtype":"float32",
                "offset":offset, "nbytes":nbytes}));
        };
        add("card_delta.weight", &[2, 1]);
        add("sem_emb", &[2, 1]);
        add("comp_role_emb.weight", &[8, 1]);
        add("zone_emb.weight", &[9, 1]);
        add("slot_emb.weight", &[256, 1]);
        add("plan_tokens", &[1, 1, 1]);
        add("dense_mean", &[128]);
        add("dense_std", &[128]);
        for (name, size) in [
            ("sem_norm", 1),
            ("state_blocks.0.attn_norm", 1),
            ("state_blocks.0.ffn_norm", 1),
            ("state_norm", 1),
            ("value_head.0", 2),
        ] {
            add(&format!("{name}.weight"), &[size]);
            add(&format!("{name}.bias"), &[size]);
        }
        for (name, input, output) in [
            ("sem_proj", 1, 1),
            ("comp_proj", 1, 1),
            ("cls_proj", 131, 1),
            ("zone_attr_proj", 44, 1),
            ("tok_proj", 1, 1),
            ("state_blocks.0.attn.qkv", 1, 3),
            ("state_blocks.0.attn.out", 1, 1),
            ("state_blocks.0.ffn.0", 1, 1),
            ("state_blocks.0.ffn.3", 1, 1),
            ("pol_act", 20, 1),
            ("pol_head1", 3, 1),
            ("pol_head2", 1, 1),
            ("value_head.2", 2, 1),
            ("value_head.5", 1, 3),
        ] {
            add(&format!("{name}.weight"), &[output, input]);
            add(&format!("{name}.bias"), &[output]);
        }
        let manifest: Manifest = serde_json::from_value(json!({
            "format_version": 1, "slim_config_id": 1, "vocab": {"card": 1},
            "config": {"arch_version": 3, "history_mode": "none", "dense_dim": 128,
                "tok_attr_dim": 44, "max_comp": 6, "n_heads": 1, "state_layers": 1,
                "use_delta_head": false, "delta_arch": 1},
            "weights_sha256": format!("{:x}", Sha256::digest(&weights)), "tensors": tensors
        }))
        .unwrap();
        engine
            .load_weights(&manifest, &manifest.config().unwrap(), &weights)
            .unwrap()
    }

    #[test]
    fn prepared_drop_and_failed_launch_release_the_generation() {
        let engine = Engine::new(0).unwrap();
        let model = tiny_model(&engine);
        let generation = Arc::downgrade(&model.0);

        // Packing succeeds, then the missing delta head fails inside launch.
        let pair = vec![0; 2 * (4 + 128) * 4];
        let delta = model
            .prepare(Operation::Delta, Precision::Fp32, 0., 1, pair, 2, false)
            .unwrap();
        let Err(error) = delta.launch(true) else {
            panic!("expected a missing delta head");
        };
        assert!(error.to_string().contains("delta head"), "{error}");
        assert_eq!(generation.strong_count(), 1);

        let prepare = || {
            let row = vec![0; (4 + 128) * 4];
            model
                .prepare(Operation::Value, Precision::Fp32, 0., 1, row, 1, false)
                .unwrap()
        };
        // Cancel an in-flight copy to seed the pinned buffer pool, then
        // repeatedly abandon packed rows before they reach the GPU.
        drop(prepare().launch(true).unwrap());
        let before = engine.stats().unwrap().cuda_allocated;
        for _ in 0..8 {
            drop(prepare());
        }
        assert_eq!(engine.stats().unwrap().cuda_allocated, before);
        assert_eq!(prepare().launch(true).unwrap().wait().unwrap().0, [0.]);
        let prepared = prepare();
        drop(model);
        assert!(generation.upgrade().is_some());
        std::thread::spawn(move || drop(prepared)).join().unwrap();
        assert!(generation.upgrade().is_none());
        assert!(engine.stats().unwrap().cuda_allocated < before);
    }

    #[test]
    fn invalid_device_cannot_wrap_to_a_valid_index() {
        for index in [-1, 65_536, i32::MAX] {
            assert!(Engine::new(index).is_err());
        }
    }

    #[test]
    fn engine_clone_outlives_original() {
        let engine = Engine::new(0).unwrap();
        let lease = engine.clone();
        drop(engine);
        std::thread::spawn(move || {
            lease.reset_stats().unwrap();
            assert_eq!(lease.stats().unwrap().replays, 0);
        })
        .join()
        .unwrap();
    }
}
