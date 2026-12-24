//! Mirrors cpp/engine.h.
use std::ffi::{CStr, c_char};
use std::ptr;

use crate::Result;

pub enum HpEngine {}
pub enum HpModel {}
pub enum HpPrepared {}
pub enum HpPending {}
pub const HP_BATCH_TRUSTED_VALIDATED: u32 = 1;
pub const HP_BATCH_PAIRED_TOKENS: u32 = 2;

#[repr(C)]
pub struct Config {
    pub n_heads: i64,
    pub state_layers: i64,
    pub max_comp: i64,
    pub unknown_card_id_start: i64,
    pub delta_arch: i64,
    pub vocab_size: i64,
    pub history_layers: i64,
    pub max_events: i64,
}

#[repr(C)]
pub struct Tensor {
    pub name: *const c_char,
    pub shape: *const i64,
    pub rank: usize,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug, Default, serde::Serialize)]
#[repr(C)]
pub struct Stats {
    pub h2d_ms: f64,
    pub forward_ms: f64,
    pub d2h_ms: f64,
    pub replay_ms: f64,
    pub retries: u64,
    pub nonfinite: u64,
    pub captures: u64,
    pub replays: u64,
    pub cuda_reserved: u64,
    pub cuda_allocated: u64,
    pub retry_batches: u64,
    pub graph_bucket_rows: u64,
    pub capture_ms: f64,
    pub retry_ms: f64,
    pub pack_ms: f64,
}

#[repr(C)]
pub struct Batch {
    pub data: *const u8,
    pub nbytes: usize,
    pub rows: usize,
    pub precision: i32,
    pub flags: u32,
    pub margin: f64,
    pub output: *mut f32,
    pub output_len: usize,
}

type ErrorOut = *mut *mut c_char;

unsafe extern "C" {
    pub fn hp_engine_create(device: i32, out: *mut *mut HpEngine, error: ErrorOut) -> i32;
    pub fn hp_model_load(
        engine: *mut HpEngine,
        config: *const Config,
        tensors: *const Tensor,
        count: usize,
        weights: *const u8,
        nbytes: usize,
        out: *mut *mut HpModel,
        error: ErrorOut,
    ) -> i32;
    pub fn hp_model_release(model: *mut HpModel, error: ErrorOut) -> i32;
    pub fn hp_engine_release(engine: *mut HpEngine, error: ErrorOut) -> i32;
    pub fn hp_infer_policy_value(model: *mut HpModel, batch: *const Batch, error: ErrorOut) -> i32;
    pub fn hp_infer_value(model: *mut HpModel, batch: *const Batch, error: ErrorOut) -> i32;
    pub fn hp_infer_delta(model: *mut HpModel, batch: *const Batch, error: ErrorOut) -> i32;
    pub fn hp_infer_clock(model: *mut HpModel, batch: *const Batch, error: ErrorOut) -> i32;
    pub fn hp_prepare(
        model: *mut HpModel,
        batch: *const Batch,
        op: i32,
        eager: i32,
        out: *mut *mut HpPrepared,
        error: ErrorOut,
    ) -> i32;
    pub fn hp_prepared_release(prepared: *mut HpPrepared, error: ErrorOut) -> i32;
    pub fn hp_launch(
        prepared: *mut HpPrepared,
        overlap_streams: i32,
        out: *mut *mut HpPending,
        error: ErrorOut,
    ) -> i32;
    pub fn hp_poll(
        pending: *mut HpPending,
        ready: *mut i32,
        stats: *mut Stats,
        error: ErrorOut,
    ) -> i32;
    pub fn hp_wait(pending: *mut HpPending, stats: *mut Stats, error: ErrorOut) -> i32;
    pub fn hp_pending_release(pending: *mut HpPending, error: ErrorOut) -> i32;
    pub fn hp_reset_stats(engine: *mut HpEngine, error: ErrorOut) -> i32;
    pub fn hp_get_stats(engine: *mut HpEngine, out: *mut Stats, error: ErrorOut) -> i32;
    fn hp_free_string(error: *mut c_char);
}

/// The call must leave error null or transfer one shim-owned C string.
pub unsafe fn check(call: impl FnOnce(ErrorOut) -> i32) -> Result<()> {
    let mut error = ptr::null_mut();
    let status = call(&mut error);
    if !error.is_null() {
        let message = unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned();
        unsafe { hp_free_string(error) };
        return Err(message.into());
    }
    if status != 0 {
        return Err(format!("native inference error {status}").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn x64_layout() {
        assert_eq!(size_of::<Config>(), 64);
        assert_eq!(size_of::<Tensor>(), 40);
        assert_eq!(size_of::<Stats>(), 120);
        assert_eq!(size_of::<Batch>(), 56);
        assert_eq!(offset_of!(Batch, flags), 28);
        assert_eq!(offset_of!(Batch, margin), 32);
        assert_eq!(offset_of!(Stats, cuda_allocated), 72);
        assert_eq!(offset_of!(Stats, pack_ms), 112);
    }

    #[test]
    fn shim_errors_are_owned_after_return() {
        let error =
            unsafe { check(|e| hp_get_stats(ptr::null_mut(), ptr::null_mut(), e)).unwrap_err() };
        assert!(!error.to_string().is_empty());
        assert!(unsafe { check(|_| 1) }.is_err());
    }
}
