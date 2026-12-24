use crate::{
    options::{Options, Overrides},
    wire,
};
use native_infer::{Engine, Model, Operation, Result};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    sync::{Arc, Mutex, RwLock},
    time::{SystemTime, UNIX_EPOCH},
};

struct Exporter {
    child: Child,
    stdout: BufReader<ChildStdout>,
}

impl Exporter {
    fn start(opt: &Options) -> Result<Self> {
        let mut child = Command::new(&opt.python)
            .args(["-B", "-u"])
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/export_checkpoint.py"))
            .arg("--worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Ok(Self { child, stdout })
    }

    fn export(&mut self, checkpoint: &Path, out: &Path, mask: Overrides) -> Result<Value> {
        let input = self.child.stdin.as_mut().unwrap();
        serde_json::to_writer(
            &mut *input,
            &json!({
                "checkpoint": checkpoint, "out_dir": out,
                "mask_eot_dead_features": mask.mask_eot_dead_features,
                "eot_mask_version": mask.eot_mask_version,
            }),
        )?;
        input.write_all(b"\n")?;
        input.flush()?;
        let mut line = String::new();
        if self.stdout.read_line(&mut line)? == 0 {
            return Err("CPU checkpoint exporter exited unexpectedly".into());
        }
        Ok(serde_json::from_str(&line)?)
    }
}

impl Drop for Exporter {
    fn drop(&mut self) {
        self.child.stdin.take();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
struct Loader {
    exporter: Option<Exporter>,
    generation: u64,
}

impl Loader {
    fn cached(&mut self, opt: &Options, path: &Path, mask: Overrides) -> Result<(PathBuf, Value)> {
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(path)?, &mut hash)?;
        let digest = format!("{:x}", hash.finalize());
        let mask_key = match mask.mask_eot_dead_features {
            Some(true) => "on",
            Some(false) => "off",
            None => "auto",
        };
        let key = format!(
            "{}-{}-{}",
            digest,
            mask_key,
            mask.eot_mask_version.unwrap_or_default()
        );
        let dir = opt.cache.join(&key);
        if !dir.is_dir() {
            fs::create_dir_all(&opt.cache)?;
            if self.exporter.is_none() {
                self.exporter = Some(Exporter::start(opt)?);
            }
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let staging = opt
                .cache
                .join(format!(".export-{}-{stamp}", std::process::id()));
            fs::create_dir(&staging)?;
            let publish = (|| -> Result<()> {
                let reply = self
                    .exporter
                    .as_mut()
                    .unwrap()
                    .export(path, &staging, mask)
                    .inspect_err(|_| self.exporter = None)?;
                if let Some(err) = reply["error"].as_str() {
                    return Err(err.to_owned().into());
                }
                if reply["sha256"] != digest {
                    return Err("Checkpoint changed during export".into());
                }
                // The directory rename publishes both files. Another server can win the race.
                if let Err(e) = fs::rename(&staging, &dir)
                    && !dir.is_dir()
                {
                    return Err(e.into());
                }
                Ok(())
            })();
            if staging.exists() {
                let _ = fs::remove_dir_all(&staging);
            }
            publish?;
        }
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        if manifest["original_checkpoint_sha256"] != digest
            || mask
                .mask_eot_dead_features
                .is_some_and(|v| manifest["mask_eot_dead_features"] != v)
            || mask
                .eot_mask_version
                .is_some_and(|v| manifest["eot_mask_version"] != v)
        {
            return Err("Cached export does not match checkpoint or mask overrides".into());
        }
        Ok((dir, manifest))
    }
}

pub struct ModelGeneration {
    pub id: u64,
    pub model: Model,
    pub config: wire::Config,
    pub vocab_size: usize,
    pub tensor: bool,
    pub info: Value,
}

pub struct Models {
    pub engine: Engine,
    loader: Mutex<Loader>,
    slots: RwLock<HashMap<u8, Arc<ModelGeneration>>>,
}

impl Models {
    pub fn init(opt: &Options) -> Result<Self> {
        let models = Self {
            engine: Engine::new(opt.device)?,
            loader: Mutex::default(),
            slots: RwLock::default(),
        };
        for (slot, path) in opt.checkpoints.iter().enumerate() {
            if let Some(path) = path {
                models.load(
                    opt,
                    slot as u8,
                    path,
                    if slot == 0 {
                        opt.mask
                    } else {
                        Overrides::default()
                    },
                )?;
            }
        }
        Ok(models)
    }

    pub fn get(&self, slot: u8) -> Result<Arc<ModelGeneration>> {
        self.slots
            .read()
            .unwrap()
            .get(&slot)
            .cloned()
            .ok_or_else(|| format!("Unknown AutoStone slot {slot}").into())
    }

    pub fn load(&self, opt: &Options, slot: u8, path: &Path, mask: Overrides) -> Result<()> {
        if mask.eot_mask_version.is_some_and(|v| !(1..=3).contains(&v)) {
            return Err("Invalid eot_mask_version".into());
        }
        // Serialize writers only. Readers pin a complete generation before validation.
        let mut loader = self.loader.lock().unwrap();
        let (dir, mut info) = loader.cached(opt, path, mask)?;
        let vocab_size = info["vocab"].as_object().ok_or("Missing vocabulary")?.len();
        if let Ok(old) = self.get(slot)
            && ["slim_config_id", "vocab", "arch_version"]
                .iter()
                .any(|k| old.info[k] != info[k])
        {
            return Err(
                "Reload must preserve vocabulary, architecture and slim protocol fingerprint"
                    .into(),
            );
        }
        let config = serde_json::from_value(info.clone())?;
        let tensor = opt.fast
            && !opt.policy_cache
            && !opt.stable
            && info["history_mode"] == "none"
            && info["arch_version"] == 3
            && info["dense_dim"] == 128
            && info["tok_attr_dim"] == 44
            && info["max_comp"] == 6;
        let model = self.engine.load(&dir)?;
        if info["slim_config_id"].as_u64() != Some(model.slim_config_id())
            || vocab_size != model.vocab_size()
        {
            return Err("Export fingerprint or vocabulary size changed during load".into());
        }
        warmup(&model, opt, &info)?;
        info["vocab_size"] = json!(vocab_size);
        info["checkpoint_sha256"] = info["original_checkpoint_sha256"].take();
        for field in ["delta_arch", "use_delta_head", "use_clock_head"] {
            info[field] = info["config"][field].clone();
        }
        info["capabilities"] = json!({"slim":info["history_mode"]=="none", "shm":opt.shm, "tensor":opt.shm && tensor,
            "fast_sampling":opt.fast, "reload":!opt.fixed});
        if opt.fixed {
            info["static_weights"] = json!(true);
        }
        let object = info.as_object_mut().unwrap();
        for k in [
            "tensors",
            "config",
            "format_version",
            "unknown_card_id_start",
            "weights_sha256",
            "original_checkpoint_sha256",
        ] {
            object.remove(k);
        }
        loader.generation += 1;
        let generation = Arc::new(ModelGeneration {
            id: loader.generation,
            model,
            config,
            vocab_size,
            tensor,
            info,
        });
        let previous = self.slots.write().unwrap().insert(slot, generation);
        drop(previous);
        Ok(())
    }
}

fn warmup(model: &Model, opt: &Options, info: &Value) -> Result<()> {
    for op in [
        Operation::Value,
        Operation::PolicyValue,
        Operation::Delta,
        Operation::Clock,
    ] {
        let pair = matches!(op, Operation::Delta | Operation::Clock);
        if pair && info["has_delta_head"] != true
            || op == Operation::Clock && info["has_clock_head"] != true
        {
            continue;
        }
        // One legal HPB1 row, with one item along each nonempty axis.
        let actions = usize::from(op == Operation::PolicyValue);
        let mut input = Vec::new();
        let history = info["history_mode"] != "none";
        for _ in 0..=usize::from(pair) {
            for width in [1u32, 1, 1, actions as u32] {
                input.extend_from_slice(&width.to_le_bytes());
            }
            input.resize(input.len() + (128 + 4 + 59 + 11 * actions) * 4, 0);
            if history {
                input.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        let (eager, precision) = opt.execution(op, history);
        model
            .prepare(op, precision, opt.margin, 1, input, op.stride(), eager)?
            .launch(opt.overlap_streams)?
            .wait()?;
    }
    Ok(())
}
