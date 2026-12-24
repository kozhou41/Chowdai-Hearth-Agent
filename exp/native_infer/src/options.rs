use native_infer::{Operation, Precision, Result};
use std::{env, path::PathBuf, time::Duration};

#[derive(Clone, Copy, Default, serde::Deserialize)]
pub struct Overrides {
    pub mask_eot_dead_features: Option<bool>,
    pub eot_mask_version: Option<u8>,
}

pub struct Options {
    pub port: u16,
    pub device: i32,
    pub checkpoints: [Option<PathBuf>; 2],
    pub mask: Overrides,
    pub python: PathBuf,
    pub cache: PathBuf,
    pub shm: bool,
    pub slots: u8,
    pub fixed: bool,
    pub fast: bool,
    pub policy_cache: bool,
    pub stable: bool,
    pub precision: Precision,
    pub delta_precision: Precision,
    pub margin: f64,
    pub batch: usize,
    pub coalesce: Duration,
    pub busy_coalesce: Duration,
    pub overlap_streams: bool,
}

impl Options {
    pub fn execution(&self, op: Operation, requires_eager: bool) -> (bool, Precision) {
        if !self.fast || requires_eager {
            (true, Precision::Fp32)
        } else if matches!(op, Operation::Delta | Operation::Clock) {
            (false, self.delta_precision)
        } else {
            (false, self.precision)
        }
    }

    pub fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        let python = env::var_os("PYTHON")
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("USERPROFILE")
                    .map(|p| PathBuf::from(p).join("miniconda3/envs/hearthpilot/python.exe"))
                    .filter(|p| p.is_file())
            })
            .unwrap_or_else(|| "python".into());
        let mut opt = Self {
            port: 0,
            device: 0,
            checkpoints: [None, None],
            mask: Overrides::default(),
            python,
            cache: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/export_cache"),
            shm: false,
            slots: 2,
            fixed: false,
            fast: false,
            policy_cache: false,
            stable: false,
            precision: Precision::Fp32,
            delta_precision: Precision::Fp32,
            margin: 0.0005,
            batch: 256,
            coalesce: Duration::ZERO,
            busy_coalesce: Duration::ZERO,
            overlap_streams: false,
        };
        let mut args = args;
        let mut explicit_dtype = false;
        while let Some(arg) = args.next() {
            let (key, mut inline) = arg
                .split_once('=')
                .map_or((arg.as_str(), None), |(k, v)| (k, Some(v)));
            let mut value = || {
                inline
                    .take()
                    .map(str::to_owned)
                    .or_else(|| args.next())
                    .ok_or_else(|| format!("Missing argument for {key}"))
            };
            match key {
                "--port" => opt.port = value()?.parse()?,
                "--device" => {
                    let device = value()?;
                    if device != "cuda" {
                        opt.device = device
                            .strip_prefix("cuda:")
                            .ok_or("Expected CUDA device")?
                            .parse()?;
                    }
                }
                "--ckpt0" => opt.checkpoints[0] = Some(value()?.into()),
                "--ckpt1" => opt.checkpoints[1] = Some(value()?.into()),
                "--python-bin" => opt.python = value()?.into(),
                "--export-cache-dir" => opt.cache = value()?.into(),
                "--enable-shm" => opt.shm = true,
                "--shm-slots" => opt.slots = value()?.parse()?,
                "--static-weights" => opt.fixed = true,
                "--fast-sampling" => opt.fast = true,
                "--stable-sampling" => opt.stable = true,
                "--policy-cache" => opt.policy_cache = true,
                "--fast-dtype" | "--fast-delta-dtype" => {
                    let precision = match value()?.as_str() {
                        "fp16" => Precision::Fp16,
                        "bf16" => Precision::Bf16,
                        "fp32" => Precision::Fp32,
                        _ => return Err("Expected fp16, bf16 or fp32".into()),
                    };
                    if key == "--fast-delta-dtype" {
                        opt.delta_precision = precision;
                    } else {
                        explicit_dtype = true;
                        opt.precision = precision;
                    }
                }
                "--fast-batch" => opt.batch = value()?.parse()?,
                "--fast-coalesce-us" | "--fast-busy-coalesce-us" => {
                    let delay = Duration::from_micros(value()?.parse()?);
                    if delay > Duration::from_secs(1) {
                        return Err(format!("Invalid {key}").into());
                    }
                    if key == "--fast-busy-coalesce-us" {
                        opt.busy_coalesce = delay;
                    } else {
                        opt.coalesce = delay;
                    }
                }
                "--overlap-streams" => {
                    opt.overlap_streams = match value()?.as_str() {
                        "0" => false,
                        "1" => true,
                        _ => return Err("--overlap-streams must be 0 or 1".into()),
                    };
                }
                "--tie-margin" => opt.margin = value()?.parse()?,
                "--bf16" => {
                    if !explicit_dtype {
                        opt.precision = Precision::Bf16;
                    }
                }
                "--mask-eot-dead-features" => opt.mask.mask_eot_dead_features = Some(true),
                "--eot-mask-version" => opt.mask.eot_mask_version = Some(value()?.parse()?),
                // The native runner has its own partitioner and retry policy.
                "--compile" | "--async-batch" | "--coarse-buckets" | "--padded-coarse"
                | "--bench-graph-ties" | "--bench-audit-ties" | "--sim-graph" => {}
                _ => return Err(format!("Unknown option {key}").into()),
            }
            if inline.is_some() {
                return Err(format!("{key} takes no value").into());
            }
        }
        if opt.checkpoints[0].is_none() {
            return Err("--ckpt0 is required".into());
        }
        if !matches!(opt.batch, 32 | 64 | 128 | 256 | 512 | 1024) {
            return Err("Invalid --fast-batch".into());
        }
        if !matches!(opt.slots, 2..=4) {
            return Err("--shm-slots must be 2..4".into());
        }
        if !opt.margin.is_finite() || opt.margin < 0. {
            return Err("Invalid --tie-margin".into());
        }
        if let Some(version) = opt.mask.eot_mask_version {
            if !matches!(version, 1..=3) {
                return Err("Invalid --eot-mask-version".into());
            }
            if version >= 2 {
                opt.mask.mask_eot_dead_features = Some(true);
            }
        }
        Ok(opt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(args: &str) -> Result<Options> {
        Options::parse(args.split_whitespace().map(String::from))
    }
    #[test]
    fn stream_overlap_and_busy_coalescing() {
        let opt = parse("--ckpt0 x").unwrap();
        assert!(!opt.overlap_streams);
        assert_eq!(opt.busy_coalesce, Duration::ZERO);
        for (arg, expected) in [("0", false), ("1", true)] {
            let opt = parse(&format!("--ckpt0 x --overlap-streams {arg}")).unwrap();
            assert_eq!(opt.overlap_streams, expected);
        }
        let opt = parse("--ckpt0 x --fast-coalesce-us 20 --fast-busy-coalesce-us=1000000").unwrap();
        assert_eq!(opt.coalesce, Duration::from_micros(20));
        assert_eq!(opt.busy_coalesce, Duration::from_secs(1));
        for arg in [
            "--overlap-streams 2",
            "--overlap-streams=true",
            "--fast-busy-coalesce-us -1",
            "--fast-busy-coalesce-us 1000001",
            "--fast-coalesce-us 1000001",
        ] {
            assert!(parse(&format!("--ckpt0 x {arg}")).is_err());
        }
    }
    #[test]
    fn paired_precision_is_independent_of_policy() {
        for op in [Operation::Delta, Operation::Clock] {
            let opt = parse("--ckpt0 x --fast-sampling --fast-dtype=fp16").unwrap();
            assert_eq!(opt.execution(op, false), (false, Precision::Fp32));
            let opt = parse("--ckpt0 x --fast-sampling --fast-delta-dtype=bf16").unwrap();
            assert_eq!(opt.execution(op, false), (false, Precision::Bf16));
            assert_eq!(
                opt.execution(Operation::Value, false),
                (false, Precision::Fp32)
            );
            assert_eq!(opt.execution(op, true), (true, Precision::Fp32));
            let opt = parse("--ckpt0 x --fast-delta-dtype fp16").unwrap();
            assert_eq!(opt.execution(op, false), (true, Precision::Fp32));
        }
    }
    #[test]
    fn native_defaults_and_overrides() {
        let opt = parse("--ckpt0 x").unwrap();
        assert_eq!(opt.margin, 0.0005);
        assert!(!opt.fast && !opt.shm);
        let opt = parse(
            "--fast-sampling --ckpt0=x --fast-dtype=fp16 --tie-margin 0.00025 --eot-mask-version=2",
        )
        .unwrap();
        assert_eq!(opt.margin, 0.00025);
        assert!(matches!(opt.precision, Precision::Fp16));
        assert_eq!(opt.mask.mask_eot_dead_features, Some(true));
        for arg in [
            "--tie-margin NaN",
            "--fast-batch 33",
            "--shm-slots 5",
            "--fast-dtype int8",
            "--fast-delta-dtype int8",
            "--compile=off",
        ] {
            assert!(parse(&format!("--ckpt0 x {arg}")).is_err());
        }
    }
}
