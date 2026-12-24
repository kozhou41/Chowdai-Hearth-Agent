//! HPB1 fixture -> row-major FP32 output file and a JSON timing report.
use std::env;
use std::fs;
use std::io::{BufWriter, Read, Write};
use std::time::Instant;

use native_infer::{Engine, Model, Operation, Precision, Result, Stats};
use serde::Serialize;

struct Fixture<'a> {
    op: Operation,
    batches: Vec<(usize, &'a [u8])>,
    rows: usize,
}

fn read_u32(data: &mut &[u8]) -> std::io::Result<u32> {
    let mut bytes = [0; 4];
    data.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

impl<'a> Fixture<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        let mut data = bytes.strip_prefix(b"HPB1").ok_or("expected HPB1 fixture")?;
        let op = match read_u32(&mut data)? {
            1 => Operation::PolicyValue,
            2 => Operation::Value,
            3 => Operation::Delta,
            _ => return Err("unknown fixture operation".into()),
        };
        let mut batches = Vec::new();
        let mut rows = 0;
        for _ in 0..read_u32(&mut data)? {
            let n = read_u32(&mut data)? as usize;
            let size = read_u32(&mut data)? as usize;
            // At least four lengths and the dense features per encoded row.
            if !(1..=1024).contains(&n) || size < n * (4 + 128) * 4 {
                return Err("invalid HPB1 batch size".into());
            }
            let (payload, rest) = data.split_at_checked(size).ok_or("truncated HPB1 batch")?;
            batches.push((n, payload));
            rows += n;
            data = rest;
        }
        if batches.is_empty() || !data.is_empty() {
            return Err("empty fixture or trailing bytes".into());
        }
        Ok(Self { op, batches, rows })
    }

    fn run(
        &self,
        model: &Model,
        precision: Precision,
        margin: f64,
        mut output: &mut [f32],
    ) -> Result<f64> {
        let started = Instant::now();
        for &(rows, payload) in &self.batches {
            let (batch, rest) = output.split_at_mut(rows * self.op.stride());
            model.infer(self.op, precision, margin, rows, payload, batch)?;
            output = rest;
        }
        Ok(started.elapsed().as_secs_f64() * 1000.)
    }
}

#[derive(Serialize)]
struct Timing {
    wall_ms: f64,
    #[serde(flatten)]
    stats: Stats,
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().collect();
    if !(5..=7).contains(&args.len()) {
        return Err(
            "usage: a0_parity MODEL_DIR FIXTURE OUTPUT fp32|fp16|bf16 [MARGIN] [bench|leak]".into(),
        );
    }
    let precision = match args[4].as_str() {
        "fp32" => Precision::Fp32,
        "fp16" => Precision::Fp16,
        "bf16" => Precision::Bf16,
        _ => return Err("unknown precision".into()),
    };
    let (margin, mode) = match &args[5..] {
        [] => (Model::DEFAULT_TIE_MARGIN, None),
        [mode] if matches!(mode.as_str(), "bench" | "leak") => {
            (Model::DEFAULT_TIE_MARGIN, Some(mode.as_str()))
        }
        [value, rest @ ..] => (value.parse::<f64>()?, rest.first().map(String::as_str)),
    };
    let bytes = fs::read(&args[2])?;
    let fixture = Fixture::parse(&bytes)?;
    let mut output = vec![0.; fixture.rows * fixture.op.stride()];
    let engine = Engine::new(0)?;
    let mut run = |model: &Model| fixture.run(model, precision, margin, &mut output);
    let report = match mode {
        Some("leak") => {
            let mut samples = Vec::new();
            for _ in 0..6 {
                let model = engine.load(&args[1])?;
                let snapshot = model.clone();
                drop(model); // The in-flight request now owns the last lease.
                engine.reset_stats()?;
                run(&snapshot)?;
                drop(snapshot);
                samples.push(engine.stats()?);
            }
            serde_json::json!({ "samples": samples })
        }
        mode @ (None | Some("bench")) => {
            let model = engine.load(&args[1])?;
            let repetitions = if mode.is_some() {
                if !matches!(fixture.op, Operation::PolicyValue)
                    || fixture.batches.len() != 8
                    || fixture.batches.iter().any(|&(n, _)| n != 512)
                {
                    return Err("bench requires eight 512-row policy batches".into());
                }
                run(&model)?; // Pre-capture every shape, including retries.
                5
            } else {
                1
            };
            let mut runs = Vec::new();
            for _ in 0..repetitions {
                engine.reset_stats()?;
                let wall_ms = run(&model)?;
                runs.push(Timing {
                    wall_ms,
                    stats: engine.stats()?,
                });
            }
            // Keep CUDA counters from the same pass as the median wall time.
            runs.sort_by(|a, b| a.wall_ms.total_cmp(&b.wall_ms));
            serde_json::to_value(&runs[repetitions / 2])?
        }
        _ => return Err("unknown mode".into()),
    };
    let mut file = BufWriter::new(fs::File::create(&args[3])?);
    for value in output {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    writeln!(std::io::stdout(), "{report}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_hpb1_framing() {
        let mut input = b"HPB1".to_vec();
        for word in [2u32, 1, 1, 528] {
            input.extend(word.to_le_bytes());
        }
        input.resize(20 + 528, 0);
        assert_eq!(Fixture::parse(&input).unwrap().rows, 1);
        assert!(Fixture::parse(&input[..input.len() - 1]).is_err());
        input.push(0);
        assert!(Fixture::parse(&input).is_err());
        input[4] = 9;
        assert!(Fixture::parse(&input).is_err());
    }
}
