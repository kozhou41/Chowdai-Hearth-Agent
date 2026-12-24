# AutoStone native inference (A0 and A1)

The Windows x64 server accepts full AutoStone v3 requests and history-free
slim and tensor requests. The Python exporter calls the training checkpoint loader on
CPU. Rust verifies the tensor descriptors and weight digest, then transfers
the weights to the LibTorch CUDA engine. Each model generation owns its graphs.

## Reproduce

Run in PowerShell from the repository root. The local rustup override selects
MSVC. The build defaults to the two named environments below. To relocate the
CUDA development prefix, set `CUDA_INC`, `CUDA_LIB` and `CUDA_BIN`.

```powershell
Set-Location exp/native_infer
$env:CARGO_NET_OFFLINE = 'true'
$env:TORCH_ROOT = "$env:USERPROFILE\miniconda3\envs\hearthpilot\Lib\site-packages\torch"
$env:CUDA_BIN = "$env:USERPROFILE\miniconda3\envs\hearthpilot_cu128_dev\Library\bin"
$env:PATH = "$env:TORCH_ROOT\lib;$env:CUDA_BIN;$env:PATH"
$py = "$env:USERPROFILE\miniconda3\envs\hearthpilot\python.exe"
cargo fmt --check
cargo clippy --release --all-targets
cargo build --release
cargo test --release
& $py -B test_a1_server.py
```

## A1 server

The A1 tests use the existing Release build of `exp/bin/Release/net10.0/Experiment.dll`.
For a standalone server, continue in the same PowerShell session.

```powershell
.\target\release\autostone_server.exe --port 0 --device cuda --python-bin $py `
  --ckpt0 ../../checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt `
  --fast-sampling --async-batch --padded-coarse --fast-dtype fp16 --fast-batch 1024 `
  --enable-shm --shm-slots 4
```

The server prints `READY <port>` after warmup. When built on Windows CUDA,
`gpu_server()` launches `target/release/autostone_server.exe` by default.
Set `$env:AUTOSTONE_NATIVE_SERVER = "0"` to restore the Python launcher, or
set it to an alternate executable path to override the built binary.

Exports are cached by checkpoint SHA-256 and mask overrides in
`target/export_cache` or `--export-cache-dir`. On a miss, a persistent CPU
exporter writes a temporary directory before publication. Reload verifies
the slot vocabulary and slim fingerprint and warms a replacement. Existing
requests retain the generation they selected before validation.

Three validators feed a single CPU packer. The submitter keeps up to three
batches in flight and parks when idle. Sampling uses the A0 graph partitioner
for policy, value, delta and clock. History, wide rows and non-sampling
requests use FP32 eager execution.

- `--overlap-streams 0` (default) runs both copies and compute on one stream
  with one graph slot per shape. Set it to `1` for separate upload, compute
  and download streams with a second slot allocated on demand.
- `--fast-coalesce-us` controls the idle batching window. A nonzero
  `--fast-busy-coalesce-us` overrides it while GPU work is in flight.
  A full batch or an idle GPU ends the busy window early. Both options
  default to `0` and accept `0` through `1000000` microseconds.

The server's FP16 tie margin defaults to `0.0005` and accepts `--tie-margin 0.00025`.
The compile, batching-mode and graph diagnostic flags are accepted for launcher
compatibility. Native graph partitioning and tie recovery stay active.

`stats` reports successful requests by raw opcode. `stats` with
`snapshots=true` returns the cumulative SHM snapshot count.
`fast_sampling_stats` groups policy operations under 3 and values under 2.
Times accumulate in milliseconds until reset. Batch formation includes native
CPU preparation. Packing counts preprocessing and staging, and GPU submission
times the launch call including any cold captures. CUDA event times measure device work, while host completion
time includes work overlapped with other submissions. Reload time and allocator
bytes describe the whole server.

## A0 reference verification

```powershell
& $py -B verify_a0_parity.py
& $py -B test_safety.py -v
```

The verifier stores the exports, fixtures, raw results and [report](target/a0/report.json)
under `target/a0/`. It samples 12,288 distinct eligible rollout steps and uses
the same steps for both policy checkpoints. Fair roots and their endpoints
are paired separately. The FP32 gate compares valid columns against eager
PyTorch. The FP16 gate reports the lowest tested margin that reaches 99.98%
on each checkpoint against both references. The BF16 check uses the Python
lookup selector with the three A0 FP32 projections enabled.

## Run one fixture

```powershell
& $py -B export_checkpoint.py ../../checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt target/export
.\target\release\a0_parity.exe target/export target/a0/r12a-mild/bench.bin target/out.f32 fp16 0.0005 bench
```

The last arguments are precision (`fp32`, `fp16`, `bf16`), optional FP16 tie
margin (default `0.00025`) and optional mode. Omit the mode for one pass.
`bench` warms eight 512-row batches and reports the median wall-time pass of
five. `leak` records CUDA allocator bytes after six load/run/release cycles.
The JSON timing fields use milliseconds. CUDA events time H2D, forward, and
D2H. `replay_ms` includes launches and synchronization. `wall_ms` also
includes input validation, staging, tie checks, and output assembly, with
file I/O and model loading outside the timer.

## Binary interface

All values are little endian. The HPB1 file begins with the four ASCII bytes
`HPB1`, a u32 operation and a u32 batch count. Each batch starts with a u32
logical row count (1–1024) and a u32 payload size in bytes. The Rust model
and C ABI consume one payload per call.

Each row has four u32 lengths (deck, played, tokens, actions) up to 64, then
128 dense float32 values and unpadded C-order arrays in
`state_fields(config, False)` order. The [schema](cpp/batch.h) defines column
types and widths. Use zero actions for value and delta. For delta each batch
holds N roots then N endpoints, paired by index. Apply feature masking before
serialization as in [a0_fixtures.py](a0_fixtures.py).

| Op | Float32 output per logical row |
| --- | --- |
| 1 | Value logit, 64 action logits with negative infinity padding |
| 2 | Value logit |
| 3 | Endpoint value logit, delta advantage |

Output files contain just these rows, in input order. The CLI prints JSON to stdout.
