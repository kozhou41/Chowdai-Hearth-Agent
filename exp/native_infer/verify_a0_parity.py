"""Run the A0 CUDA gates against the original PyTorch models and serving path."""
from collections import Counter
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
import numpy as np
import torch

from a0_fixtures import (BATCH, DELTA, EXP, GOAL, POLICY, VALUE,
                         delta_batches, policy_batches, write_fixture)
from export_checkpoint import export_checkpoint
import autostone_fast_inference as fast
import autostone_shm as shm
from autostone_gpu_server import AutoServer
from test_autostone_tensor_shm import tensor_frame
from train_autostone import delta_advantages, eot_mask_tag_ids, load_checkpoint, pack_states

TARGET = Path(__file__).resolve().parent / "target"
EXE = TARGET / "release/a0_parity.exe"
OUT = TARGET / "a0"
CHECKPOINTS = {
    "r12a-mild": EXP.parent / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt",
    "propB_v4_16x": GOAL / "runs/propB_v4_16x/final.pt",
    "propA_16x_s44": GOAL / "runs/propA_16x_s44/final.pt",
}
MARGINS = (0.00025, 0.0005, 0.001)
ABS_LIMIT = 3e-5
TOP1_LIMIT = 0.9998


def native(directory, fixture, precision="fp32", margin=MARGINS[0], mode=None):
    output = directory / f"{fixture.stem}-{precision}-{margin}-{mode or 'parity'}.f32"
    cmd = [EXE, directory, fixture, output, precision, str(margin)]
    if mode:
        cmd.append(mode)
    env = os.environ.copy()
    torch_lib = Path(env.get("TORCH_ROOT", Path(torch.__file__).parent)) / "lib"
    cuda_bin = Path(env.get("CUDA_BIN", Path(sys.prefix).parent / "hearthpilot_cu128_dev/Library/bin"))
    env["PATH"] = os.pathsep.join([str(torch_lib), str(cuda_bin), env["PATH"]])
    result = subprocess.run(cmd, env=env, check=True, stdout=subprocess.PIPE, text=True)
    stats = json.loads(result.stdout.splitlines()[-1])
    for sample in stats.get("samples", [stats]):
        if sample["nonfinite"] or not sample["replays"]:
            raise RuntimeError(f"invalid graph execution: {sample}")
    if mode == "leak":
        return None, stats
    with fixture.open("rb") as stream:
        _, op, _ = struct.unpack("<4sII", stream.read(12))
    stride = {POLICY: 65, VALUE: 1, DELTA: 2}[op]
    return np.fromfile(output, "<f4").reshape(-1, stride), stats


def eager(model, batches, op):
    outputs = []
    for batch in batches:
        packed = pack_states(batch, "cuda", config=model.config)
        if op == VALUE:
            packed["act_info"] = packed["act_info"][:, :0]
        out = model(packed, return_rep=op == DELTA)
        values = out["value_logit"]
        if op == POLICY:
            logits = out["policy_logits"].cpu().numpy()
            data = np.full((len(batch), 65), -np.inf, np.float32)
            data[:, 0] = values.cpu().numpy()
            data[:, 1:1 + logits.shape[1]] = logits
        elif op == DELTA:
            n = len(batch) // 2
            adv = delta_advantages(model, out, n, slice(0, n))
            data = torch.stack((values[n:], adv), dim=1).cpu().numpy()
        else:
            data = values[:, None].cpu().numpy()
        outputs.append(data)
    return np.concatenate(outputs)


def python_fast(model, frames, config_id, margin, *, benchmark=False, dtype="fp16"):
    # Mirror leap6/gpu_profile.py, including tensor validation and staging.
    cfg = model.config
    vocab_size = model.card_delta.num_embeddings - 1
    staging = fast.StagingSlot()
    stats = Counter()
    outputs = []
    with patch.object(fast, "_FP16_TIE_MARGIN", margin):
        start = perf_counter()
        for frame in frames:
            rows = shm.decode_tensor(memoryview(frame), cfg, vocab_size, config_id, staging=staging)
            fast.stage_coarse_batch(staging, cfg, rows, True, True, padded_coarse=True)
            prediction = fast.predict_fast_batch(
                model, vocab_size, cfg, 3, rows, device="cuda", bf16=True, stats=stats,
                async_batch=True, padded_coarse=True, fast_dtype=dtype, staged=staging)
            if prediction is NotImplemented:
                raise RuntimeError(f"Python {dtype} graph unavailable: {stats}")
            result, retry = prediction
            if retry or stats["nonfinite_rows"]:
                raise RuntimeError(f"unexpected eager fallback in Python {dtype}: {stats}")
            if benchmark:
                result.encode()
            else:
                data = np.full((len(rows), 65), -np.inf, np.float32)
                data[:, :result.data.shape[1]] = result.data
                outputs.append(data)
        stats["wall_ms"] = 1000 * (perf_counter() - start)
    return (None if benchmark else np.concatenate(outputs)), stats


def max_abs(actual, expected):
    if actual.shape != expected.shape or not actual.size:
        raise ValueError(f"invalid output shape {actual.shape}, expected {expected.shape}")
    result = float(np.abs(actual - expected).max())
    if not np.isfinite(result):
        raise ValueError("nonfinite output in a valid column")
    return result


def compare(actual, expected, valid):
    # Padding is outside both the top-1 and the max-error denominators.
    pred, ref = actual[:, 1:], expected[:, 1:]
    policy = max_abs(pred[valid], ref[valid])
    value = max_abs(actual[:, 0], expected[:, 0])
    a = np.where(valid, pred, -np.inf).argmax(1)
    b = np.where(valid, ref, -np.inf).argmax(1)
    hits = int((a == b).sum())
    return dict(policy_max_abs=policy, value_max_abs=value, hits=hits, rows=len(a), top1=hits / len(a))


def check_bf16(directory, model, frames, config_id, valid):
    # The current Python path wraps these layers only in FP16. Apply A0's
    # requested FP32 exceptions to a private BF16 copy after table creation.
    serving, _ = fast._serving_model(model, "cuda", dtype=torch.bfloat16)
    serving._modules = model._modules.copy()
    for name in ("zone_attr_proj", "tok_proj", "pol_head2"):
        setattr(serving, name, fast._FloatProjection(getattr(model, name)))
    cache = fast._ModelCache()
    cache.serving, cache.serving_ready = serving, True
    with patch.dict(fast._CACHE, {model: cache}):
        reference, py = python_fast(model, frames, config_id, MARGINS[0], dtype="bf16")
    actual, stats = native(directory, directory / "bench.bin", "bf16")
    metrics = compare(actual, reference, valid)
    metrics["retries"] = stats["retries"]
    metrics["lookup_tables"] = {key: len(getattr(serving, key).tables)
                                for key in ("embed_card", "project_components", "project_fallback")}
    print("BF16 lookup check", metrics, flush=True)
    if metrics["policy_max_abs"] or metrics["value_max_abs"] or stats["retries"] != py["tie_rows"]:
        raise RuntimeError("BF16 lookup or retry mismatch")
    return metrics


def policy_gates(directory, model, vocab, config_id, microbench):
    cfg = model.config
    batches = policy_batches(vocab, cfg)
    widths = np.array([len(row["act_info"]) for batch in batches for row in batch])
    valid = np.arange(64) < widths[:, None]
    if len(widths) < 12_000 or (widths == 0).any():
        raise ValueError("insufficient real policy rows")
    fixture = directory / "policy.bin"
    write_fixture(fixture, POLICY, batches, cfg)
    reference = eager(model, batches, POLICY)
    actual, _ = native(directory, fixture)
    fp32 = compare(actual, reference, valid)
    value_fixture = directory / "value.bin"
    write_fixture(value_fixture, VALUE, batches, cfg)
    values, _ = native(directory, value_fixture)
    fp32["standalone_value_max_abs"] = max_abs(values, eager(model, batches, VALUE))
    print("Gate 1", directory.name, fp32, flush=True)

    frames = [bytes(tensor_frame(batch, cfg, fingerprint=config_id)[0]) for batch in batches]
    fp16 = []
    for margin in MARGINS:
        ref16, py_stats = python_fast(model, frames, config_id, margin)
        actual, stats = native(directory, fixture, "fp16", margin)
        row = dict(margin=margin, vs_fp32=compare(actual, reference, valid),
                   vs_fp16=compare(actual, ref16, valid), retries=stats["retries"],
                   python_retries=py_stats["tie_rows"], nonfinite=stats["nonfinite"])
        print("Gate 2", directory.name, row, flush=True)
        fp16.append(row)

    metrics = dict(fp32=fp32, fp16=fp16)
    if microbench is not None:
        write_fixture(directory / "bench.bin", POLICY, batches[:8], cfg)
        runs = [python_fast(model, frames[:8], config_id, MARGINS[0], benchmark=True)[1]
                for _ in range(6)]
        microbench["python"] = sorted(runs[1:], key=lambda r: r["wall_ms"])[2]
        # Give BF16 a fresh serving cache under the server's VRAM budget.
        fast._FP16_CACHE.pop(model, None)
        fast._TIE_CACHE.pop(model, None)
        torch.cuda.empty_cache()
        metrics["bf16"] = check_bf16(directory, model, frames[:8], config_id, valid[:8 * BATCH])
    return metrics


def delta_gate(directory, model, vocab):
    batches = delta_batches(vocab, model.config)
    fixture = directory / "delta.bin"
    write_fixture(fixture, DELTA, batches, model.config)
    reference = eager(model, batches, DELTA)
    actual, _ = native(directory, fixture)
    metrics = dict(delta_max_abs=max_abs(actual[:, 1], reference[:, 1]),
                   eot_value_max_abs=max_abs(actual[:, 0], reference[:, 0]), pairs=len(reference))
    print("Gate 1", directory.name, metrics, flush=True)
    return dict(fp32=metrics)


def check_memory(directory):
    # Recreate all rollout shapes, including the FP32 retry cache, on each load.
    _, stats = native(directory, directory / "policy.bin", "fp16", mode="leak")
    samples = [{k: s[k] for k in ("cuda_reserved", "cuda_allocated")} for s in stats["samples"]]
    print("Gate 3", samples, flush=True)
    # Allow a single allocator warmup. Require five identical post-release snapshots.
    if len(samples) < 6 or any(s != samples[1] for s in samples[2:]):
        raise RuntimeError("CUDA allocator did not stabilize")
    return samples


def benchmark(directory, metrics):
    actual, stats = native(directory, directory / "bench.bin", "fp16", mode="bench")
    if len(actual) != 8 * BATCH or stats["captures"] or stats["replays"] < 8:
        raise RuntimeError(f"expected warm 8 x 512 replay: {stats}")
    if any(not (0 < stats[k] < float("inf"))
           for k in ("h2d_ms", "forward_ms", "d2h_ms", "replay_ms", "wall_ms")):
        raise RuntimeError(f"invalid CUDA timings: {stats}")
    metrics["native"] = stats
    print("Gate 4", metrics, flush=True)


def calibrate(models):
    summary = []
    for i, margin in enumerate(MARGINS):
        rows = [m["fp16"][i] for m in models.values() if "fp16" in m]
        item = dict(margin=margin, retries=sum(r["retries"] for r in rows),
                    nonfinite=sum(r["nonfinite"] for r in rows))
        for ref in ("vs_fp32", "vs_fp16"):
            hits = sum(r[ref]["hits"] for r in rows)
            n = sum(r[ref]["rows"] for r in rows)
            item[ref] = dict(hits=hits, rows=n, top1=hits / n)
        # A combined score can hide a regression on a single checkpoint.
        item["pass"] = all(r[ref]["top1"] >= TOP1_LIMIT
                           for r in rows for ref in ("vs_fp32", "vs_fp16"))
        print("Gate 2 combined", item, flush=True)
        summary.append(item)
    return summary


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    bench = {"rows": 8 * BATCH, "margin": MARGINS[0],
             "gpu-verified.log": {"wall_ms": 89.896, "replay_ms": 49.966}}
    models = {}
    for name, path in CHECKPOINTS.items():
        directory = OUT / name
        manifest = export_checkpoint(path, directory)
        model, vocab = load_checkpoint(path, "cuda")
        model.eval()
        slot = (model, vocab, model.config, vocab.get("TAG_406", 0),
                *eot_mask_tag_ids(vocab, model.config))
        server = SimpleNamespace(wire_configs={}, worker=None, static_weights=False)
        wire = AutoServer.wire_config(server, 0, slot)
        if any(manifest[k] != v for k, v in wire.items()):
            raise ValueError(f"{name} export differs from AutoServer.wire_config")
        if name == "propA_16x_s44":
            models[name] = delta_gate(directory, model, vocab)
        else:
            models[name] = policy_gates(directory, model, vocab, wire["slim_config_id"],
                                         bench if name == "r12a-mild" else None)
        del slot, model
        torch.cuda.empty_cache()

    calibration = calibrate(models)
    memory = check_memory(OUT / "r12a-mild")
    benchmark(OUT / "r12a-mild", bench)
    fp32_ok = all(v <= ABS_LIMIT for m in models.values() for k, v in m["fp32"].items()
                  if k.endswith("_max_abs"))
    # Choose the smallest common passing margin; keep compatibility measurements visible.
    passing = [row["margin"] for row in calibration if row["pass"]]
    report = dict(models=models, calibration=calibration, vram=memory, benchmark=bench, fp32_pass=fp32_ok,
                  recommended_margin=passing[0] if passing else None)
    (OUT / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not fp32_ok or not passing:
        raise SystemExit(f"FAIL: FP32 pass={fp32_ok}, passing margins={passing}")
    print(f"PASS gates 1-4 | recommended margin {passing[0]} | "
          f"{calibration[0]['vs_fp32']['rows']} policy evaluations | nonfinite=0")


if __name__ == "__main__":
    main()
