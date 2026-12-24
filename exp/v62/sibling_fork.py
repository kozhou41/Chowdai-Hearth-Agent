"""Training-only sibling capture, frozen value features and residual fitting."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

EXP = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(EXP.parent))


# Capture and encoding

@torch.inference_mode()
def extract_value_feat(model, batch):
    """Tap the actual gather(norm(x), value_pos) input, including cached fast paths."""
    if model.training:
        raise ValueError("frozen feature extraction requires model.eval()")
    features = []
    hook = model.value_head.register_forward_pre_hook(
        lambda _, inputs: features.append(inputs[0].squeeze(1)))
    try:
        _, v0 = model(batch, value_only=True)
    finally:
        hook.remove()
    h, = features
    return h, v0


def _is_own_end(eot):
    events = eot.get("Events") or []
    return bool(events and isinstance(events[-1], dict)
                and events[-1].get("EventType") == 6 and events[-1].get("IsOwn") == 1)


def masked_step(encoder, eot):
    from exp.v62.eot_mask import mask_v62_eot_jsonl

    # EventCursor can be absolute, but Events is just the tail at that cursor.
    if not _is_own_end(eot):
        raise ValueError("Events must end with an own end-turn event")
    events = eot["Events"]
    game = {f"EventsSeat{eot['Seat']}": events}
    sample = dict(eot, EventCursor=len(events))
    return encoder.encode_jsonl_step(*mask_v62_eot_jsonl(game, sample))


def load_extractor(args):
    from exp.v62.gpu_server import load_v62
    from exp.v62.encoder_v2 import V622Encoder

    model, tok = load_v62(args.ckpt, None)
    cfg = model.config
    if cfg.version not in ("v6.2.2", "v6.2.3"):
        raise ValueError("sibling features require a V622Model")
    dtype = torch.bfloat16 if args.device == "cuda" and not args.fp32 else torch.float32
    model.requires_grad_(False).to(device=args.device, dtype=dtype)
    model.build_card_cache(tok)
    encoder = V622Encoder(tok, cfg.n_card_tokens, getattr(cfg, "max_events", 64),
                          cfg.max_refs, cfg.max_entities, cfg.max_seq_len,
                          cfg.categorical, cfg.canonical_hand_slot)
    return model, encoder


def encode_jsonl(source, dest, model, encoder, batch_size=32, audit=None):
    """Bound large state/event objects to one inference batch. Keep failed rows aligned."""
    from exp.v62.encoder_v2 import collate_steps_v2

    weight = model.tok_emb.weight
    metadata, pending = [], []
    h, v0 = [], []

    def flush():
        if not pending:
            return
        batch = collate_steps_v2([p[1] for p in pending], encoder.tokenizer, use_cache=True)
        batch = {k: t.to(weight.device, dtype=weight.dtype if t.is_floating_point() else t.dtype)
                 for k, t in batch.items()}
        hidden, logits = extract_value_feat(model, batch)
        hidden, logits = hidden.half().cpu(), logits.float().cpu()
        if not torch.isfinite(hidden).all() or not torch.isfinite(logits).all():
            raise ValueError("non-finite sibling feature or logit")
        for j, (index, _) in enumerate(pending):
            h[index], v0[index] = hidden[j], logits[j].item()
        pending.clear()

    missing = torch.zeros(model.config.d_model, dtype=torch.float16)
    with Path(source).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if audit is not None and audit[1] > 0:
                audit[0].write(line.rstrip("\n") + "\n")
                audit[1] -= 1
            row = json.loads(line)
            sides = [row.pop("EotA"), row.pop("EotB")]
            meta = {re.sub(r"(?<!^)(?=[A-Z])", "_", k).lower(): v for k, v in row.items()}
            metadata.append(meta)
            for side, eot in zip(("a", "b"), sides):
                meta["has_eot_" + side] = eot is not None
                h.append(missing)
                v0.append(float("nan"))
                if eot is not None:
                    meta["eot_hash_" + side] = eot.get("Hash")
                    meta["last_event_own_end_" + side] = _is_own_end(eot)
                    if not meta["last_event_own_end_" + side]:
                        continue
                    pending.append((len(h) - 1, masked_step(encoder, eot)))
                    if len(pending) >= batch_size:
                        flush()
    flush()
    shard = dict(metadata=metadata)
    for i, side in enumerate(("a", "b")):
        shard["h_" + side] = torch.stack(h[i::2]) if h else missing.new_empty((0, len(missing)))
        shard["v0_" + side] = torch.tensor(v0[i::2], dtype=torch.float32)
        shard["z_" + side] = torch.tensor([
            float("nan") if m.get("own_win_" + side) is None else m["own_win_" + side]
            for m in metadata], dtype=torch.float32)
    shard["d"] = shard["z_b"] - shard["z_a"]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    torch.save(shard, tmp)
    tmp.replace(dest)
    return metadata


def server_cmd(a):
    cmd = [sys.executable, str(EXP / "v62/gpu_server.py"), "--port", "0", "--device", a.device,
           "--v62-ckpt0", str(a.ckpt.resolve()), "--no-bf16" if a.fp32 else "--bf16",
           "--policy-logit-scale0", str(a.policy_logit_scale),
           "--max-batch", str(a.max_batch), "--coalesce-ms", str(a.coalesce_ms)]
    if a.opp_ckpt:
        cmd.extend(["--legacy-ckpt1" if a.legacy_opp else "--v62-ckpt1", str(a.opp_ckpt.resolve())])
        if not a.legacy_opp:
            cmd.extend(["--policy-logit-scale1", str(a.policy_logit_scale)])
    return cmd


@contextmanager
def local_server(a):
    log = a.out_dir / "server.log"
    with log.open("wb") as output, log.open("rb") as reader:
        proc = subprocess.Popen(server_cmd(a), cwd=EXP, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                offset = reader.tell()
                line = reader.readline()
                if not line.endswith(b"\n"):
                    reader.seek(offset)
                    time.sleep(.1)
                elif line.startswith(b"READY "):
                    yield int(line.split()[1])
                    return
            raise RuntimeError(f"server startup failed: see {log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def engine_cmd(a, port, first, count, raw):
    url = f"gpu:127.0.0.1:{port}"
    opts = dict(first=first, seeds=count, model=url + "/0",
                opp_model=url + "/1" if a.opp_ckpt else "self", out=raw,
                record=0, include_privileged=0)
    for key in ("workers", "cross_decks", "max_roots_per_game", "replicates",
                "continuation_mode", "continuation_temp", "aa_check", "observer_parity",
                "include_pruned_first_action", "decks", "primary_decks"):
        if getattr(a, key) is not None:
            opts[key] = getattr(a, key)
    for flag in a.engine_option:
        key, sep, value = flag.partition("=")
        if not sep or not re.fullmatch("[a-z_0-9]+", key) or key in opts:
            raise ValueError(f"invalid or duplicate engine option: {flag}")
        opts[key] = value
    return [str(EXP / "bin/fasterstone-sibling-fork/Experiment.exe"), "autostone-sibling-fork",
            *(f"{k}={v}" for k, v in opts.items())]


def pilot_summary(rows, counters, seconds, size):
    seconds = max(seconds, time.get_clock_info("perf_counter").resolution)
    # Each chunk owns disjoint physical seeds, so no root keys need survive it.
    totals, strata, discord, decks, turns = counters
    usable, roots = set(), set()
    flags = ("policy_ev_diverged", "policy_top_pruned", "in_finalists_b")
    failed = asym = det = matched = 0
    for m in rows:
        key = tuple(m[k] for k in ("seed", "seat", "swap", "turn", "ordinal"))
        if key not in roots:
            roots.add(key)
            decks[f"{m['deck_a']} vs {m['deck_b']}"] += 1
            turns[m["turn"]] += 1
        if any(m["has_eot_" + side] and m.get("last_event_own_end_" + side) is not True
               for side in ("a", "b")):
            totals["non_own_end_eot"] += 1
        a_ok, b_ok = (m["has_eot_" + side] and m.get("error_" + side) is None
                      and m.get("own_win_" + side) is not None for side in ("a", "b"))
        good = a_ok and b_ok and m.get("error") is None and not m.get("aa_mismatch")
        ok = good and m["scope"] == "full_line_eot"
        if not (m["is_random_a"] or m["is_random_b"]) and m["scope"] == "full_line_eot":
            det += 1
            matched += int(ok)
        failed += int(not good)
        asym += int(a_ok != b_ok)
        if ok:
            if key not in usable:
                usable.add(key)
                totals.update(flag for flag in flags if m.get(flag))
            strata[m["stratum"]] += 1
            discord[m["stratum"]] += int(m["own_win_a"] != m["own_win_b"])
    totals.update(roots=len(roots), usable=len(usable), pairs=len(rows),
                  det=det, matched=matched, failed=failed, asym=asym)
    return dict(roots=totals["roots"], usable_roots=totals["usable"], pair_replicates=totals["pairs"],
                elapsed_s=seconds, usable_roots_per_hr=3600 * totals["usable"] / seconds,
                pair_replicates_per_hr=3600 * totals["pairs"] / seconds,
                **{flag + "_rate": totals[flag] / max(1, totals["usable"]) for flag in flags},
                discordance_overall=sum(discord.values()) / max(1, sum(strata.values())),
                discordance_by_stratum={k: discord[k] / n for k, n in strata.items()},
                exact_match_rate_det=totals["matched"] / totals["det"] if totals["det"] else None,
                failure_rate=totals["failed"] / max(1, totals["pairs"]), asym_failures=totals["asym"],
                bytes_per_root=size / max(1, totals["roots"]), aa_mismatches=totals["aa_mismatches"],
                observer_parity_mismatches=totals["observer_parity_mismatches"],
                non_own_end_eot=totals["non_own_end_eot"],
                engine_errors=totals["errors"], deck_coverage=decks, turn_coverage=turns)


def capture(a):
    out = a.out_dir.resolve()
    chunks = range(a.first, a.first + a.seeds, a.chunk_seeds)
    if a.dry_run:
        print(json.dumps(dict(server=server_cmd(a), chunks=[
            engine_cmd(a, "<port>", s, min(a.chunk_seeds, a.first + a.seeds - s), out / f"{s}.jsonl")
            for s in chunks])))
        return
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.pt")) or (out / "audit.jsonl").exists():
        raise FileExistsError("use a new capture directory; existing artifacts will not be overwritten")
    start = time.perf_counter()
    counters = tuple(Counter() for _ in range(5))
    size = 0
    env = dict(os.environ, DOTNET_gcServer="0")
    dotnet = Path(shutil.which("dotnet") or "dotnet").resolve().parent
    if any((dotnet / "shared/Microsoft.NETCore.App").glob("10.*")):
        env.setdefault("DOTNET_ROOT_X64", str(dotnet))
    with local_server(a) as port, (out / "audit.jsonl").open("x", encoding="utf-8") as stream:
        audit = [stream, a.audit_raw_roots]
        model, encoder = load_extractor(a)
        for first in chunks:
            if shutil.disk_usage(out).free < 10.5 * 2**30:
                raise OSError(f"less than 10.5 GiB free in {out}")
            count = min(a.chunk_seeds, a.first + a.seeds - first)
            dest = out / f"shard-{first}.pt"
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                raw = Path(tmp) / "pairs.jsonl"
                run = subprocess.run(engine_cmd(a, port, first, count, raw), cwd=EXP,
                                     env=env, capture_output=True)
                lines = [line for line in run.stdout.splitlines() if line.lstrip().startswith(b"{")]
                if run.returncode or not lines:
                    raise RuntimeError((run.stdout + run.stderr)[-3000:].decode(errors="replace"))
                summary = json.loads(lines[-1])
                counters[0].update({k: summary[k] for k in ("errors", "aa_mismatches",
                                                            "observer_parity_mismatches")})
                metadata = encode_jsonl(raw, dest, model, encoder, a.batch_size, audit)
                raw.unlink()
                if len(metadata) != summary["pairs"]:
                    raise ValueError(f"engine pair count mismatch for {first}")
            stream.flush()
            size += dest.stat().st_size
            report = pilot_summary(metadata, counters, time.perf_counter() - start, size)
            (out / "pilot_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


def positive(value):
    if int(value) <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--data-dir", type=Path, required=True)
    fit_parser.add_argument("--out-dir", type=Path)
    cap = sub.add_parser("capture")
    encode = sub.add_parser("encode-jsonl")
    for p in (cap, encode):
        p.add_argument("--ckpt", "--learner-ckpt", required=True, type=Path)
        p.add_argument("--batch-size", type=positive, default=32)
        p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if p is cap else "cpu")
        p.add_argument("--fp32", action="store_true")
    encode.add_argument("--jsonl", "--input", type=Path, required=True)
    encode.add_argument("--out", type=Path, required=True)
    cap.add_argument("--opp-ckpt", type=Path, help="omit for self-play")
    cap.add_argument("--legacy-opp", action="store_true")
    cap.add_argument("--policy-logit-scale", type=float, default=0.0)
    cap.add_argument("--max-batch", type=int, default=256)
    cap.add_argument("--coalesce-ms", type=float, default=3.0)
    cap.add_argument("--out-dir", type=Path, required=True)
    cap.add_argument("--first", type=int, default=0)
    cap.add_argument("--seeds", type=positive, required=True)
    cap.add_argument("--chunk-seeds", "--seeds-per-chunk", type=positive, default=64)
    cap.add_argument("--audit-raw-roots", type=int, default=64)
    cap.add_argument("--workers", type=positive, default=4)
    cap.add_argument("--max-roots-per-game", type=positive, default=2)
    cap.add_argument("--replicates", type=positive, default=1)
    cap.add_argument("--continuation-mode", choices=["pure", "search"], default="pure")
    cap.add_argument("--continuation-temp", type=float, default=0.)
    for name in ("cross-decks", "aa-check", "observer-parity", "include-pruned-first-action"):
        cap.add_argument("--" + name, type=int, choices=(0, 1), nargs="?", const=1,
                         default=int(name == "cross-decks"))
    cap.add_argument("--decks", "--decks-file")
    cap.add_argument("--primary-decks")
    cap.add_argument("--engine-option", action="append", default=[], metavar="KEY=VALUE")
    cap.add_argument("--dry-run", action="store_true")
    a = parser.parse_args(argv)
    if a.command == "capture":
        capture(a)
    elif a.command == "encode-jsonl":
        encode_jsonl(a.jsonl, a.out, *load_extractor(a), a.batch_size)
    else:
        print(json.dumps(fit(a)))



# Residual fitting


def seed_split(seed):
    bucket = zlib.crc32(str(seed).encode()) % 100
    return "train" if bucket < 70 else "val" if bucket < 85 else "test"


def exclusion(row):
    if row.get("error") is not None:
        return "error"
    for key, reason in (("terminal_during_force", "terminal"), ("diverged_during_force", "diverged")):
        if any(row.get(key + suffix) for suffix in ("", "_a", "_b")):
            return reason
    if (row["scope"] != "full_line_eot" or not (row["has_eot_a"] and row["has_eot_b"])
            or row.get("last_event_own_end_a") is not True or row.get("last_event_own_end_b") is not True):
        return "non_eot"
    return None


def load_roots(data_dir):
    """Assign physical seeds first; reduce replicas across shard boundaries."""
    excluded = Counter(error=0, terminal=0, diverged=0, non_eot=0)
    groups = {split: {} for split in ("train", "val", "test")}
    columns = ("h_a", "h_b", "v0_a", "v0_b", "z_a", "z_b", "d")
    chunks = []
    offset = 0
    for path in sorted(Path(data_dir).glob("*.pt")):
        if path.name == "residual.pt":
            continue
        shard = torch.load(path, map_location="cpu", weights_only=True)
        keep = []
        for i, row in enumerate(shard["metadata"]):
            reason = exclusion(row)
            if reason:
                excluded[reason] += 1
                continue
            split = groups[seed_split(row["seed"])]
            key = tuple(row[k] for k in ("seed", "seat", "swap", "turn", "ordinal")) + (
                json.dumps(row["path_a"], sort_keys=True), json.dumps(row["path_b"], sort_keys=True))
            if key not in split:
                split[key] = (row, [])
            split[key][1].append(offset + len(keep))
            keep.append(i)
        if keep:
            chunks.append({k: shard[k][keep] for k in columns})
            offset += len(keep)
    if not chunks:
        raise ValueError(f"No usable roots under {data_dir}; excluded={dict(excluded)}")
    rows = {k: torch.cat([chunk[k] for chunk in chunks]) for k in columns}
    del chunks, shard
    if not all(torch.isfinite(t).all() for t in rows.values()):
        raise ValueError("Non-finite feature, logit or outcome in a usable pair")
    result = {}
    for name, split in groups.items():
        # Sort so parallel capture completion order does not affect optimization.
        items = [split[key] for key in sorted(split)]
        if not items:
            continue
        counts = torch.tensor([len(ids) for _, ids in items])
        idx = torch.tensor([i for _, ids in items for i in ids])
        root = torch.arange(len(items)).repeat_interleave(counts)

        def average(k):
            x = rows[k][idx].float()
            sums = x.new_zeros((len(items), *x.shape[1:])).index_add_(0, root, x)
            return sums / counts.view(-1, *([1] * (x.ndim - 1)))

        result[name] = dict(metadata=[row for row, _ in items], replicates=counts, d=average("d"))
        for k in ("h", "v0", "z"):
            result[name][k] = torch.stack([average(k + "_a"), average(k + "_b")], dim=1)
    return result, dict(excluded)


class Residual(torch.nn.Module):
    def __init__(self, width, intercept_only=False):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(()))
        self.weight = None if intercept_only else torch.nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return self.bias.expand(x.shape[:-1]) if self.weight is None else x @ self.weight + self.bias


def paired_loss(v0, delta, z, d):
    logits = v0 + delta
    pa, pb = logits.sigmoid().unbind(1)
    return ((pb - pa - d).square().mean()
            + 0.25 * F.binary_cross_entropy_with_logits(logits, z)
            + 0.02 * delta.square().mean())


def train_residual(train, val, intercept_only):
    gen = torch.Generator().manual_seed(1219)
    model = Residual(train["h"].size(-1), intercept_only)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    best, history = float("inf"), []
    for _ in range(5):
        for idx in torch.randperm(len(train["d"]), generator=gen).split(256):
            h, v0, z, d = (train[k][idx] for k in ("h", "v0", "z", "d"))
            flip = torch.rand(len(idx), generator=gen) < .5
            for x in (h, v0, z):
                x[flip] = x[flip].flip(1)
            d[flip] *= -1
            opt.zero_grad(set_to_none=True)
            loss = paired_loss(v0, model(h), z, d)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            score = paired_loss(val["v0"], model(val["h"]), val["z"], val["d"]).item()
        history.append(score)
        if score >= best:
            break
        best = score
        state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, history


def clustered(values, seeds):
    """Root-weighted mean and cluster sandwich SE, not an unweighted mean of seeds."""
    values = np.asarray(values, dtype=np.float64)
    ids, inverse = np.unique(seeds, return_inverse=True)
    n, g = len(values), len(ids)
    mean = float(values.mean()) if n else None
    out = dict(roots=n, seeds=g, mean=mean, se=None, ci90=None)
    if g >= 2:
        scores = np.bincount(inverse, weights=values - mean)
        se = float(np.linalg.norm(scores) * np.sqrt(g / (g - 1)) / n)
        margin = 1.6448536269514722 * se
        out.update(se=se, ci90=[mean - margin, mean + margin])
    return out


def paired_utility(prob, d, seeds):
    # A was chosen in the captured game. Ties retain A and contribute zero.
    return clustered((prob[:, 1] > prob[:, 0]) * d, seeds)


def movement_stats(dp, seeds):
    # Resample complete seed clusters, keeping both siblings together.
    ids, inv = np.unique(seeds, return_inverse=True)
    quantiles = (.5, .95)
    point = np.quantile(dp, quantiles)
    out = {k: dict(value=float(v), se=None, ci90=None) for k, v in zip(("median", "p95"), point)}
    if len(ids) > 1:
        rng = np.random.default_rng(1219)
        draws = []
        for _ in range(400):
            counts = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
            draws.append(np.quantile(np.repeat(dp, counts[inv], axis=0), quantiles))
        for stats, sample in zip(out.values(), np.array(draws).T):
            stats.update(se=float(sample.std(ddof=1)), ci90=np.quantile(sample, [.05, .95]).tolist())
    return out


@torch.no_grad()
def test_metrics(model, test):
    rows, d, z = test["metadata"], test["d"], test["z"]
    seeds = np.array([row["seed"] for row in rows])
    v0 = test["v0"]
    logits = v0 + model(test["h"])
    old, new = v0.sigmoid(), logits.sigmoid()
    old_b, new_b = (p[:, 1] > p[:, 0] for p in (old, new))
    discordant = d != 0
    report = dict(utility=paired_utility(new, d, seeds),
                  old_utility=clustered(old_b * d, seeds),
                  utility_gain_vs_old=clustered((new_b.float() - old_b.float()) * d, seeds),
                  oracle_in_pair_gain=clustered(d.clamp_min(0), seeds),
                  changed_choice_share=clustered(new_b != old_b, seeds),
                  switch_from_a_share=clustered(new_b, seeds),
                  movement=movement_stats((new - old).abs().numpy(), seeds))
    for key in ("in_finalists_b", "stratum"):
        labels = np.array([str(row[key]).lower() for row in rows])
        report["utility_by_" + key] = {
            label: paired_utility(new[labels == label], d[labels == label], seeds[labels == label])
            for label in sorted(set(labels.tolist()))}
    for name, values in {
        "paired_mse": [(p[:, 1] - p[:, 0] - d).square() for p in (old, new)],
        "bce": [F.binary_cross_entropy_with_logits(v, z, reduction="none").mean(1) for v in (v0, logits)],
        "brier": [(p - z).square().mean(1) for p in (old, new)],
    }.items():
        before, after = values
        report[name] = dict(before=clustered(before, seeds), after=clustered(after, seeds),
                            improvement=clustered(before - after, seeds))
        if name != "paired_mse":
            report[name]["drift_ok"] = report[name]["improvement"]["mean"] >= -.002
    report["discordant_accuracy"] = {
        name: clustered((pick == (d > 0))[discordant], seeds[discordant.numpy()])
        for name, pick in (("before", old_b), ("after", new_b))}
    u = report["utility"]
    gates = dict(lower_90_positive=u["ci90"] is not None and u["ci90"][0] > 0,
                 gain_at_least_005=u["mean"] >= .005, brier_drift=report["brier"]["drift_ok"],
                 median_dp=report["movement"]["median"]["value"] <= .01,
                 p95_dp=report["movement"]["p95"]["value"] <= .05)
    report.update(gates=gates, passed=all(gates.values()))
    return report


def fit(args):
    # Small dense CPU batches are slower with large OpenMP thread pools.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _fit_cpu(args)
    finally:
        torch.set_num_threads(threads)


def _fit_cpu(args):
    out = Path(args.out_dir or args.data_dir)
    splits, excluded = load_roots(args.data_dir)
    if len(splits) != 3:
        raise ValueError(f"Need usable train, val and test roots; got {list(splits)}; excluded={excluded}")
    train = splits["train"]["h"]
    mean = train.mean((0, 1))
    std = train.std((0, 1), unbiased=False).clamp_min(1e-5)
    report = dict(excluded=excluded, splits={})
    for name, data in splits.items():
        data["h"] = (data["h"] - mean) / std
        report["splits"][name] = dict(roots=len(data["d"]), pairs=int(data["replicates"].sum()),
                                     seeds=len({r["seed"] for r in data["metadata"]}))
    weights = dict(mean=mean, std=std)
    for name in ("linear", "intercept"):
        model, history = train_residual(splits["train"], splits["val"], name == "intercept")
        weights[name] = model.state_dict()
        report[name] = dict(val_loss=history, **test_metrics(model, splits["test"]))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(weights, out / "residual.pt")
    (out / "fit_report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
