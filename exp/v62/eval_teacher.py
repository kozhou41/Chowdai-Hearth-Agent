"""Evaluate a variable search budget against the standard legacy opponent."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import tempfile
import time

if __package__:
    from . import eval_live as live
else:
    import eval_live as live

C5 = {"兆示鲜血K", "控制鲜血K", "脏牧", "恩佐斯贼", "爆牌贼"}
BUDGET = dict(rollout_k=16, gumbel_m=12, ev_rerank_top=6, ev_worlds=12, ev_max_per_root=0,
              ev_keep_policy_top=0, ev_fresh_worlds=0, lethal_k=64, lethal_ms=15,
              rollout_temp=0.7, ev_prior_lambda=0.0, prior_temp=1.0, policy_logit_scale=30.0,
              q_agg="world2max", anti_optimism=1, plan_reuse=1, exact_lethal=1)
REPLY = dict(reply_mode="none", reply_top=4, reply_blend=1.0, trunc_plies=2, trunc_worlds=6,
             trunc_rollout_k=1, trunc_opp="self", trunc_temp=0.0, trunc_margin=0.0)
BITS = {"ev_keep_policy_top", "ev_fresh_worlds", "anti_optimism", "plan_reuse", "exact_lethal"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.set_defaults(command="eval-v6", mode="search", zero_search=False,
                   use_q_head=False, v62_eot_mask=True, opp_is_v62=False)
    p.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--value-ckpt", type=Path, default=None)
    p.add_argument("--v62-eot-only-value", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--engine-dll", type=Path, default=live.EXP / "bin/fasterstone-sparse-search-1218/Experiment.dll")
    p.add_argument("--opp-ckpt", type=Path, default=live.LEGACY)
    p.add_argument("--opp-mode", choices=("search", "pure"), default="search")
    p.add_argument("--decks-file", default="standard-decks-legend18.json")
    p.add_argument("--primary-decks", default="all")
    p.add_argument("--cross-decks", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ref-summary", type=Path)
    for key, value in dict(seeds=306, shard_seeds=17, workers=4, local_servers=2, local_slots=8).items():
        p.add_argument("--" + key.replace("_", "-"), type=live.positive, default=value)
    choices = dict.fromkeys(BITS, (0, 1))
    choices["q_agg"] = ("world2max", "world2max_lethal", "mean", "max")
    choices["reply_mode"] = ("none", "trunc_crn")
    choices["trunc_opp"] = ("self", "v63fast", "v5fast")
    for key, value in dict(BUDGET, **REPLY, first=7200000, max_shard_errors=0, server_max_batch=0,
                           server_coalesce_ms=-1.0).items():
        p.add_argument("--" + key.replace("_", "-"), type=type(value), default=value, choices=choices.get(key))
    a = p.parse_args(argv)
    if a.v62_eot_only_value and a.value_ckpt is None:
        p.error("--v62-eot-only-value requires --value-ckpt")
    if a.reply_mode == "trunc_crn":
        if a.ev_rerank_top != 0:
            p.error("--reply-mode trunc_crn requires --ev-rerank-top 0")
        for key in ("reply_top", "trunc_plies", "trunc_worlds", "trunc_rollout_k"):
            if getattr(a, key) < 1:
                p.error(f"--{key.replace('_', '-')} must be at least 1")
        if not 0 <= a.reply_blend <= 1 or not 0 <= a.trunc_margin <= 1:
            p.error("--reply-blend and --trunc-margin must be in [0, 1]")
        if not a.trunc_temp >= 0:
            p.error("--trunc-temp must be nonnegative")
    live.max_shard_errors(a)
    return a


def budget(a):
    opts = {k: getattr(a, k) for k in BUDGET}
    if a.reply_mode == "trunc_crn":
        opts.update({k: getattr(a, k) for k in REPLY})
    return opts


def flags(a):
    opts = dict(budget(a), record=0, include_privileged=0, mull_draws=16, temp=0, mull_temp=0,
                deterministic_search=1, end_turn_completion=0, root_dedupe_pos=1,
                ev_rerank_rollout=int(a.ev_rerank_top > 0), eot_eval="neural", q_norm="minmax",
                search_mode="gumbel", opp_ev_max_per_root=0, opp_ev_keep_policy_top=0,
                opp_ev_fresh_worlds=0, opp_ev_worlds=12, opp_prior_temp=1)
    opts.pop("policy_logit_scale")  # Applied by live.server to model 0 only.
    opts.update(x.split("=", 1) for x in (live.OPP_PURE if a.opp_mode == "pure" else live.OPP))
    if a.reply_mode == "trunc_crn":
        opts.update(reply_gate="always", opp_reply_mode="none")
    return [f"{k}={v}" for k, v in opts.items()]


def verify_teacher(s, a, count, swap=False):
    if (s.get("record") is not False or s.get("swap_decks") is not swap or s.get("zero_search")
            or s.get("mull_draws") != 16 or s.get("gate_random_triggered") != 0
            or not 0 <= s["errors"] <= a.max_shard_errors or s["games"] + s["errors"] != 2 * count):
        raise ValueError(f"Invalid rollout: {s}")
    learner = {**live.SEARCH, **live.GATE_DEFAULTS}
    for key, value in budget(a).items():
        field = key.title().replace("_", "")
        if field in learner:
            learner[field] = bool(value) if key in BITS else value
    opp = live.POLICY if a.opp_mode == "pure" else live.SEARCH
    for name, expected in (("learner_cfg", learner), ("opp_cfg", {**opp, **live.GATE_DEFAULTS})):
        if s.get(name) != expected:
            raise ValueError(f"{name}: expected {expected}, got {s.get(name)}")


def slice_stats(games):
    groups = {k: [] for k in ("S1", "S2", "OwnC5", "OwnC5_S2", "OppC5", "OwnC5_vs_C5", "OwnO13_vs_O13")}
    for r in games.values():
        score = live.score(r)
        groups[f"S{r['Seat']}"].append(score)
        sw = bool(r.get("Swap", 0))
        ld = r["Opponent"] if sw else r["Primary"]
        od = r["Primary"] if sw else r["Opponent"]
        if ld in C5:
            groups["OwnC5"].append(score)
            if r["Seat"] == 2:
                groups["OwnC5_S2"].append(score)
        if od in C5:
            groups["OppC5"].append(score)
            if ld in C5:
                groups["OwnC5_vs_C5"].append(score)
        elif ld not in C5:
            groups["OwnO13_vs_O13"].append(score)
    return {k: dict(games=len(v), overall=mean(v) if v else None) for k, v in groups.items()}


def paired_vs_ref(games, path):
    if path.is_file():
        path = path.parent
    folder = path / "shards" if (path / "shards").is_dir() else path
    clusters, seen = {}, set()
    for file in folder.glob("*.json"):
        meta = json.loads(file.read_bytes())
        for r in meta.get("rows", []):
            key = r["Seed"], r["Seat"], int(r.get("Swap", meta.get("swap_decks", False)))
            if key not in games:
                continue
            row = games[key]
            if key in seen or any(row[k] != r[k] for k in ("Primary", "Opponent")):
                raise ValueError(f"Ambiguous reference matchup: {key}")
            seen.add(key)
            clusters.setdefault(key[0], []).append(100 * (live.score(row) - live.score(r)))
    values = list(map(mean, clusters.values()))
    delta, ci = mean(values) if values else None, None
    if len(values) > 1:
        radius = 1.96 * stdev(values) / math.sqrt(len(values))
        ci = [max(-100, delta - radius), min(100, delta + radius)]
    return dict(games=len(seen), seeds=len(values), delta_pp=delta, ci95_pp=ci)


def digest(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()


def check_identity(meta, identity):
    if "value_ckpt" in meta and "value_ckpt" not in identity:
        raise ValueError("Shard identity mismatch: value_ckpt. Use a separate output directory.")
    for key, expected in identity.items():
        if meta.get(key) != expected:
            raise ValueError(f"Shard identity mismatch: {key}. Use a separate output directory.")


def shard_identity(a):
    identity = dict(learner_budget=budget(a), opp_mode=a.opp_mode, cross_decks=a.cross_decks,
                    decks_file=live.resolve_decks_file(a.decks_file), primary_decks=a.primary_decks)
    files = ["ckpt", "opp_ckpt", "engine_dll"]
    if a.value_ckpt is not None:
        files.append("value_ckpt")
        identity["v62_eot_only_value"] = a.v62_eot_only_value
    for name in files:
        path = getattr(a, name).resolve(strict=True)
        setattr(a, name, path)
        identity[name] = str(path)
        identity[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return identity


@contextmanager
def server(a, i):
    if not a.v62_eot_only_value:
        with live.server(a, i) as port:
            yield port
        return

    device = live.resolve_device(a.device)
    cmd = [live.PYTHON, live.EXP / "v62/gpu_server.py", "--port", "0", "--device", device,
           "--v62-ckpt0", a.ckpt, "--v62-value-ckpt0", a.value_ckpt, "--v62-eot-only-value",
           "--policy-logit-scale0", str(a.policy_logit_scale), "--legacy-ckpt1", a.opp_ckpt]
    if a.server_max_batch > 0:
        cmd.extend(["--max-batch", str(a.server_max_batch)])
    if a.server_coalesce_ms >= 0:
        cmd.extend(["--coalesce-ms", str(a.server_coalesce_ms)])
    if device == "cuda":
        cmd.append("--bf16")
    log = a.out_dir / f"gpu{i}.log"
    with log.open("wb") as output, log.open("rb") as reader:
        proc = subprocess.Popen(cmd, cwd=live.EXP, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while proc.poll() is None and time.monotonic() < deadline:
                offset = reader.tell()
                line = reader.readline()
                if not line.endswith(b"\n"):
                    reader.seek(offset)
                    time.sleep(.1)
                elif line.startswith(b"READY "):
                    port = int(line.split()[1])
                    try:
                        yield port
                    finally:
                        if proc.poll() is None:
                            live.control_rpc(port, "shutdown")
                            proc.wait(timeout=10)
                    return
            raise RuntimeError(f"GPU server failed to start. See {log}")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def evaluate(a):
    a.out_dir = a.out_dir.resolve()
    folder = a.out_dir / "shards"
    folder.mkdir(parents=True, exist_ok=True)
    identity = shard_identity(a)
    end = a.first + a.seeds
    jobs = {folder / f"{s}_s{int(swap)}.json": (s, min(a.shard_seeds, end - s), swap)
            for s in range(a.first, end, a.shard_seeds) for swap in ([False, True] if a.cross_decks else [False])}
    games, errors = {}, 0
    intervals = []
    shard_count = len(jobs)
    for file in folder.glob("*.json"):
        meta = json.loads(file.read_bytes())
        check_identity(meta, identity)
        if file not in jobs:
            raise ValueError(f"Unexpected shard: {file}")
        first, count, swap = jobs.pop(file)
        s = meta["rollout_summary"]
        verify_teacher(s, a, count, swap)
        if digest(meta["rows"]) != meta["sha256"]:
            raise ValueError(f"Corrupt shard: {file}")
        games.update(live.compact(map(json.dumps, meta["rows"]), first, count, False, s["errors"],
                                  swapped=swap, key_swap=True))
        errors += s["errors"]
        if "start" in meta and "end" in meta:
            intervals.append((meta["start"], meta["end"]))

    def run(item):
        i, (file, (first, count, swap)) = item
        gpu = f"gpu:127.0.0.1:{ports[i % len(ports)]}"
        start = time.time()
        with tempfile.TemporaryDirectory(dir=a.out_dir) as tmp:
            out = Path(tmp) / "games.rollout.jsonl"
            cmd = [live.DOTNET, a.engine_dll, "autostone-rollout", f"first={first}", f"seeds={count}",
                   f"workers={a.workers}", f"decks={identity['decks_file']}", f"swap_decks={int(swap)}",
                   f"model={gpu}/0", f"opp_model={gpu}/1", f"out={out}", *flags(a)]
            if a.primary_decks != "all":
                cmd.append(f"primary_decks={a.primary_decks}")
            proc = subprocess.run(cmd, cwd=live.EXP, capture_output=True, env=dict(os.environ, DOTNET_gcServer="0"))
            lines = [x for x in proc.stdout.splitlines() if x.lstrip().startswith(b"{")]
            if proc.returncode or not lines:
                raise RuntimeError((proc.stdout + proc.stderr)[-2000:].decode(errors="replace"))
            s = json.loads(lines[-1])
            verify_teacher(s, a, count, swap)
            with out.open(encoding="utf-8-sig") as stream:
                data = live.compact(stream, first, count, False, s["errors"], swapped=swap, key_swap=True)
            rows = list(data.values())
            stop = time.time()
            live.save(file, dict(identity, start=start, end=stop, rows=rows, sha256=digest(rows), rollout_summary=s,
                                 swap_decks=swap, record=False))
            return data, s["errors"], (start, stop)

    if jobs:
        with ExitStack() as stack:
            ports = [stack.enter_context(server(a, i)) for i in range(min(a.local_servers, len(jobs)))]
            with ThreadPoolExecutor(a.local_slots) as pool:
                for data, n, interval in pool.map(run, enumerate(jobs.items())):
                    intervals.append(interval)
                    games.update(data)
                    errors += n
    wall = last = 0
    for start, stop in sorted(intervals):
        wall += max(0, stop - max(last, start))
        last = max(last, stop)
    if len(intervals) != shard_count:  # Older shards lack timestamps.
        wall = None
    stats = dict(live.stats(games, errors), wall_s=wall, games_per_hr=len(games) * 3600 / wall if wall else None)
    result = dict(identity, first=a.first, seeds=a.seeds, stats=stats, slice_stats=slice_stats(games))
    if a.cross_decks:
        result["cross_stats"] = live.cross_pair_stats(games)
    if a.ref_summary:
        result["paired_vs_ref"] = paired_vs_ref(games, a.ref_summary)
        print("Paired vs reference (pp, seed-clustered 95% CI):", result["paired_vs_ref"])
    live.save(a.out_dir / "summary.json", result)
    live.save(a.out_dir / "REPORT.md", "# Teacher evaluation\n\n~~~json\n" + json.dumps(result, indent=2) + "\n~~~\n")
    print("stats:", stats)
    print("slice_stats:", result["slice_stats"])


if __name__ == "__main__":
    evaluate(parse_args())
