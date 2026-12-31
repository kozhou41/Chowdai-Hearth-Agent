"""Parallel driver and paired benchmarks for MetaSearchNet self-play and duels.

Usage:
  python meta_driver.py play --dll bin/snap-meta-v1/Experiment.dll --first 4100000 --seeds 1000 --eps 0.2 --log 1 --procs 24 --out runs/meta-g0-data
  python meta_driver.py bench5 --dll bin/snap-meta-v1/Experiment.dll --first 4500000 --seeds 100 --procs 24 --out runs/meta-bench5-base
  python meta_driver.py duel --dll bin/snap-meta-v10/Experiment.dll --first 7600000 --seeds 100 --search ismcts --opp_search beam --out runs/v6-duel
  python meta_driver.py compare runs/meta-bench5-base runs/meta-bench5-g0-sym
"""
import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH5_INDICES = [0, 33, 1, 3, 5]  # 防战, 蛋战, 艾雅贼, 法术萨（Mug）, 快攻德


OPPONENT_OPTION_TYPES = {
    "opp_meta_spec": str,
    "opp_unistone": str,
    "opp_tf": str,
    "opp_tf_blend": float,
    "opp_hmix": float,
    "opp_nscale": float,
    "opp_sreply": str,
    "opp_mull": int,
    "opp_budget": str,
    "opp_search": str,
    "opp_mcts_sims": int,
    "opp_mcts_cpuct": float,
    "opp_mcts_ms": int,
    "opp_mcts_fast": int,
    "opp_mcts_ev": str,
    "opp_mcts_prior": str,
    "opp_llm_plan": str,
}


def resolve_dotnet(cli_arg=""):
    if cli_arg:
        return Path(cli_arg)
    if os.environ.get("DOTNET_EXE"):
        return Path(os.environ["DOTNET_EXE"])

    if os.name != "nt":
        candidates = (
            Path.home() / ".dotnet" / "dotnet",
            Path("data"),
            Path("/usr/local/share/dotnet/dotnet"),
        )
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate

    executable = shutil.which("dotnet")
    if executable:
        return Path(executable)
    raise FileNotFoundError("Could not locate dotnet executable; pass --dotnet or set DOTNET_EXE")


def read_valid(path):
    rows = []
    if path.exists():
        for line in path.open(encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def run_shard(dll, first, count, args, extra_opts, shard_id, out, results, keep_partial=False):
    dotnet_exe = resolve_dotnet(getattr(args, "dotnet", ""))
    games, crashes, part, start = [], [], 0, first
    end = first + count
    while start < end:
        path = out / f"shard-{shard_id:02d}.part{part}.jsonl"
        path.unlink(missing_ok=True)
        cmd = [
            str(dotnet_exe), str(Path(dll).resolve()), "meta-play",
            str(start), str(end - start), str(args.eps), str(path.resolve()),
            f"decks={args.decks}", f"floor={args.floor}", f"log={args.log}",
        ] + extra_opts
        with open(out / f"shard-{shard_id:02d}.part{part}.log", "w", encoding="utf-8") as log:
            code = subprocess.call(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        rows = read_valid(path)
        if code == 0:
            games += rows
            break
        by_seed = {}
        for g in rows:
            by_seed.setdefault(g["Seed"], []).append(g)
        complete = [s for s in sorted(by_seed) if len(by_seed[s]) == 2]
        games += rows if keep_partial else [g for s in complete for g in by_seed[s]]
        crashed = (complete[-1] + 1) if complete else start
        if crashed >= end:
            break
        crashes.append(crashed)
        start, part = crashed + 1, part + 1
    results[shard_id] = (games, crashes)


def build_extra_opts(args, primary_idx=-1):
    opts = [f"primary={primary_idx}"]
    if getattr(args, "mull_eps", 0.0) > 0:
        opts.append(f"mull_eps={args.mull_eps}")
    unistone = getattr(args, "unistone", "")
    if unistone:
        opts.append(f"unistone={unistone}")
    if getattr(args, "tf", ""):
        opts.append(f"tf={args.tf}")
    if getattr(args, "tf", "") or unistone:
        opts.append(f"tf_blend={args.tf_blend}")
    if getattr(args, "budget", "") and args.budget != "golden":
        opts.append(f"budget={args.budget}")
    if getattr(args, "llm_plan", ""):
        opts.append(f"llm_plan={args.llm_plan}")
    search = getattr(args, "search", "")
    if search:
        opts.append(f"search={search}")
    for name in ("mcts_sims", "mcts_cpuct", "mcts_ms"):
        value = getattr(args, name, 0)
        if value > 0:
            opts.append(f"{name}={value}")
    if getattr(args, "mcts_fast", -1) >= 0:
        opts.append(f"mcts_fast={args.mcts_fast}")
    if getattr(args, "mcts_log", 0) > 0:
        opts.append(f"mcts_log={args.mcts_log}")
    for name in ("mcts_ev", "mcts_prior"):
        value = getattr(args, name, "")
        if value:
            opts.append(f"{name}={value}")
    for name in OPPONENT_OPTION_TYPES:
        value = getattr(args, name, None)
        if value is not None and value != "":
            opts.append(f"{name}={value}")
    if args.meta:
        opts.append(f"meta={args.meta}")
    if args.meta or unistone:
        opts.extend([
            f"hmix={args.hmix}",
            f"nscale={args.nscale}",
            f"sreply={args.sreply}",
            f"opp_meta={args.opp_meta}",
            f"mull={args.mull}",
        ])
    elif search.lower() == "ismcts" and getattr(args, "opp_meta", 0):
        opts.append(f"opp_meta={args.opp_meta}")
    return opts


def win_bilateral(g, seat):
    if g["Winner"] == seat:
        return 1.0
    return 0.5 if g["Winner"] == 0 else 0.0


def win_primary(g):
    if g["Winner"] == g["Seat"]:
        return 1.0
    return 0.5 if g["Winner"] == 0 else 0.0


def run_parallel_tasks(dll, work_items, args, out, keep_partial=False):
    # work_items: list of (shard_id, first, count, extra_opts)
    if work_items:
        resolve_dotnet(getattr(args, "dotnet", ""))
    t0 = time.time()
    results = {}
    queue = list(work_items)
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                sid, first, count, extra_opts = queue.pop(0)
            run_shard(dll, first, count, args, extra_opts, sid, out, results, keep_partial)

    threads = [threading.Thread(target=worker) for _ in range(min(args.procs, len(work_items)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    games = [g for rows, _ in results.values() for g in rows]
    crashes = sorted(s for _, cs in results.values() for s in cs)
    return games, crashes, round(time.time() - t0, 2)


def build_play_shards(args, extra):
    shards = min(args.procs, args.seeds)
    per = -(-args.seeds // shards)
    items = []
    for i in range(shards):
        first = args.first + i * per
        count = min(per, args.first + args.seeds - first)
        if count > 0:
            items.append((i, first, count, extra))
    return items


def play(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = build_play_shards(args, build_extra_opts(args, primary_idx=args.primary))
    games, crashes, secs = run_parallel_tasks(args.dll, items, args, out)
    games.sort(key=lambda g: (g["Seed"], g.get("Seat", 1), g.get("Deck1", "")))
    with (out / "games.jsonl").open("w", encoding="utf-8") as merged:
        for g in games:
            merged.write(json.dumps(g, ensure_ascii=False) + "\n")

    valid = [g for g in games if g["Winner"] >= 0]
    total_samples = sum(len(g.get("Samples", [])) for g in valid)
    meta_info = {
        "first": args.first, "seeds": args.seeds, "meta": args.meta,
        "hmix": args.hmix, "nscale": args.nscale, "sreply": args.sreply, "mull": args.mull,
        "opp_meta": args.opp_meta, "eps": args.eps, "floor": args.floor,
        "games": len(games), "valid": len(valid),
        "errors": sum(g["Winner"] < 0 for g in games),
        "crashed_seeds": crashes, "samples": total_samples, "seconds": secs,
    }
    (out / "meta.json").write_text(json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta_info, ensure_ascii=False))


def bench1(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.eps = 0.0
    args.opp_meta = 0

    items = build_play_shards(args, build_extra_opts(args, primary_idx=args.primary_idx))

    games, crashes, secs = run_parallel_tasks(args.dll, items, args, out)
    games.sort(key=lambda g: (g["Seed"], g["Seat"]))
    with (out / "games.jsonl").open("w", encoding="utf-8") as merged:
        for g in games:
            merged.write(json.dumps(g, ensure_ascii=False) + "\n")

    valid = [g for g in games if g["Winner"] >= 0]
    wr = sum(win_primary(g) for g in valid) / max(1, len(valid))
    deck_name = games[0]["Primary"] if games else ""
    meta_info = {
        "primary_idx": args.primary_idx, "deck": deck_name,
        "first": args.first, "seeds": args.seeds, "meta": args.meta,
        "llm_plan": getattr(args, "llm_plan", ""),
        "hmix": args.hmix, "nscale": args.nscale, "sreply": args.sreply, "mull": args.mull,
        "budget": args.budget, "floor": args.floor,
        "games": len(games), "valid": len(valid),
        "errors": sum(g["Winner"] < 0 for g in games),
        "winrate": round(wr, 5), "crashed_seeds": crashes, "seconds": secs,
    }
    (out / "meta.json").write_text(json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta_info, ensure_ascii=False))


def bench5(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.eps = 0.0
    args.opp_meta = 0

    items = []
    sid = 0
    per_deck_shards = max(1, args.procs // len(BENCH5_INDICES))
    per = -(-args.seeds // per_deck_shards)
    for pidx in BENCH5_INDICES:
        extra = build_extra_opts(args, primary_idx=pidx)
        for i in range(per_deck_shards):
            first = args.first + i * per
            count = min(per, args.first + args.seeds - first)
            if count > 0:
                items.append((sid, first, count, extra))
                sid += 1

    games, crashes, secs = run_parallel_tasks(args.dll, items, args, out)
    games.sort(key=lambda g: (g["Primary"], g["Seed"], g["Seat"]))
    with (out / "games.jsonl").open("w", encoding="utf-8") as merged:
        for g in games:
            merged.write(json.dumps(g, ensure_ascii=False) + "\n")

    valid = [g for g in games if g["Winner"] >= 0]
    by_deck = {}
    for g in valid:
        by_deck.setdefault(g["Primary"], []).append(win_primary(g))
    deck_wr = {k: round(sum(v) / len(v), 5) for k, v in sorted(by_deck.items())}
    overall = sum(win_primary(g) for g in valid) / max(1, len(valid))
    meta_info = {
        "first": args.first, "seeds": args.seeds, "meta": args.meta,
        "hmix": args.hmix, "nscale": args.nscale, "sreply": args.sreply, "mull": args.mull,
        "floor": args.floor, "games": len(games), "valid": len(valid),
        "errors": sum(g["Winner"] < 0 for g in games),
        "overall_winrate": round(overall, 5), "by_deck": deck_wr,
        "crashed_seeds": crashes, "seconds": secs,
    }
    (out / "meta.json").write_text(json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta_info, ensure_ascii=False))


def paired_bootstrap_ci(seed_diffs):
    if not seed_diffs:
        return None
    try:
        import numpy as np
    except ImportError:
        return None

    values, frequencies = np.unique(seed_diffs, return_counts=True)
    n = len(seed_diffs)
    rng = np.random.default_rng(383)
    # Sampling the frequencies is equivalent to resampling entire seed pairs.
    boot = rng.multinomial(n, frequencies / n, size=10_000) @ values / n
    return np.percentile(boot, [2.5, 97.5]).tolist()


def duel(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = build_extra_opts(args, primary_idx=-1) + ["arena=1"]
    items = build_play_shards(args, extra)
    games, crashes, secs = run_parallel_tasks(args.dll, items, args, out, keep_partial=True)
    if any(g.get("Seat") not in (1, 2) for g in games):
        raise RuntimeError("Duel requires an Experiment.dll that reports the candidate's arena seat")
    games.sort(key=lambda g: (g["Seed"], g["Seat"]))
    with (out / "games.jsonl").open("w", encoding="utf-8") as merged:
        for g in games:
            merged.write(json.dumps(g, ensure_ascii=False) + "\n")

    rows_by_seed = {}
    for g in games:
        rows_by_seed.setdefault(g["Seed"], {})[g["Seat"]] = g
    crashes = set(crashes)
    seed_diffs = []
    for seed in range(args.first, args.first + args.seeds):
        pair = rows_by_seed.get(seed, {})
        if len(pair) != 2:
            crashes.add(seed)
        elif all(g["Winner"] >= 0 for g in pair.values()):
            # Across the paired seats, opponent points equal two minus candidate points.
            seed_diffs.append(sum(win_primary(g) for g in pair.values()) - 1.0)

    valid = [g for g in games if g["Winner"] >= 0]
    meta_info = {
        "first": args.first, "seeds": args.seeds, "decks": args.decks,
        "eps": args.eps, "floor": args.floor, "log": args.log,
        "options": dict(opt.split("=", 1) for opt in extra),
        "games": len(games), "valid": len(valid), "errors": len(games) - len(valid),
        "crashed_seeds": sorted(crashes), "seconds": secs,
        "winrate": sum(win_primary(g) for g in valid) / len(valid) if valid else None,
        "paired_seeds": len(seed_diffs),
        "seed_diff": sum(seed_diffs) / len(seed_diffs) if seed_diffs else None,
        "seed_diff_ci95": paired_bootstrap_ci(seed_diffs),
    }
    (out / "meta.json").write_text(json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta_info, ensure_ascii=False))


def load_valid(path):
    return [g for g in (json.loads(l) for l in (Path(path) / "games.jsonl").open(encoding="utf-8")) if g["Winner"] >= 0]


def compare(args):
    import numpy as np
    base_rows = load_valid(args.base)
    cand_rows = load_valid(args.cand)
    base = {(g["Primary"], g["Seed"], g["Seat"]): win_primary(g) for g in base_rows}
    cand = {(g["Primary"], g["Seed"], g["Seat"]): win_primary(g) for g in cand_rows}
    keys = sorted(set(base) & set(cand))
    seed_keys = sorted({(k[0], k[1]) for k in keys})

    by_seed_diff = {}
    for k in keys:
        by_seed_diff.setdefault((k[0], k[1]), []).append(cand[k] - base[k])
    diff = np.array([np.mean(by_seed_diff[sk]) for sk in seed_keys])
    rng = np.random.default_rng(383)
    boot = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    b = np.mean([base[k] for k in keys])
    c = np.mean([cand[k] for k in keys])
    print(f"paired games={len(keys)} unit_seeds={len(seed_keys)} base={b:.4f} cand={c:.4f} "
          f"diff={diff.mean():+.4f} 95%CI=[{lo:+.4f}, {hi:+.4f}] changed={sum(base[k] != cand[k] for k in keys)}")

    decks = sorted({k[0] for k in keys})
    for d in decks:
        ks = [k for k in keys if k[0] == d]
        b_d = np.mean([base[k] for k in ks])
        c_d = np.mean([cand[k] for k in ks])
        d_seeds = sorted({k[1] for k in ks})
        d_diff = np.array([np.mean(by_seed_diff[(d, s)]) for s in d_seeds])
        d_boot = rng.choice(d_diff, size=(5000, len(d_diff))).mean(axis=1)
        d_lo, d_hi = np.percentile(d_boot, [2.5, 97.5])
        print(f"  {d:10s}: base={b_d:.4f} cand={c_d:.4f} ({c_d - b_d:+.4f}) 95%CI=[{d_lo:+.4f}, {d_hi:+.4f}] n={len(ks)}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("play", "bench5", "bench1", "duel"):
        sp = sub.add_parser(name)
        sp.add_argument("--dotnet", default="")
        sp.add_argument("--dll", required=True)
        sp.add_argument("--first", type=int, required=True)
        sp.add_argument("--seeds", type=int, required=True)
        sp.add_argument("--decks", default="standard-decks-top50.json")
        sp.add_argument("--floor", type=float, default=0.15)
        sp.add_argument("--eps", type=float, default=0.2)
        sp.add_argument("--log", type=int, help="Override sample logging (enabled by --mcts_log 1)")
        sp.add_argument("--primary", type=int, default=-1)
        sp.add_argument("--primary_idx", type=int, default=1)
        sp.add_argument("--meta", default="")
        sp.add_argument("--unistone", default="")
        sp.add_argument("--hmix", type=float, default=0.5)
        sp.add_argument("--nscale", type=float, default=45.0)
        sp.add_argument("--sreply", default="sym")
        sp.add_argument("--opp_meta", type=int, default=0)
        sp.add_argument("--mull", type=int, default=0)
        sp.add_argument("--mull_eps", type=float, default=0.0)
        sp.add_argument("--tf", default="")
        sp.add_argument("--tf_blend", type=float, default=0.6)
        sp.add_argument("--budget", default="golden")
        sp.add_argument("--llm_plan", default="")
        sp.add_argument("--search", default="")
        sp.add_argument("--mcts_sims", type=int, default=0)
        sp.add_argument("--mcts_cpuct", type=float, default=0.0)
        sp.add_argument("--mcts_ms", type=int, default=0)
        sp.add_argument("--mcts_fast", type=int, default=-1)
        sp.add_argument("--mcts_log", type=int, default=0)
        sp.add_argument("--mcts_ev", default="")
        sp.add_argument("--mcts_prior", default="")
        for option, value_type in OPPONENT_OPTION_TYPES.items():
            sp.add_argument(f"--{option}", type=value_type)
        sp.add_argument("--procs", type=int, default=24)
        sp.add_argument("--out", required=True)
        if name == "duel":
            sp.set_defaults(eps=0.0)

    sc = sub.add_parser("compare")
    sc.add_argument("base")
    sc.add_argument("cand")
    args = p.parse_args()
    if args.cmd != "compare" and args.log is None:
        args.log = int(args.mcts_log > 0 or args.cmd in ("play", "bench1"))
    if args.cmd == "duel" and (args.seeds < 1 or args.procs < 1):
        p.error("duel requires positive --seeds and --procs")
    {"play": play, "bench5": bench5, "bench1": bench1, "duel": duel, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
