"""Run paired AutoStone milestone duels or analyze existing duel JSONL."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
import math
from pathlib import Path
from shutil import copyfileobj, which
from statistics import mean, stdev
import subprocess
import sys
from tempfile import TemporaryFile
import time

EXP = Path(__file__).resolve().parent
DEFAULT_DOTNET = Path.home() / (".dotnet/dotnet.exe" if sys.platform == "win32" else ".dotnet/dotnet")
if not DEFAULT_DOTNET.is_file():
    DEFAULT_DOTNET = Path(which("dotnet") or DEFAULT_DOTNET)


def default_worker(snapshot):
    worker = EXP / "bin" / snapshot / "Experiment.dll"
    return worker if worker.is_file() else EXP / "bin/Release/net10.0/Experiment.dll"


DEFAULT_WORKER = default_worker("snap-v8-3")
LOCKED_SEED_START = 7_000_000
Z95 = 1.959964
OPTIONAL_SEARCH_DEFAULTS = dict(q_agg="max", q_norm="none", q_norm_eps=0.01,
                                reply_mode="neural", reply_gate="always", reply_nodes=48,
                                reply_beta=0.25, reply_blend=1.0, reply_update_q=0,
                                eot_eval="neural", eot_h_lambda=0.0, v63_unistone=None, v63_hmix=None,
                                v63_nscale=None, v63_tf_blend=None, delta_v_beta=0.0,
                                sibling_log="off", sibling_teacher="none", end_turn_completion=0, nn_dedup=0,
                                slim_wire=0, async_batch=0, async_games=128, ipc="tcp", target_batch=256,
                                coalesce_us=1500, wire_layout="slim", shm_slots=2, fasterstone_fastpath=0, idle_batch=0)


def validate_dev_seed_range(first, count, *, allow_locked_test_seeds=False):
    if type(first) is not int or type(count) is not int:
        raise ValueError("Expected integer seeds and counts")
    end = first + count
    if count < 1 or first < -(2**31) or end > 2**31:
        raise ValueError("Expected a nonempty range of signed 32-bit seeds")
    if not allow_locked_test_seeds and (first < 0 or end > LOCKED_SEED_START):
        raise ValueError(f"Seed range [{first}, {end}) exceeds development range [0, {LOCKED_SEED_START}). "
                         "Use --allow-locked-test-seeds to override.")


def check_seed_args(parser, args, *ranges):
    for first, count in ranges:
        try:
            validate_dev_seed_range(first, count, allow_locked_test_seeds=args.allow_locked_test_seeds)
        except ValueError as error:
            parser.error(str(error))


def add_worker_options(parser):
    parser.add_argument("--dotnet", type=Path, default=DEFAULT_DOTNET)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--deck-schedule", choices=("legacy", "balanced"), default="legacy")


def add_runtime_options(parser):
    add_worker_options(parser)
    parser.add_argument("--allow-locked-test-seeds", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--timeout", type=int, default=14400)


def add_search_options(parser):
    parser.add_argument("--search-mode", choices=("gumbel", "legacy"), default="gumbel")
    parser.add_argument("--rollout-k", type=int, default=16)
    parser.add_argument("--gumbel-m", type=int, default=8)
    parser.add_argument("--rollout-temp", type=float, default=0.7)
    parser.add_argument("--plan-reuse", type=int, choices=(0, 1), default=1)
    parser.add_argument("--lethal-k", type=int, default=64)
    add_reply_search_options(parser)


def add_reply_search_options(parser):
    parser.add_argument("--async-batch", type=int, nargs="?", const=1, choices=(0, 1),
                        help="Batch requests across concurrent games in each worker process.")
    parser.add_argument("--async-games", type=int, help="Concurrent games per process (1..2048).")
    parser.add_argument("--fasterstone-fastpath", type=int, nargs="?", const=1, choices=(0, 1),
                        help="Enable FasterStone simulation optimizations for offline sampling.")
    parser.add_argument("--target-batch", type=int, help="Flush a queue at this many rows (1..1024).")
    parser.add_argument("--idle-batch", type=int, help="Flush earlier when IPC is idle (0 uses target-batch).")
    parser.add_argument("--wire-layout", choices=("slim", "tensor"))
    parser.add_argument("--shm-slots", type=int, choices=(2, 3, 4))
    parser.add_argument("--fast-batch", type=int, choices=(32, 64, 128, 256, 512, 1024))
    parser.add_argument("--fast-coalesce-us", type=int, default=0,
                        help="Maximum GPU server batching delay across clients in microseconds.")
    parser.add_argument("--padded-coarse", action="store_true")
    parser.add_argument("--fast-dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--coalesce-us", type=int, help="Maximum batching delay in microseconds.")
    parser.add_argument("--ipc", choices=("tcp", "shm"))
    parser.add_argument("--slim-wire", type=int, nargs="?", const=1, choices=(0, 1))
    parser.add_argument("--nn-dedup", type=int, nargs="?", const=1, choices=(0, 1),
                        help="Reuse exact neural evaluations within a turn (default 0).")
    parser.add_argument("--q-agg", choices=("max", "mean", "world2max", "world2max_lethal"))
    parser.add_argument("--q-norm", choices=("none", "minmax"))
    parser.add_argument("--q-norm-eps", type=positive_finite_float)
    parser.add_argument("--reply-w", type=int, default=0)
    parser.add_argument("--reply-top", type=int, default=4)
    parser.add_argument("--reply-mode", choices=("neural", "beam", "v63_minimax", "neural_delta"))
    parser.add_argument("--reply-gate", choices=("always", "threat"))
    parser.add_argument("--reply-nodes", type=int)
    parser.add_argument("--reply-beta", type=float)
    parser.add_argument("--reply-blend", type=float)
    parser.add_argument("--reply-update-q", type=int, choices=(0, 1))
    parser.add_argument("--eot-eval", choices=("neural", "neural_h", "v63_static", "v63_fast", "v63_deep", "delta"))
    parser.add_argument("--end-turn-completion", type=int, choices=(0, 1))
    parser.add_argument("--delta-v-beta", type=finite_float)
    parser.add_argument("--sibling-log", choices=("off", "first", "all"))
    parser.add_argument("--sibling-teacher", choices=("none", "h", "v63_static", "v63_deep", "all",
                                                       "v63_minimax", "all_minimax", "neural_reply", "all_neural_reply"))
    parser.add_argument("--eot-h-lambda", type=finite_float)
    parser.add_argument("--v63-unistone")
    parser.add_argument("--v63-hmix", type=float)
    parser.add_argument("--v63-nscale", type=float)
    parser.add_argument("--v63-tf-blend", type=float)
    parser.set_defaults(**(OPTIONAL_SEARCH_DEFAULTS | {"q_norm": None}))


def finite_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def positive_finite_float(value):
    value = finite_float(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return value


def nondefault_search_options(args):
    options = {key: value for key, default in OPTIONAL_SEARCH_DEFAULTS.items()
               if (value := getattr(args, key, None)) is not None and value != default}
    if options.get("eot_eval") == "delta":
        if getattr(args, "q_norm", None) == "none":
            raise ValueError("eot_eval=delta requires q_norm=minmax.")
        options["q_norm"] = "minmax"
    return options


def search_options(args):
    keys = ("search_mode", "rollout_k", "gumbel_m", "rollout_temp", "plan_reuse", "lethal_k", "reply_w", "reply_top")
    options = {key: getattr(args, key) for key in keys}
    options.update(nondefault_search_options(args))
    return options


def split_seed_ranges(first, seeds, procs):
    if min(seeds, procs) < 1:
        raise ValueError("Seed and process counts must be positive")
    procs = min(seeds, procs)
    base, extra = divmod(seeds, procs)
    ranges = []
    for index in range(procs):
        count = base + (index < extra)
        ranges.append((first, count))
        first += count
    return ranges


def run_sharded_workers(command, path, first, seeds, procs, workers, deadline, *,
                        allow_partial=False, required_stats=()):
    ranges = split_seed_ranges(first, seeds, min(procs, workers))
    base_workers, extra_workers = divmod(workers, len(ranges))
    shard_paths = [path.with_name(f"{path.name}.shard-{index:02d}") for index in range(len(ranges))]
    pending = path.with_suffix(path.suffix + ".tmp")
    children = []
    summaries = []
    try:
        with ExitStack() as stack:
            try:
                for index, ((start, count), shard) in enumerate(zip(ranges, shard_paths)):
                    shard.unlink(missing_ok=True)
                    cmd = command(start, count, base_workers + (index < extra_workers), shard)
                    # File-backed logs keep all workers draining while waits share one deadline.
                    stdout = stack.enter_context(TemporaryFile(mode="w+t", encoding="utf-8", errors="replace"))
                    stderr = stack.enter_context(TemporaryFile(mode="w+t", encoding="utf-8", errors="replace"))
                    child = subprocess.Popen(cmd, cwd=EXP, stdout=stdout, stderr=stderr)
                    children.append((child, stdout, stderr))
                for (child, stdout, _), shard in zip(children, shard_paths):
                    returncode = child.wait(timeout=max(0, deadline - time.perf_counter()))
                    stdout.seek(0)
                    output = stdout.read()
                    try:
                        summary = next((json.loads(line) for line in reversed(output.splitlines())
                                        if line.startswith("{")), None)
                    except json.JSONDecodeError as error:
                        raise RuntimeError(f"Invalid JSON metrics from {shard}\n{output}") from error
                    if ((returncode and not allow_partial) or not isinstance(summary, dict) or not shard.is_file()
                            or any(type(summary.get(key)) is not int for key in required_stats)):
                        raise RuntimeError(f"Shard {shard} failed checks (exit {returncode})\n{output}")
                    summaries.append(summary)
            finally:
                for child, _, _ in children:
                    if child.poll() is None:
                        child.kill()
                for child, _, stderr in children:
                    child.wait()
                    stderr.seek(0)
                    copyfileobj(stderr, sys.stderr)

        with pending.open("w", encoding="utf-8") as output:
            for shard in shard_paths:
                with shard.open(encoding="utf-8-sig") as stream:
                    copyfileobj(stream, output)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
        for shard in shard_paths:
            shard.unlink(missing_ok=True)
    return summaries


def wilson(wins, games):
    if not games:
        return [None, None]
    p = wins / games
    z2 = Z95 ** 2
    denominator = 1 + z2 / games
    midpoint = (p + z2 / (2 * games)) / denominator
    half_width = Z95 * math.sqrt((p * (1 - p) + z2 / (4 * games)) / games) / denominator
    return [max(0.0, midpoint - half_width), min(1.0, midpoint + half_width)]


def rate_success(wins, games):
    return wins / games if games else None


def has_deck_swaps(rows):
    return len(next(iter(rows), ())) == 3


def read_results(path, *, allow_locked_test_seeds=False):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            validate_dev_seed_range(row["Seed"], 1, allow_locked_test_seeds=allow_locked_test_seeds)
            key = row["Seed"], row["Seat"]
            deck_swap = row.get("DeckSwap")
            if rows and has_deck_swaps(rows) != (deck_swap is not None):
                raise ValueError(f"Mixed rows with and without DeckSwap in {path}")
            if deck_swap is not None:
                if type(deck_swap) is not int or deck_swap not in (0, 1):
                    raise ValueError(f"Invalid DeckSwap {deck_swap!r} in {path}")
                key += (deck_swap,)
            if key in rows:
                raise ValueError(f"Duplicate duel seed/seat {key} in {path}")
            rows[key] = row
    return rows


def complete_seed_games(rows):
    slots = ((1, 0), (2, 0), (1, 1), (2, 1)) if has_deck_swaps(rows) else ((1,), (2,))
    for seed in {key[0] for key in rows}:
        games = tuple(rows.get((seed, *slot)) for slot in slots)
        if all(row is not None and row["Winner"] >= 0 for row in games):
            yield games


def win(row):
    return row["Winner"] == row["Seat"]


def exact_binomial_p(wins, losses):
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 1 << n)))


def comparison(new, base):
    common = sorted(key for key in new.keys() & base.keys() if min(new[key]["Winner"], base[key]["Winner"]) >= 0)
    outcomes = [(win(new[key]), win(base[key])) for key in common]
    both_win = outcomes.count((True, True))
    gained = outcomes.count((True, False))
    lost = outcomes.count((False, True))
    return dict(common_games=len(common), new_wins=both_win + gained, base_wins=both_win + lost,
                diff_pp=rate_success(100 * (gained - lost), len(common)), both_win=both_win,
                flipped_L_to_W=gained, flipped_W_to_L=lost, both_lose=outcomes.count((False, False)),
                mcnemar_p=exact_binomial_p(gained, lost))


def mirror_stats(valid):
    # Each seat-1 game has the same deal as seat 2 with deck ownership reversed.
    pairs = sweeps0 = sweeps1 = 0
    for (seed, seat, swap), first in valid.items():
        if seat != 1:
            continue
        second = valid.get((seed, 2, 1 - swap))
        if second is None:
            continue
        pairs += 1
        sweeps0 += first["Winner"] == 1 and second["Winner"] == 2
        sweeps1 += first["Winner"] == 2 and second["Winner"] == 1
    return dict(mirror_pairs=pairs, sweeps0=sweeps0, sweeps1=sweeps1,
                mirror_mcnemar_p=exact_binomial_p(sweeps0, sweeps1))


def summarize(rows, baseline=None, seconds=None):
    valid = {key: row for key, row in rows.items() if row["Winner"] >= 0}

    def seat_stats(games):
        wins = sum(map(win, games))
        return dict(games=len(games), wins=wins, winrate=rate_success(wins, len(games)),
                    wilson_ci95=wilson(wins, len(games)))

    swap_decks = has_deck_swaps(rows)
    seed_wins = []
    seed_wins0 = seed_wins1 = 0
    for games in complete_seed_games(rows):
        w0 = sum(map(win, games))
        seed_wins.append(w0)
        if swap_decks:
            w1 = sum(r["Winner"] == 3 - r["Seat"] for r in games)
            seed_wins0 += w0 > w1
            seed_wins1 += w1 > w0
    seed_rates = [wins / (4 if swap_decks else 2) for wins in seed_wins]
    seed_mean = mean(seed_rates) if seed_rates else None
    seed_ci = [None, None]
    if len(seed_rates) > 1:
        # Each seed, including both seats, is one independent observation.
        half_width = Z95 * stdev(seed_rates) / math.sqrt(len(seed_rates))
        seed_ci = [max(0.0, seed_mean - half_width), min(1.0, seed_mean + half_width)]
    games = list(valid.values())
    measurements = [(r["AvgDecisionMs"], r["Steps"]) for r in games if r.get("AvgDecisionMs") is not None]
    turn_measurements = [(r["AvgTurnMs"], r.get("TimedTurns") or 1)
                         for r in games if r.get("AvgTurnMs") is not None]
    avg_decision_ms = rate_success(sum(ms * steps for ms, steps in measurements), sum(s for _, s in measurements))
    avg_turn_ms = rate_success(sum(ms * turns for ms, turns in turn_measurements),
                               sum(turns for _, turns in turn_measurements))
    hits = sum(r.get("PlanReuseHits", 0) for r in games)
    misses = sum(r.get("PlanReuseMisses", 0) for r in games)
    summary = seat_stats(games)
    summary.update(games=len(rows), valid=len(games), errors=len(rows) - len(games),
                   draws=sum(r["Winner"] == 0 for r in games),
                   S1=seat_stats([r for r in games if r["Seat"] == 1]),
                   S2=seat_stats([r for r in games if r["Seat"] == 2]),
                   paired_seeds=len(seed_wins))
    if swap_decks:
        summary.update(swap_decks=1, D0=seat_stats([r for (_, _, d), r in valid.items() if d == 0]),
                       D1=seat_stats([r for (_, _, d), r in valid.items() if d == 1]),
                       seed_wins0=seed_wins0, seed_wins1=seed_wins1, seed_ties=len(seed_wins) - seed_wins0 - seed_wins1,
                       seed_sign_p=exact_binomial_p(seed_wins0, seed_wins1), **mirror_stats(valid))
    else:
        summary.update(both_win=seed_wins.count(2), split=seed_wins.count(1), both_lose=seed_wins.count(0))
    summary.update(mean_seed_wr=seed_mean, seed_wr_ci95=seed_ci,
                   avgDecisionMs=avg_decision_ms,
                   avgTurnMs=avg_decision_ms if avg_turn_ms is None else avg_turn_ms,
                   maxDecisionMs=max((r["MaxDecisionMs"] for r in games if r.get("MaxDecisionMs") is not None), default=None),
                   maxTurnMs=max((r["MaxTurnMs"] for r in games if r.get("MaxTurnMs") is not None), default=None),
                   avgSteps=rate_success(sum(r.get("Steps", 0) for r in games), len(games)),
                   planReuseHits=hits, planReuseMisses=misses, planReuseRate=rate_success(hits, hits + misses),
                   lethalHits=sum(r.get("LethalHits", 0) for r in games),
                   lethalBoostHits=sum(r.get("LethalBoostHits", 0) for r in games), seconds=seconds)
    if baseline is not None:
        summary["baseline"] = comparison(rows, baseline)
    return summary


def print_summary(summary):
    def percent(value):
        return "n/a" if value is None else f"{100 * value:.2f}%"

    print(f"{'Scope':<9} {'Games':>6} {'Wins':>6} {'Win rate':>10} {'95% interval':>23}")
    scopes = [("All", summary), ("Seat 1", summary["S1"]), ("Seat 2", summary["S2"])]
    if summary.get("swap_decks"):
        scopes.extend([("Swap 0", summary["D0"]), ("Swap 1", summary["D1"])])
    for label, stats in scopes:
        lo, hi = map(percent, stats["wilson_ci95"])
        print(f"{label:<9} {stats.get('valid', stats['games']):>6} {stats['wins']:>6} "
              f"{percent(stats['winrate']):>10} {f'{lo} to {hi}':>23}")
    print(json.dumps(summary, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ckpt", type=Path)
    mode.add_argument("--analyze-only", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--first", type=int, default=6800000)
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--swap-decks", type=int, choices=(0, 1), default=0,
                        help="Play both deck assignments in both seats for four games per seed (default 0).")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--procs", type=int, default=8,
                        help="Number of parallel Experiment.dll shard processes (clamped to seeds and workers).")
    parser.add_argument("--max-errors", type=int, default=0, help="Maximum failed games allowed in a successful duel.")
    parser.add_argument("--lethal-ms", type=int, default=15,
                        help="Separate tactical solver time limit. Use 0 with --rollout-k 1 for policy-only duels.")
    add_search_options(parser)
    add_runtime_options(parser)
    args = parser.parse_args()
    if args.procs < 1:
        parser.error("--procs must be positive")
    baseline = (read_results(args.baseline, allow_locked_test_seeds=args.allow_locked_test_seeds)
                if args.baseline is not None else None)
    seconds = None
    if args.analyze_only is not None:
        path = args.analyze_only
    else:
        if args.out is None:
            parser.error("--ckpt requires --out")
        if min(args.seeds, args.workers) < 1:
            parser.error("--seeds and --workers must be positive")
        check_seed_args(parser, args, (args.first, args.seeds))
        from train_autostone import gpu_server, worker_command

        path = args.out.resolve()
        procs = min(args.procs, args.seeds, args.workers)
        options = search_options(args)
        if args.swap_decks:
            options["swap_decks"] = 1
        with gpu_server(args, args.ckpt) as port:
            def command(first, seeds, workers, out):
                return worker_command(args, "autostone-duel", first=first, seeds=seeds, workers=workers,
                                      model=f"gpu:127.0.0.1:{port}/0", out=out, lethal_ms=args.lethal_ms,
                                      **options)

            if procs == 1:
                run = subprocess.run(command(args.first, args.seeds, args.workers, path), cwd=EXP, text=True,
                                     encoding="utf-8", errors="replace", capture_output=True, timeout=args.timeout)
            else:
                started = time.perf_counter()
                run_sharded_workers(command, path, args.first, args.seeds, procs, args.workers,
                                    started + args.timeout, allow_partial=True)
                seconds = time.perf_counter() - started
        if procs == 1:
            if run.stderr:
                print(run.stderr, file=sys.stderr, end="")
            worker_summary = next((json.loads(line) for line in reversed(run.stdout.splitlines())
                                   if line.startswith("{")), None)
            if worker_summary is None or not path.is_file():
                raise RuntimeError(f"AutoStone duel exited with {run.returncode}\n{run.stdout}")
            seconds = worker_summary["seconds"]

    destination = Path(f"{args.out or path}.summary.json")
    if args.analyze_only is not None and destination.is_file():
        seconds = json.loads(destination.read_text(encoding="utf-8")).get("seconds")
    baseline = read_results(args.baseline, allow_locked_test_seeds=args.allow_locked_test_seeds) if args.baseline is not None else None
    summary = summarize(read_results(path, allow_locked_test_seeds=args.allow_locked_test_seeds), baseline, seconds)
    if args.analyze_only is None and args.swap_decks and not summary.get("swap_decks"):
        raise RuntimeError("Worker did not return DeckSwap records for --swap-decks 1")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(summary)
    return 0 if summary["errors"] <= args.max_errors and summary["valid"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
