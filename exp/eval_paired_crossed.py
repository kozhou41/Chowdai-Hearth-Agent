"""Compare two AutoStone checkpoints on balanced dev seeds, crossing seats and decks."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from eval_autostone import (DEFAULT_DOTNET, EXP, LOCKED_SEED_START, complete_seed_games, finite_float,
                            read_results, run_sharded_workers, summarize)


def exact_binomial_p(wins, losses):
    discordant = wins + losses
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
    return min(1.0, (2 * tail) / (1 << discordant))


def paired_metrics(rows, bootstrap=10_000):
    """Use the worker's win convention (wins / valid games, draws reported separately)."""
    stats = summarize(rows)
    n = stats["paired_seeds"]
    swap_decks = stats.get("swap_decks")
    if swap_decks:
        counts = np.zeros(5, dtype=int)
        seed_wins0 = seed_wins1 = 0
        for games in complete_seed_games(rows):
            w0 = sum(r["Winner"] == r["Seat"] for r in games)
            w1 = sum(r["Winner"] == 3 - r["Seat"] for r in games)
            counts[w0] += 1
            seed_wins0 += w0 > w1
            seed_wins1 += w1 > w0
    else:
        counts = np.array([stats["both_lose"], stats["split"], stats["both_win"]])

    interval = [None, None]
    if n:
        # Resample whole seeds by their number of wins, including draws in the denominator.
        games_per_seed = len(counts) - 1
        sample = np.random.default_rng(1703).multinomial(n, counts / n, size=bootstrap)
        rates = (sample @ np.arange(len(counts))) / (games_per_seed * n)
        interval = np.quantile(rates, [0.025, 0.975]).tolist()

    # Flipping both seat and deck assignment preserves the exact deal. Start
    # from seat 1 for both orientations so each mirror pair is counted once.
    mirror_pairs = wins = losses = 0
    for key, first in rows.items():
        seed, seat = key[:2]
        if seat != 1:
            continue
        second = rows.get((seed, 2, 1 - key[2]) if swap_decks else (seed, 2))
        if second is None or min(first["Winner"], second["Winner"]) < 0:
            continue
        mirror_pairs += 1
        wins += first["Winner"] == 1 and second["Winner"] == 2
        losses += first["Winner"] == 2 and second["Winner"] == 1
    result = {key: stats[key] for key in ("games", "valid", "errors", "draws", "winrate",
                                         "wilson_ci95", "S1", "S2", "paired_seeds")}
    result.update(wins0=stats["wins"], seed_cluster_bootstrap_ci95=interval,
                  sweeps0=wins, sweeps1=losses, mcnemar_p=exact_binomial_p(wins, losses))
    if swap_decks:
        result.update(swap_decks=1, mirror_pairs=mirror_pairs, D0=stats["D0"], D1=stats["D1"],
                      seed_wins0=seed_wins0, seed_wins1=seed_wins1, seed_ties=n - seed_wins0 - seed_wins1,
                      seed_sign_p=exact_binomial_p(seed_wins0, seed_wins1))
    return result


def run(args):
    from autostone_gpu_server import control_rpc
    from train_autostone import gpu_server, worker_command

    search = dict(eot_eval=args.eot_eval0, opp_eot_eval=args.eot_eval1,
                  delta_v_beta=args.delta_v_beta0, opp_delta_v_beta=args.delta_v_beta1)
    budget = dict(rollout_k=args.rollout_k, gumbel_m=args.gumbel_m, mull_draws=args.mull_draws,
                  lethal_ms=0, lethal_k=args.lethal_k, q_norm="minmax")
    with TemporaryDirectory() as directory, gpu_server(args, args.ckpt0, args.ckpt1) as port:
        games = Path(directory) / "games.jsonl"
        gpu = f"gpu:127.0.0.1:{port}"
        # The server can merge requests even across worker processes. Keep the
        # worker's deterministic self-comparison isolated on this server.
        procs = args.procs
        if (args.swap_decks and procs > 1 and args.eot_eval0 == args.eot_eval1
                and args.delta_v_beta0 == args.delta_v_beta1):
            hashes = [control_rpc(port, "vocab", slot=i).get("checkpoint_sha256") for i in (0, 1)]
            if hashes[0] and hashes[0] == hashes[1]:
                procs = 1

        def command(first, seeds, workers, path):
            return worker_command(
                args, "autostone-duel", model=f"{gpu}/0", opp_model=f"{gpu}/1", out=path,
                first=first, seeds=seeds, workers=workers, swap_decks=args.swap_decks, async_games=args.async_games,
                async_batch=1, ipc="shm", shm_slots=4, slim_wire=1, wire_layout="tensor",
                fasterstone_fastpath=1, nn_dedup=1, deterministic_search=1, search_mode="gumbel",
                **budget, **search)

        start = time.perf_counter()
        reports = run_sharded_workers(command, games, args.first, args.seeds, procs, args.workers,
                                      start + args.timeout, allow_partial=True,
                                      required_stats=("games", "valid", "errors", "v5_hits"))
        seconds = time.perf_counter() - start
        calls = control_rpc(port, "stats")
        rows = read_results(games)

    if not all(report.get("swap_decks") == args.swap_decks for report in reports):
        raise RuntimeError("Worker did not apply the requested swap_decks option")
    if len(rows) != (4 if args.swap_decks else 2) * args.seeds or any(
            len(key) != 2 + args.swap_decks or not args.first <= key[0] < args.first + args.seeds
            or key[1] not in (1, 2) or row["Winner"] not in (-1, 0, 1, 2) for key, row in rows.items()):
        raise RuntimeError("Worker returned incomplete or unexpected seed/seat/deck combinations")
    if any(report.get(key) != value for report in reports for key, value in search.items()):
        raise RuntimeError("Worker did not apply the requested per-side EOT options")
    result = paired_metrics(rows, args.bootstrap)
    if any(sum(r[key] for r in reports) != result[key] for key in ("games", "valid", "errors")):
        raise RuntimeError("Duel summaries disagree with game records")
    result.update(v5_hits=sum(r["v5_hits"] for r in reports), seconds=seconds,
                  games_per_sec=result["valid"] / seconds, delta_calls=calls.get("4", {}).get("calls", 0),
                  tensor_policy_calls=calls.get("23", {}).get("calls", 0),
                  tensor_value_calls=calls.get("22", {}).get("calls", 0),
                  first=args.first, seeds=args.seeds, deck_schedule=args.deck_schedule, bootstrap=args.bootstrap,
                  ckpt0=str(args.ckpt0), ckpt1=str(args.ckpt1), **budget, **search)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for i in (0, 1):
        parser.add_argument(f"--ckpt{i}", type=Path, required=True)
        parser.add_argument(f"--eot-eval{i}", choices=("neural", "delta"), default="neural")
        parser.add_argument(f"--delta-v-beta{i}", type=finite_float, default=1.0)
    parser.add_argument("--first", type=int, default=6_800_000)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--swap-decks", type=int, choices=(0, 1), default=1,
                        help="Play both deck assignments in both seats (default 1). Matching checkpoints and "
                             "search settings run one game at a time to keep GPU inference batches identical.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--procs", type=int, default=1)
    parser.add_argument("--async-games", type=int, default=128)
    parser.add_argument("--rollout-k", type=int, default=16)
    parser.add_argument("--gumbel-m", type=int, default=8)
    parser.add_argument("--lethal-k", type=int, default=64)
    parser.add_argument("--mull-draws", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--dotnet", type=Path, default=DEFAULT_DOTNET)
    parser.add_argument("--worker", type=Path, default=EXP / "bin/Release/net10.0/Experiment.dll")
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(deck_schedule="balanced", compile=False, bf16=False, async_batch=1,
                        padded_coarse=True, fast_dtype="fp16", fast_batch=1024, ipc="shm", shm_slots=4)
    args = parser.parse_args(argv)
    if args.first < 0 or args.seeds <= 0 or args.first + args.seeds > LOCKED_SEED_START:
        parser.error(f"Expected a nonempty dev seed range within [0, {LOCKED_SEED_START})")
    if min(args.workers, args.procs, args.gumbel_m, args.mull_draws, args.bootstrap, args.timeout) < 1:
        parser.error("Worker, search, bootstrap and timeout counts must be positive")
    if not (1 <= args.async_games <= 2048 and 2 <= args.rollout_k <= 65535 and 0 <= args.lethal_k <= 65535):
        parser.error("Expected --async-games 1..2048, --rollout-k 2..65535 and --lethal-k 0..65535")
    if args.out.resolve() in (args.ckpt0.resolve(), args.ckpt1.resolve()):
        parser.error("--out would overwrite a checkpoint")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(report + "\n", encoding="utf-8")
    print(report)
    return int(bool(result["errors"] or result["v5_hits"]))


if __name__ == "__main__":
    raise SystemExit(main())
