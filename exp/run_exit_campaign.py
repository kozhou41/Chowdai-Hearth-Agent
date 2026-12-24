"""Train and evaluate a multi-round AutoStone M2 ExIt campaign."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys

from eval_autostone import (EXP, OPTIONAL_SEARCH_DEFAULTS, add_reply_search_options, add_runtime_options,
                            check_seed_args, nondefault_search_options, read_results)


DEFAULT_CORPUS = EXP / "runs/combo-bench/combo-states.jsonl"
DEFAULT_V6FAST_UNISTONE = "runs/v63-unistone-g4/unistone-s0.json"
RESERVED_SEED_BLOCKS = (6800000, 6950000)
COMBO_METRICS = ("prior_recall_at_1", "prior_recall_at_4", "search_hit_rate", "beam_hit_rate")


def round_list(value):
    try:
        rounds = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated round numbers") from error
    if rounds and rounds[0] < 1:
        raise argparse.ArgumentTypeError("Round numbers must be positive")
    return rounds


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_write(path, text):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(text, encoding="utf-8")
    pending.replace(path)


@contextmanager
def campaign_lock(directory):
    with (directory / ".campaign.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Could not acquire campaign lock in {directory}") from error
        yield


def run_stage(script, log, *options):
    print(f"Running {script} (log: {log})", flush=True)
    command = [sys.executable, "-u", str(EXP / script), *map(str, options)]
    with log.open("a", encoding="utf-8") as stream:
        stream.write(subprocess.list2cmdline(command) + "\n")
        stream.flush()
        result = subprocess.run(command, cwd=EXP, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{script} exited with {result.returncode}. See {log}")


def reply_search_args(args):
    options = dict(reply_w=args.reply_w, reply_top=args.reply_top, **nondefault_search_options(args))
    return [part for key, value in options.items() for part in ("--" + key.replace("_", "-"), value)]


def train_round(args, iteration, checkpoints, directories, runtime):
    directory = directories[-1]
    checkpoint = directory / f"iter-{iteration:04d}.pt"
    log = directory / "exit-log.jsonl"
    if not checkpoint.is_file():
        options = [
            "exit", "--init", checkpoints[-1], "--anchor", args.init, "--anchor-mode", "decay",
            "--out", directory, "--iterations", 1, "--start-iter", iteration, "--total-iters", args.rounds,
            "--seed", 16 + iteration, "--first", args.first_rollout_seed, "--rollout-seeds", args.rollout_seeds,
            "--rollout-k", args.rollout_k, "--gumbel-m", args.gumbel_m, "--lethal-k", args.lethal_k,
            "--search-mode", "gumbel", "--plan-reuse", 0, "--workers", args.workers,
            "--rollout-procs", args.procs,
            *reply_search_args(args), "--batch-games", args.batch_games, "--lr", args.lr,
            "--lr-min-frac", args.lr_min_frac, "--update-epochs", args.update_epochs,
            "--self-weight", args.self_weight, "--pool-weight", args.pool_weight, "--v6fast-weight", args.v6fast_weight,
            "--kl-bc-start", args.kl_bc_start, "--kl-bc-zero-iter", args.kl_bc_zero_iter,
            "--kl-self-weight", args.kl_self_weight, "--eot-vf-weight", args.eot_vf_weight,
            "--pool-ckpts", *checkpoints, "--worker-timeout", args.timeout, *runtime,
        ]
        if args.v6fast_weight > 0:
            options.extend(("--v6fast-unistone", args.v6fast_unistone))
        if iteration > 1:
            options.extend(("--replay-from", directories[-2]))
        run_stage("train_autostone.py", directory / "train.stdout.log", *options)
    metrics = json.loads(log.read_text(encoding="utf-8"))
    if not checkpoint.is_file() or metrics["iteration"] != iteration:
        raise RuntimeError(f"Incomplete training artifacts for round {iteration} in {directory}")
    return checkpoint, metrics


def combo_eval(directory, checkpoint, corpus, options):
    summary = directory / "combo.json"
    if summary.is_file():
        return read_json(summary)
    pending = directory / "combo.pending.json"
    run_stage("eval_combo_bench.py", directory / "combo.stdout.log", "--eval", "--ckpt", checkpoint,
              "--in", corpus, "--out", pending, *options)
    metrics = read_json(pending)
    if any(key not in metrics for key in COMBO_METRICS) or metrics.get("errors", 0):
        raise RuntimeError(f"Incomplete combo benchmark in {pending}")
    pending.replace(summary)
    return metrics


def duel_eval(args, directory, checkpoint, mode, options):
    games = directory / f"duel-{mode}.jsonl"
    summary = Path(f"{games}.summary.json")
    if games.is_file() and summary.is_file():
        return read_json(summary)
    pending_games = directory / f"duel-{mode}.pending.jsonl"
    pending_summary = Path(f"{pending_games}.summary.json")
    if mode == "0search":
        options = [*options, "--rollout-k", 1, "--lethal-k", 0, "--plan-reuse", 0, "--reply-w", 0]
    expected_games = 2 * args.eval_seeds
    max_errors = max(2, int(0.02 * expected_games))
    baseline = ["--baseline", args.baseline_duel] if args.baseline_duel else []
    run_stage("eval_autostone.py", directory / f"duel-{mode}.stdout.log",
              "--ckpt", checkpoint, "--out", pending_games, "--first", args.first_eval_seed,
              "--seeds", args.eval_seeds, "--max-errors", max_errors, "--procs", args.procs, *options, *baseline)
    metrics = read_json(pending_summary)
    errors = metrics["errors"]
    if (metrics["valid"] <= 0 or errors > max_errors or metrics["valid"] + errors != expected_games
            or metrics["paired_seeds"] < args.eval_seeds - errors):
        raise RuntimeError(f"Incomplete paired duel in {pending_games}")
    pending_games.replace(games)
    pending_summary.replace(summary)
    return metrics


def percent(value):
    return "n/a" if value is None else f"{100 * value:.2f}%"


def number(value):
    return "n/a" if value is None else f"{value:.5g}"


def write_report(path, rounds):
    lines = ["# AutoStone M2 ExIt Campaign", ""]
    for entry in rounds:
        metrics = entry["train"]
        lines.extend([
            f"## Round {metrics['iteration']}", "",
            f"Checkpoint: [{entry['checkpoint']}]({entry['checkpoint']})", "",
            f"Rollouts: {metrics['games']} games, {metrics['val_games']} held out, "
            f"{metrics['replay_games']} replayed. BC KL weight: {metrics['kl_bc_weight']:.4f}.", "",
            "| Held-out metric | Before | After |", "| --- | ---: | ---: |",
        ])
        for key, label in (("eot_vf", "EOT value loss"), ("eot_auc", "EOT AUC"), ("policy_kl", "Completed-Q KL")):
            lines.append(f"| {label} | {number(metrics[f'pre_val_{key}'])} | {number(metrics[f'post_val_{key}'])} |")
        lines.append("")
        if entry.get("combo_skipped"):
            lines.extend(["Combo benchmark skipped because no corpus was available.", ""])
        if "combo" in entry:
            lines.extend(["| Combo metric | Rate |", "| --- | ---: |"])
            for key in COMBO_METRICS:
                lines.append(f"| `{key}` | {percent(entry['combo'][key])} |")
            lines.append("")
        for mode, duel in entry["duels"].items():
            lo, hi = map(percent, duel["wilson_ci95"])
            lines.extend([
                f"**v5 duel ({mode})**", "",
                f"{duel['wins']}/{duel['valid']} wins ({percent(duel['winrate'])}, Wilson 95% CI {lo} to {hi}). "
                f"S1 {percent(duel['S1']['winrate'])}, S2 {percent(duel['S2']['winrate'])}.",
                f"Valid games: {duel['valid']}. Errors: {duel['errors']}.",
            ])
            base = duel.get("baseline")
            if base:
                paired = base["common_games"]
                p = number(base["mcnemar_p"] if paired else None)
                lines.append(f"Paired McNemar p-value {p} across {paired} games.")
            lines.append("")
    atomic_write(path, "\n".join(lines))


def run_campaign(args):
    manifest = args.out / "campaign.json"
    previous = None
    if manifest.exists():
        if not args.resume:
            raise ValueError(f"Campaign already exists in {args.out}. Use --resume to continue.")
        # Include shared search defaults (such as q_norm) for older manifests.
        previous = dict(batch_games=2, lr=3e-5, update_epochs=2, self_weight=0.5, pool_weight=0.5,
                        v6fast_weight=0.0, v6fast_unistone=DEFAULT_V6FAST_UNISTONE, kl_bc_start=0.01,
                        kl_bc_zero_iter=3, kl_self_weight=0.02, eot_vf_weight=2.5,
                        reply_w=0, reply_top=4, lr_min_frac=0.1, procs=1, deck_schedule="legacy",
                        allow_locked_test_seeds=args.allow_locked_test_seeds, **OPTIONAL_SEARCH_DEFAULTS)
        previous.update(read_json(manifest))

    if args.procs is None:
        args.procs = previous["procs"] if previous is not None else 8
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key not in ("resume", "out", "port")}
    if previous is not None:
        if previous != settings:
            raise ValueError("Resume arguments differ from campaign.json")
    else:
        if any(args.out.glob("round-*")):
            raise ValueError(f"Existing round files have no campaign manifest in {args.out}")
        atomic_write(manifest, json.dumps(settings, indent=2, sort_keys=True) + "\n")

    runtime = ["--dotnet", args.dotnet, "--worker", args.worker, "--device", args.device, "--port", args.port,
               "--bf16" if args.bf16 else "--no-bf16"]
    if args.compile:
        runtime.append("--compile")
    if args.allow_locked_test_seeds:
        runtime.append("--allow-locked-test-seeds")
    if args.deck_schedule != "legacy":
        runtime.extend(("--deck-schedule", args.deck_schedule))
    eval_options = [*runtime, "--timeout", args.timeout, "--workers", args.workers, "--search-mode", "gumbel",
                    "--rollout-k", args.rollout_k, "--gumbel-m", args.gumbel_m,
                    "--lethal-k", args.lethal_k, "--plan-reuse", 1, *reply_search_args(args)]
    checkpoints, directories, entries = [args.init], [], []
    report_path = args.out / "CAMPAIGN-REPORT.md"
    for iteration in range(1, args.rounds + 1):
        directory = args.out / f"round-{iteration:04d}"
        directory.mkdir(exist_ok=True)
        directories.append(directory)
        checkpoint, metrics = train_round(args, iteration, checkpoints, directories, runtime)
        checkpoints.append(checkpoint)
        entry = dict(checkpoint=checkpoint.relative_to(args.out).as_posix(), train=metrics, duels={})
        entries.append(entry)
        write_report(report_path, entries)
        if args.combo_bench:
            entry["combo"] = combo_eval(directory, checkpoint, args.combo_bench, eval_options)
        else:
            entry["combo_skipped"] = True
        write_report(report_path, entries)
        for mode, selected in (("gumbel", args.eval_rounds), ("0search", args.eval_0search_rounds)):
            if iteration in selected:
                entry["duels"][mode] = duel_eval(args, directory, checkpoint, mode, eval_options)
                write_report(report_path, entries)
        print(f"Round {iteration}/{args.rounds} complete. Report: {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--rollout-seeds", type=int, default=1000)
    parser.add_argument("--rollout-k", type=int, default=16)
    parser.add_argument("--gumbel-m", type=int, default=8)
    parser.add_argument("--lethal-k", type=int, default=64)
    add_reply_search_options(parser)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--procs", type=int, help="Shard processes for rollouts and duels (8 for new campaigns).")
    parser.add_argument("--batch-games", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lr-min-frac", type=float, default=0.1)
    parser.add_argument("--update-epochs", type=int, default=2)
    parser.add_argument("--self-weight", type=float, default=0.5)
    parser.add_argument("--pool-weight", type=float, default=0.35)
    parser.add_argument("--v6fast-weight", type=float, default=0.15)
    parser.add_argument("--v6fast-unistone", default=DEFAULT_V6FAST_UNISTONE)
    parser.add_argument("--kl-bc-start", type=float, default=0.01)
    parser.add_argument("--kl-bc-zero-iter", type=int, default=3)
    parser.add_argument("--kl-self-weight", type=float, default=0.02)
    parser.add_argument("--eot-vf-weight", type=float, default=2.5)
    parser.add_argument("--combo-bench", type=Path, help=f"Defaults to {DEFAULT_CORPUS} if present.")
    parser.add_argument("--eval-seeds", type=int, default=200)
    parser.add_argument("--eval-rounds", type=round_list, default="2,4")
    parser.add_argument("--eval-0search-rounds", type=round_list, default="4")
    parser.add_argument("--baseline-duel", type=Path)
    parser.add_argument("--first-rollout-seed", type=int, default=6100000)
    parser.add_argument("--first-eval-seed", type=int, help="Defaults to the first baseline seed or 6800000.")
    parser.add_argument("--resume", action="store_true")
    add_runtime_options(parser)
    args = parser.parse_args()
    if args.procs is not None and args.procs < 1:
        parser.error("--procs must be positive")
    if min(args.rounds, args.rollout_seeds, args.eval_seeds, args.workers, args.gumbel_m, args.timeout) < 1:
        parser.error("Rounds, seed counts, workers, Gumbel roots and timeout must be positive")
    if not 1 <= args.rollout_k <= 65535 or not 0 <= args.lethal_k <= 65535 or min(args.reply_w, args.reply_top) < 0:
        parser.error("Invalid rollout, lethal, or reply search budget")
    if not 0 < args.lr_min_frac <= 1.0:
        parser.error("--lr-min-frac must be in (0, 1]")
    if args.combo_bench is None and DEFAULT_CORPUS.is_file():
        args.combo_bench = DEFAULT_CORPUS
    for key in ("init", "out", "dotnet", "worker", "combo_bench", "baseline_duel"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
            if key != "out" and not value.is_file():
                parser.error(f"File does not exist: {value}")
    baseline = (read_results(args.baseline_duel, allow_locked_test_seeds=args.allow_locked_test_seeds)
                if args.baseline_duel else {})
    if args.baseline_duel and not baseline:
        parser.error("--baseline-duel has no game records")
    if args.first_eval_seed is None:
        args.first_eval_seed = min(seed for seed, _ in baseline) if baseline else 6800000
    rollout_count = args.rounds * args.rollout_seeds
    check_seed_args(parser, args, (args.first_rollout_seed, rollout_count), (args.first_eval_seed, args.eval_seeds),
                    (17, args.rounds))
    rollout_end = args.first_rollout_seed + rollout_count
    rollout_seeds = range(args.first_rollout_seed, rollout_end)
    evaluation = (args.first_eval_seed, args.first_eval_seed + args.eval_seeds)
    reserved = [(seed, seed + 10000) for seed in RESERVED_SEED_BLOCKS]
    if any(rollout_seeds.start < end and start < rollout_end for start, end in [*reserved, evaluation]) or any(
            seed in rollout_seeds for seed, _ in baseline):
        parser.error("Requested rollout seeds overlap reserved evaluation seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    with campaign_lock(args.out):
        run_campaign(args)


if __name__ == "__main__":
    main()
