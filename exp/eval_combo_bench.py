"""Collect, verify, or evaluate AutoStone combo cases."""

import argparse
import json
from pathlib import Path

from eval_autostone import EXP, add_runtime_options, add_search_options, check_seed_args, default_worker, search_options

DEFAULT_WORKER = default_worker("snap-v8-4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--eval", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--eval-v63", action="store_true")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument("--in", dest="corpus", type=Path, default=EXP / "runs/combo-bench/combo-states.jsonl")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", action="store_true", help="Run legacy Best-of-8 and the configured Gumbel search.")
    parser.add_argument("--first", type=int, default=6950000)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--target-states", type=int, default=120)
    parser.add_argument("--probe-k", type=int, default=64)
    parser.add_argument("--max-per-game", type=int, default=3)
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--min-diff", type=float, default=0.10)
    parser.add_argument("--min-worlds", type=int)
    parser.add_argument("--max-p", type=float, default=1.0)
    parser.add_argument("--keep-lethal", type=int, choices=(0, 1), default=1)
    parser.add_argument("--verify-lethal", type=int, choices=(0, 1), default=0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--unistone", type=Path, help="Model path, or none for heuristic probe/verify beams.")
    parser.add_argument("--mcts-sims", type=int, help="Override the v63 ISMCTS simulation budget.")
    add_runtime_options(parser)
    parser.set_defaults(worker=None)
    add_search_options(parser)
    args = parser.parse_args()
    if (args.probe or args.eval) and args.ckpt is None:
        parser.error("--ckpt is required for --probe and --eval")
    if args.compare and not args.eval:
        parser.error("--compare requires --eval")
    if args.mcts_sims is not None and (not args.eval_v63 or args.mcts_sims < 1):
        parser.error("--mcts-sims requires --eval-v63 and a positive simulation budget")
    if args.worker is None:
        args.worker = default_worker("snap-v8-7") if args.eval_v63 else DEFAULT_WORKER
    if args.probe:
        check_seed_args(parser, args, (args.first, args.seeds))
    from train_autostone import run_worker, worker_command

    if args.eval_v63:
        options = {"in": args.corpus.resolve(),
                   "out": (args.out or EXP / "runs/combo-bench/summary-v63.json").resolve()}
        if args.workers is not None:
            options["workers"] = args.workers
        if args.mcts_sims is not None:
            options["mcts_sims"] = args.mcts_sims
        if args.unistone is not None:
            options["unistone"] = args.unistone.resolve()
        summary = run_worker(worker_command(args, "autostone-combo-eval-v63", **options), timeout=args.timeout)
        print(json.dumps(summary, allow_nan=False))
        return

    beam = {}
    if args.probe or args.verify:
        if args.unistone is not None:
            beam["unistone"] = "none" if str(args.unistone).lower() == "none" else args.unistone.resolve()
        elif not (EXP / "runs/v63-unistone-g4/unistone-s0.json").is_file():
            beam["unistone"] = "none"

    if args.verify:
        options = dict(worlds=args.worlds, min_diff=args.min_diff, max_p=args.max_p,
                       keep_lethal=args.keep_lethal, verify_lethal=args.verify_lethal,
                       workers=args.workers if args.workers is not None else 16,
                       out=(args.out or EXP / "runs/combo-bench/combo-states-verified.jsonl").resolve())
        options["in"] = args.corpus.resolve()
        if args.min_worlds is not None:
            options["min_worlds"] = args.min_worlds
        if args.report is not None:
            options["report"] = args.report.resolve()
        summary = run_worker(worker_command(args, "autostone-combo-verify", **options, **beam), timeout=args.timeout)
        print(json.dumps(summary, allow_nan=False))
        return

    from train_autostone import gpu_server

    with gpu_server(args, args.ckpt) as port:
        model = f"gpu:127.0.0.1:{port}/0"
        if args.probe:
            options = dict(first=args.first, seeds=args.seeds, workers=args.workers or 12, target_states=args.target_states,
                           probe_k=args.probe_k, out=(args.out or args.corpus).resolve(), model=model)
            if args.max_per_game != 3:
                options["max_per_game"] = args.max_per_game
            summary = run_worker(worker_command(args, "autostone-combo-probe", **options, **beam), timeout=args.timeout)
        else:
            options = dict(search_options(args), workers=args.workers or 16, model=model)
            options["in"] = args.corpus.resolve()
            out = (args.out or EXP / "runs/combo-bench/summary.json").resolve()
            if args.compare:
                summary = {}
                for mode, k in (("legacy", 8), ("gumbel", args.rollout_k)):
                    output = out.with_name(f"{out.stem}-{mode}{out.suffix}")
                    config = dict(options, search_mode=mode, rollout_k=k, out=output)
                    summary[mode] = run_worker(worker_command(args, "autostone-combo-eval", **config), timeout=args.timeout)
                out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            else:
                summary = run_worker(worker_command(args, "autostone-combo-eval", out=out, **options), timeout=args.timeout)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
