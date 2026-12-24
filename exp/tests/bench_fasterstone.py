"""Offline Leap 6 measurement with a warm GPU and a fresh worker per run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
from time import perf_counter

import torch

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from autostone_gpu_server import AutoServer, InferenceWorker
from autostone_shard_loader import Shard
from train_autostone import DEFAULT_DOTNET


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, choices=(32, 64, 128, 256), default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, default=EXP / "runs/leap6")
    parser.add_argument("--coalesce-us", type=int, default=12000)
    parser.add_argument("--idle-batch", type=int, default=128)
    parser.add_argument("--fast-coalesce-us", type=int, default=0)
    parser.add_argument("--reference", action="store_true", help="Use the default simulator with the same GPU pipeline.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = EXP.parent / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    worker = InferenceWorker("cuda", True, False, fast_sampling=True, fast_batch=1024,
                             async_batch=True, padded_coarse=True, fast_dtype="fp16", shm_slots=4,
                             fast_coalesce_us=args.fast_coalesce_us)
    worker.reload(0, checkpoint)

    def measure(name, seeds, fair=False):
        dst = args.out.resolve() / (("ref-" if args.reference else "") + name + ".bin")
        url = f"gpu:127.0.0.1:{server.server_address[1]}/0"
        task = (["autostone-fair-label", f"propose_model={url}", f"cont_model0={url}",
                 "cont_k=1", "n_worlds=2", "max_candidates=3"] if fair else
                ["autostone-rollout", f"model={url}", "opp_model=self", "sibling_log=off",
                 "group_k=1" if name == "warm" else "group_k=4"])
        command = [str(DEFAULT_DOTNET), str(EXP / "bin/Release/net10.0/Experiment.dll"), *task,
                   "decks=exp/standard-decks-v3722.json", "first=6899000" if name == "warm" else "first=6900000",
                   f"seeds={seeds}", f"workers={args.workers}", "rollout_k=16", "search_mode=gumbel", "deterministic_search=1",
                   "slim_wire=1", "nn_dedup=1", "profile_phases=1", "async_batch=1", "ipc=shm", "shm_slots=4",
                   "wire_layout=tensor", "async_games=512", "target_batch=512", f"idle_batch={args.idle_batch}",
                   f"coalesce_us={args.coalesce_us}",
                   "shard_format=bin", "track_missed_free_damage=0", "sample_turn=random",
                   f"fasterstone_fastpath={int(not args.reference)}", f"out={dst}"]
        worker.sampling_stats(reset=True)
        server.control(dict(op="stats", reset=True))
        start = perf_counter()
        result = subprocess.run(command, cwd=EXP.parent, capture_output=True, encoding="utf-8", errors="replace",
                                timeout=420, env=dict(os.environ, DOTNET_gcServer="1", DOTNET_TieredCompilation="0"))
        wall = perf_counter() - start
        print(name, wall, result.stdout, result.stderr, flush=True)
        result.check_returncode()
        summary = json.loads(result.stdout)
        if summary["errors"] or summary["v5_hits"]:
            raise RuntimeError(summary)
        phase = next(json.loads(line[13:]) for line in result.stderr.splitlines() if line.startswith("PHASE_TIMING "))
        stats = worker.sampling_stats(detailed=True)
        if any(row["errors"] for row in stats.values()):
            raise RuntimeError("GPU inference error")
        with Shard(dst, checkpoint_hash=digest) as shard:
            if shard.samples != summary["roots" if fair else "games"]:
                raise RuntimeError("Shard count mismatch")
        rates = {
            "mean_batch_rows": sum(row["rows"] for row in stats.values()) /
                               max(1, sum(row["batches"] for row in stats.values())),
            "syncs": sum(row["graph_syncs"] for row in stats.values()),
        }
        if not fair:
            games = summary["games"]
            if name != "warm" and games != args.games:
                raise RuntimeError(f"Expected {args.games} games, got {games}")
            rates.update(games_per_sec=games / wall, cpu_ms_per_game=phase["CpuMs"] / games,
                         allocated_bytes_per_game=phase["AllocatedBytes"] / games)
        record = dict(args=command, wall=wall, summary=summary, phase=phase, stats=stats,
                      rpc=server.control(dict(op="stats")), bytes=dst.stat().st_size, rates=rates)
        Path(str(dst) + ".json").write_text(json.dumps(record, indent=2))
        print(rates, flush=True)
        print({key: (row["rows"], row["mean_batch_rows"]) for key, row in stats.items()}, flush=True)

    with AutoServer(("127.0.0.1", 0), worker, enable_shm=True) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            measure("warm", 1)
            measure(f"rollout{args.games}", args.games // 8)
            measure("fair", 2, fair=True)
        finally:
            server.shutdown()
            thread.join()
            worker.close()


if __name__ == "__main__":
    main()
