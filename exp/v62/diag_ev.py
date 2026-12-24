"""Paired EV rerank diagnostics. Arms: --arms 30:1:0.002 30:1:0."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time

sys.dont_write_bytecode = True
if __package__:
    from . import eval_live as live
else:
    import eval_live as live


CONTROL = {"爆牌贼", "脏牧", "恩佐斯贼", "兆示鲜血K", "控制鲜血K"}


def summarize(rows):
    games = set()
    flipped = set()
    losses = []
    for row in rows:
        game = row["Seed"], row["Seat"], row["Swap"]
        games.add(game)
        if row["PriorFlippedChoice"]:
            flipped.add(game)
            losses.append(row["EvTopEvProb"] - row["ChosenEvProb"])

    def avg(key):
        return sum(r[key] for r in rows) / len(rows) if rows else None

    return dict(n_reranks=len(rows), PolicyTopInActive=avg("PolicyTopInActive"),
                PolicyTopInFinalists=avg("PolicyTopInFinalists"),
                mean_finalist_paths=avg("FinalistPaths"), mean_finalist_roots=avg("FinalistRoots"),
                PolicyEvDiverged=avg("PolicyEvDiverged"), PriorFlippedChoice=avg("PriorFlippedChoice"),
                mean_ev_sacrificed_on_flip=sum(losses) / len(losses) if losses else None,
                games_with_flip_frac=len(flipped) / len(games) if games else None)


def aggregate(rows):
    return {"all": summarize(rows),
            "legal>12": summarize([r for r in rows if r["LegalCount"] > 12]),
            "control5": summarize([r for r in rows if r["Primary"] in CONTROL])}


def arm(value):
    try:
        s, t, lmb = map(float, value.replace(",", ":").split(":"))
        if all(map(math.isfinite, (s, t, lmb))) and s >= 0 and t > 0 and lmb >= 0:
            return s, t, lmb
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected scale:temperature:lambda")


def ready(proc, log):
    deadline = time.monotonic() + 180
    with log.open("rb") as reader:
        while proc.poll() is None and time.monotonic() < deadline:
            offset = reader.tell()
            line = reader.readline()
            if not line.endswith(b"\n"):
                reader.seek(offset)
                time.sleep(.1)
            elif line.startswith(b"READY "):
                return int(line.split()[1])
    raise RuntimeError(f"Server did not start; see {log}")


def run_arm(a, settings, directory):
    scale, temp, weight = settings
    server = [sys.executable, str(live.EXP / "v62/gpu_server.py"), "--port", "0",
              "--policy-logit-scale0", str(scale), "--v62-ckpt0", str(a.ckpt.resolve()),
              "--legacy-ckpt1", str(live.LEGACY), "--bf16"]
    if a.value_ckpt:
        server += ["--v62-value-ckpt0", str(a.value_ckpt.resolve())]
    flags = [f for f in live.SEARCH_R12 if not f.startswith(("prior_temp=", "ev_prior_lambda="))]
    proc = None
    port = "PORT"
    rows = []
    try:
        if a.dry_run:
            print(sp.list2cmdline(server))
        else:
            log = directory / "server.log"
            with log.open("xb") as stream:
                proc = sp.Popen(server, cwd=live.EXP, stdout=stream, stderr=sp.STDOUT)
            port = ready(proc, log)
        for swap in (0, 1):
            diag = directory / f"ev-{swap}.jsonl"
            gpu = f"gpu:127.0.0.1:{port}"
            cmd = [str(live.DOTNET), str(a.engine_dll.resolve()), "autostone-rollout",
                   f"first={a.first}", f"seeds={a.seeds}", f"workers={a.workers}",
                   f"decks={live.resolve_decks_file(a.decks_file)}", f"model={gpu}/0",
                   f"opp_model={gpu}/1", f"out={directory / f'games-{swap}.jsonl'}",
                   "temp=0", "record=0", f"swap_decks={swap}", *flags, *live.OPP,
                   f"prior_temp={temp}", f"ev_prior_lambda={weight}", f"ev_diag_log={diag}"]
            if a.dry_run:
                print(sp.list2cmdline(cmd))
                continue
            result = sp.run(cmd, cwd=live.EXP, stdout=sp.PIPE, check=True,
                            env=dict(os.environ, DOTNET_gcServer="0"))
            summary = next(json.loads(line) for line in reversed(result.stdout.splitlines())
                           if line.lstrip().startswith(b"{"))
            live.verify(summary, a.seeds, mode="search", exact_lethal=True, record=False,
                        swap_decks=bool(swap), prior_temp=temp, ev_prior_lambda=weight)
            if not diag.is_file() or not diag.stat().st_size:
                raise RuntimeError(f"No diagnostics at {diag}; check engine support")
            with diag.open(encoding="utf-8-sig") as stream:
                rows.extend(dict(json.loads(line), Swap=swap) for line in stream)
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
    if not a.dry_run:
        report = dict(scale=scale, prior_temp=temp, ev_prior_lambda=weight, **aggregate(rows))
        output = json.dumps(report, indent=2, allow_nan=False)
        (directory / "summary.json").write_text(output + "\n", encoding="utf-8")
        print(directory, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, default=7130000)
    p.add_argument("--seeds", type=live.positive, default=36)
    p.add_argument("--workers", type=live.positive, default=4)
    p.add_argument("--arms", nargs="+", type=arm, default=[arm("30:1:.002"), arm("30:1:0")])
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--value-ckpt", type=Path)
    p.add_argument("--out-dir", type=Path, default=live.EXP / "v62/diag_ev")
    p.add_argument("--engine-dll", type=Path, default=live.GAP / "engine/Experiment.dll")
    p.add_argument("--decks-file", default=live.DEFAULT_DECKS_FILE)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not a.ckpt:
        if not a.dry_run:
            p.error("--ckpt is required for live runs")
        a.ckpt = Path("learner.pt")
    root = a.out_dir.resolve()
    if not a.dry_run:
        root.mkdir(parents=True, exist_ok=True)
    for i, settings in enumerate(a.arms):
        prefix = f"arm-{i}-"
        directory = root / (prefix + "preview") if a.dry_run else Path(tempfile.mkdtemp(prefix=prefix, dir=root))
        run_arm(a, settings, directory)


if __name__ == "__main__":
    main()
