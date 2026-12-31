"""Collect resumable v7 selfplay or multiworld shards (one run per output directory)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import zlib

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp.v62 import goal60_eval as goal60
from exp.v62.eval_live import DOTNET, EXP, positive, primary_filter, resolve_decks_file, save
from exp.v62.protected_seeds import FORBID, seed_ranges
from exp.v62.process_utils import _ready_port, _stop_process


BASELINE = goal60.V7_BASELINE
S8 = dict(flag[4:].split("=", 1) for flag in BASELINE["opponent_flags"])
SELFPLAY_SEARCH = ("rollout_k", "gumbel_m", "ev_rerank_top", "ev_worlds", "ev_prior_lambda",
                   "end_turn_completion", "ev_max_per_root", "ev_keep_policy_top", "mull_draws",
                   "exact_lethal", "lethal_k", "lethal_ms")
FLOATS = {"ev_prior_lambda", "temp", "mull_temp"}
BOOLS = {"end_turn_completion", "ev_keep_policy_top", "exact_lethal"}
MW_OPTIONS = ("replicates", "rollout_k", "roots_per_game", "capture_div", "pair_policy", "aa_check")
PROTECTED = tuple(seed_ranges(FORBID))
INT_MAX = 2**31 - 1


def check_seed_range(first, count, extra=()):
    # AutoRun.Play uses First + pair / 2, unchanged by deck swapping or sharding.
    last = first + count - 1
    if not 0 <= first <= last <= INT_MAX or count > INT_MAX // 2:
        raise ValueError("Expected a nonempty nonnegative seed range supported by the engine")
    for lo, hi in (*PROTECTED, *extra):
        if first <= hi and lo <= last:
            raise ValueError(f"Seed range {first}-{last} overlaps protected interval {lo}-{hi}")


@dataclass(frozen=True)
class Shard:
    first: int
    count: int
    swap: bool = False

    def paths(self, a):
        folder = a.out_dir / "shards"
        if a.command == "selfplay":
            name = f"v7_sp_{self.first}_s{int(self.swap)}"
            ext = ".jsonl"
        else:
            name = f"v7_mw_{self.first}"
            ext = ".jsonl.gz"
        return (folder / (name + ext), folder / (name + ".partial" + ext), folder / (name + ".meta.json"))


def shards(a):
    check_seed_range(a.first, a.seeds, seed_ranges(a.forbid_seeds))
    end = a.first + a.seeds
    return [Shard(first, min(a.shard_seeds, end - first), swap)
            for first in range(a.first, end, a.shard_seeds)
            for swap in ((False, True) if a.cross_decks else (False,))]


def server_command(a):
    b = BASELINE

    def path(name):
        return str(goal60.resolve_v7_path(b["checkpoints"][name]["path"]).resolve())

    def members(key):
        return ",".join(map(path, b[key]))

    def csv(key):
        return ",".join(map(str, b[key]))

    cmd = [sys.executable, str(EXP / "v62/gpu_server.py"), "--port", "0", "--device", a.device,
           "--bf16" if a.bf16 else "--no-bf16", "--max-batch", str(a.max_batch),
           "--coalesce-ms", str(a.coalesce_ms)]
    if b["eot_only_value"]:
        cmd.append("--v62-eot-only-value")
    for slot in range(2 if a.dual_slot else 1):
        options = {"v62-ckpt": path(b["ckpt"]), "v62-policy-ensemble": members("policy_ensemble"),
                   "v62-policy-weights": csv("policy_weights_input"), "v62-value-ensemble": members("value_ensemble"),
                   "v62-value-weights": csv("value_weights_input"), "v62-value-mask-modes": csv("value_mask_modes"),
                   "v62-eot-mask-mode": b["eot_mask_mode"], "v62-aux-autonet-ckpt": members("aux_autonet"),
                   "v62-aux-autonet-alpha": b["aux_autonet_alpha"], "v62-aux-autonet-policy-ckpt": members("aux_autonet_policy"),
                   "v62-aux-autonet-policy-alpha": b["aux_autonet_policy_alpha"],
                   "policy-logit-scale": b["policy_logit_scale"]}
        for key, value in options.items():
            cmd.extend((f"--{key}{slot}", str(value)))
        if b["aux_autonet_turn0"]:
            cmd.append(f"--v62-aux-autonet-turn0{slot}")
    return cmd


def engine_options(a):
    if a.command == "multiworld":
        # The MW engine uses a fixed pure policy for outer games and continuations.
        # These options configure the candidate search, capture and validation.
        opts = {key: getattr(a, key) for key in MW_OPTIONS}
        if a.hindsight_eval == 1:
            opts["hindsight_eval"] = 1
        return opts
    opts = dict(S8, **{key: getattr(a, key) for key in SELFPLAY_SEARCH})
    opts.update(temp=a.temp, mull_temp=a.mull_temp, record=1, include_privileged=0,
                report_full_opp_cfg=1, opp_mull_draws=a.mull_draws)
    if a.dual_slot:
        opts.update({"opp_" + key: opts[key] for key in S8})
    return opts


def engine_command(a, job, ports, output):
    check_seed_range(job.first, job.count, seed_ranges(a.forbid_seeds))
    models = [f"gpu:127.0.0.1:{port}/0" for port in ports]
    primary = a.primary_decks
    if primary.startswith("@"):
        primary = "@" + str(resolve_file(primary[1:]))
    command = "autostone-rollout" if a.command == "selfplay" else "autostone-multiworld-train"
    options = dict(first=job.first, seeds=job.count, workers=a.workers,
                   decks=resolve_file(a.decks_file), out=output, **engine_options(a))
    if primary != "all":
        options["primary_decks"] = primary
    if a.command == "selfplay":
        options.update(swap_decks=int(job.swap), model=models[0],
                       opp_model=f"gpu:127.0.0.1:{ports[0]}/1" if a.dual_slot else "self")
    else:
        options["model"] = "|".join(models)
    return [str(DOTNET), str(a.engine_dll.resolve()), command,
            *(f"{k}={int(v) if type(v) is bool else v}" for k, v in options.items())]


def resolve_file(value):
    path = Path(resolve_decks_file(value))
    return path if path.is_absolute() else EXP / path


def fingerprint(a, env):
    hash_file = goal60.sha256_file
    for entry in BASELINE["checkpoints"].values():
        if hash_file(goal60.resolve_v7_path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Frozen v7 checkpoint SHA256 mismatch: {entry['path']}")
    return goal60.digest_json(dict(
        version=1, baseline=BASELINE, engine=hash_file(a.engine_dll), decks=hash_file(resolve_file(a.decks_file)),
        primary=a.primary_decks, primary_file=(hash_file(resolve_file(a.primary_decks[1:]))
                                              if a.primary_decks.startswith("@") else None),
        command=a.command, options=engine_options(a), dual_slot=a.dual_slot,
        device=a.device, bf16=a.bf16, max_batch=a.max_batch, coalesce_ms=a.coalesce_ms,
        eval2x=a.eval2x, environment=env))


@contextmanager
def server(a, index, env):
    log = a.out_dir / "logs" / f"server_{index}.log"
    with log.open("wb") as output:
        proc = subprocess.Popen(server_command(a), cwd=EXP, env=env, stdout=output, stderr=subprocess.STDOUT)
    try:
        yield _ready_port(proc, log)
    finally:
        _stop_process(proc)


def read_summary(log, command):
    fields = {"games", "errors"} if command == "selfplay" else {"pairs", "aa_mismatches"}
    summary = None
    with log.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if line.lstrip().startswith("{"):
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict) and fields <= value.keys():
                    summary = value
    if summary is None:
        raise ValueError(f"Missing engine summary; inspect {log}")
    return summary


def validate_summary(a, job, summary):
    def equals(key, value):
        actual = summary.get(key)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"Unexpected summary {key}: {actual!r} (expected {value!r})")

    if a.command == "selfplay":
        equals("games", job.count * 2)
        equals("errors", 0)
        equals("swap_decks", job.swap)
        equals("record", True)
        equals("mull_draws", a.mull_draws)
        equals("opp_mull_draws", a.mull_draws)
        expected = dict(goal60.V7_SEARCH, MullTemp=0. if a.dual_slot else a.mull_temp)
        for key in SELFPLAY_SEARCH:
            if key != "mull_draws":
                name = "".join(s.title() for s in key.split("_"))
                expected[name] = bool(getattr(a, key)) if key in BOOLS else getattr(a, key)
        if summary.get("opp_cfg") != expected:
            raise ValueError("Engine did not report the requested S8 opponent search configuration")
        learner = dict(expected, MullTemp=a.mull_temp)
        if (not isinstance(summary.get("learner_cfg"), dict) or not summary["learner_cfg"] or
                any(learner.get(k) != v for k, v in summary["learner_cfg"].items())):
            raise ValueError("Engine did not report the requested S8 learner search configuration")
        return summary["games"]
    for key in ("outer_game_errors", "replicate_errors", "aa_mismatches"):
        equals(key, 0)
    equals("aa_check", a.aa_check)
    pairs = summary.get("pairs")
    if type(pairs) is not int or not 0 < pairs <= job.count * 2 * a.roots_per_game:
        raise ValueError(f"Unexpected multiworld pair count: {pairs}")
    return pairs


def validate_artifact(a, job, path, summary):
    expected = validate_summary(a, job, summary)
    check_seed_range(job.first, job.count, seed_ranges(a.forbid_seeds))
    mw = a.command == "multiworld"
    seen = set()
    opener = gzip.open if mw else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            seed = row["Seed"]
            seat = row["GameSeat" if mw else "Seat"]
            if type(seed) is not int or not job.first <= seed < job.first + job.count:
                raise ValueError(f"Unexpected game seed {seed!r} in {path}")
            if type(seat) is not int or seat not in (1, 2) or not row["Primary"] or not row["Opponent"]:
                raise ValueError(f"Invalid game seat or decks in {path}")
            if mw:
                key = row["PairId"]
                if (not isinstance(key, str) or not key.startswith(f"{seed}:{seat}:") or
                        row["AaCheck"] is not a.aa_check or row["AaMismatch"] is not False or
                        row["ValidWorlds"] != a.replicates or
                        {w["W"] for w in row["Replicates"]} != set(range(a.replicates)) or
                        len(row["Replicates"]) != a.replicates or
                        any(w.get("ErrorA") or w.get("ErrorB") or w.get("AaMismatch") for w in row["Replicates"]) or
                        any(not 0 <= row[k] <= 1 for k in ("MeanWinA", "MeanWinB")) or
                        (a.capture_div and type(row["DivValid"]) is not bool) or
                        any(not isinstance(row[key], typ) for key, typ in (("EotStateA", dict), ("EotStateB", dict),
                                                                           ("EotEventsA", list), ("EotEventsB", list)))):
                    raise ValueError(f"Invalid multiworld pair {key!r} in {path}")
            else:
                key = seed, seat
                arrays = ("Turn0Samples", "EotSamples", "Steps", "EventsSeat1", "EventsSeat2")
                if (row["GroupId"] != 0 or row["Winner"] not in (0, 1, 2) or
                        not all(isinstance(row[field], list) for field in arrays) or
                        not row["Steps"] or
                        any("OppHandIds" in step or "OppDeckCounts" in step for step in row["Steps"])):
                    raise ValueError(f"Invalid selfplay game {key} in {path}")
            if key in seen:
                raise ValueError(f"Duplicate row {key!r} in {path}")
            seen.add(key)
    if len(seen) != expected:
        raise ValueError(f"Artifact {path} has {len(seen)} rows, expected {expected}")


def completed(a, job, config):
    final, _, record = job.paths(a)
    try:
        meta = json.loads(record.read_bytes())
        if (meta["config"] != config or meta["job"] != asdict(job) or
                goal60.sha256_file(final) != meta["sha256"]):
            return False
        validate_artifact(a, job, final, meta["summary"])
    except (OSError, EOFError, KeyError, TypeError, ValueError, zlib.error):
        return False
    return True


def collect_shard(a, job, ports, config, env):
    final, partial, record = job.paths(a)
    log = a.out_dir / "logs" / (record.name.removesuffix(".meta.json") + ".log")
    partial.unlink(missing_ok=True)
    try:
        with log.open("wb") as output:
            result = subprocess.run(engine_command(a, job, ports, partial), cwd=EXP, stdout=output,
                                    stderr=subprocess.STDOUT, env=dict(env, DOTNET_gcServer="0"))
        if result.returncode:
            raise RuntimeError(f"Engine exited with status {result.returncode}; inspect {log}")
        summary = read_summary(log, a.command)
        validate_artifact(a, job, partial, summary)
        digest = goal60.sha256_file(partial)
        partial.replace(final)
        save(record, dict(config=config, job=asdict(job), sha256=digest, summary=summary))
    finally:
        partial.unlink(missing_ok=True)


def collect(a):
    jobs = shards(a)
    a.out_dir = a.out_dir.resolve()
    folder = a.out_dir / "shards"
    folder.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "logs").mkdir(exist_ok=True)
    pattern = "v7_sp_*.jsonl" if a.command == "selfplay" else "v7_mw_*.jsonl.gz"
    existing = {p for p in folder.glob(pattern) if ".partial." not in p.name}
    if existing - {job.paths(a)[0] for job in jobs}:
        raise ValueError("Output directory contains shards outside this job plan; use a separate directory")
    eval_env = goal60.eval2x_environment(a.eval2x)
    config = fingerprint(a, eval_env)
    pending = [j for j in jobs if not completed(a, j, config)]
    if pending:
        # Match goal60's treatment of stale acceleration switches.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("STONE_EVAL2X_", "MW_"))}
        env.update(eval_env)
        if a.command == "multiworld" and a.aa_check:
            print("A/A diagnostic: the engine compares identical branches, not training pairs", flush=True)
        if a.dual_slot:
            print("Dual slot: engine records the learner only and uses zero opponent mulligan temperature", flush=True)
        with ExitStack() as stack:
            ports = [stack.enter_context(server(a, i, env)) for i in range(a.local_servers)]

            def run(item):
                i, job = item
                selected = [ports[i % len(ports)]] if a.command == "selfplay" else ports
                collect_shard(a, job, selected, config, env)

            with ThreadPoolExecutor(max_workers=a.local_slots) as pool:
                for done, _ in enumerate(pool.map(run, enumerate(pending)), len(jobs) - len(pending) + 1):
                    print(f"Shards: {done}/{len(jobs)}", flush=True)
    result = dict(shards=len(jobs), reused=len(jobs) - len(pending), collected=len(pending))
    print(json.dumps(result), flush=True)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out-dir", type=Path, required=True)
    common.add_argument("--engine-dll", type=Path, default=goal60.V7_ENGINE)
    common.add_argument("--first", type=int, required=True)
    common.add_argument("--seeds", type=positive, required=True)
    common.add_argument("--shard-seeds", type=positive, default=10)
    common.add_argument("--forbid-seeds", default=FORBID, help="Additional exclusions; frozen exclusions always apply")
    common.add_argument("--decks-file", default="standard-decks-legend18.json")
    common.add_argument("--primary-decks", type=primary_filter, default="all")
    common.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    common.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    common.add_argument("--eval2x", action=argparse.BooleanOptionalAction, default=True)
    common.add_argument("--max-batch", type=positive, default=128)
    common.add_argument("--coalesce-ms", type=float, default=.5)
    common.add_argument("--workers", type=positive, default=4)
    common.add_argument("--local-servers", type=positive, default=1)
    common.add_argument("--local-slots", type=positive, default=1, help="Concurrent engine shard processes")
    subs = p.add_subparsers(dest="command", required=True)
    sp = subs.add_parser("selfplay", parents=[common])
    sp.add_argument("--dual-slot", action="store_true", help="Use slot 1 for the unrecorded opponent (zero mulligan temperature)")
    sp.add_argument("--cross-decks", action=argparse.BooleanOptionalAction, default=False)
    sp_defaults = {key: S8[key] for key in SELFPLAY_SEARCH}
    for name, default in dict(sp_defaults, temp=0., mull_temp=.05).items():
        kind = float if name in FLOATS else int
        sp.add_argument("--" + name.replace("_", "-"), type=kind, default=kind(default),
                        choices=(0, 1) if name in BOOLS else None)
    mw = subs.add_parser("multiworld", parents=[common])
    mw.set_defaults(dual_slot=False, cross_decks=False)
    mw.add_argument("--replicates", type=positive, default=16)
    mw.add_argument("--rollout-k", type=positive, default=16)
    mw.add_argument("--roots-per-game", type=positive, default=3)
    mw.add_argument("--capture-div", action=argparse.BooleanOptionalAction, default=True)
    mw.add_argument("--pair-policy", choices=("dual", "mixed", "top2", "macro_close"), default="dual")
    mw.add_argument("--aa-check", action="store_true", help="Diagnostic only: force identical branches")
    mw.add_argument("--hindsight-eval", type=int, choices=(0, 1), default=0)
    a = p.parse_args(argv)
    try:
        check_seed_range(a.first, a.seeds, seed_ranges(a.forbid_seeds))
        if not math.isfinite(a.coalesce_ms) or a.coalesce_ms < 0:
            raise ValueError("--coalesce-ms must be finite and nonnegative")
        if a.command == "selfplay":
            if any(not math.isfinite(getattr(a, k)) or getattr(a, k) < 0 for k in (*SELFPLAY_SEARCH, *FLOATS)):
                raise ValueError("Search budgets and temperatures must be finite and nonnegative")
            if min(a.rollout_k, a.gumbel_m, a.mull_draws, a.ev_worlds) < 1:
                raise ValueError("Rollout budget, gumbel width, worlds and mulligan draws must be positive")
        elif a.rollout_k < 2:
            raise ValueError("Multiworld --rollout-k must be at least 2")
    except ValueError as exc:
        p.error(str(exc))
    return a


def main(argv=None):
    return collect(parse_args(argv))


if __name__ == "__main__":
    main()
