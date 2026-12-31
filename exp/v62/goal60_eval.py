"""Resumable paired evaluation against the frozen r5-3722 or v7 champion."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
import re
from pathlib import Path
from statistics import mean
import subprocess as sp
import sys
import tempfile
from threading import Lock
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp.v62.eval_live import (compact, stats, cross_pair_stats, save, control_rpc,
                               OPP, SEARCH, SEARCH_R12, GATE_DEFAULTS, DOTNET, EXP,
                               LEGACY, PYTHON, ROOT, resolve_decks_file, exact_sign_p, score,
                               positive, split_servers, primary_filter)
from exp.v62.gpu_server import (AUTONET_VALUE_BUCKETS, EOT_MASK_MODES, add_autonet_value_args, autonet_alpha,
                                csv_items, ensemble_weights, ensemble_mask_modes, resolve_autonet_value_routes)
from exp.v62.process_utils import _stop_process
from exp.v62.v7_manifest import V7_BASELINE, V71_BASELINE, resolve_v7_path, sha256_file


ENGINE = EXP / "bin/fasterstone-sparse-search-1218/Experiment.dll"
V71_ENGINE = EXP / "bin/Release/net10.0/Experiment.dll"
FROZEN = ("v7", "v71")
V7_ENGINE = resolve_v7_path(V7_BASELINE["engine_dll"]["path"])
V7_SEARCH = dict(SEARCH, **GATE_DEFAULTS, RolloutK=48, GumbelM=20, EvRerankTop=10, EvWorlds=16,
                 QAgg="world2max", QNorm="minmax", EvRerankRollout=True, EotEval="neural",
                 RootDedupePos=True, AntiOptimism=True, EvPriorLambda=.004, EndTurnCompletion=True,
                 DeterministicSearch=True, TwoLayer=False, ReplyMode="none", ChoiceCoverMax=4,
                 EvMaxPerRoot=2, EvKeepPolicyTop=True)
V71_SEARCH = dict(V7_SEARCH, RolloutK=112, GumbelM=28, EvRerankTop=16, EvWorlds=28,
                  EvPriorLambda=.002, EvFreshWorlds=True, ReplyMode="ev_reply_crn",
                  ReplyTop=4, ReplyBlend=.45, ReplyBeta=0., TruncPlies=2, TruncWorlds=12,
                  TruncRolloutK=3, TruncLethalK=64, TruncMargin=.08)
EVAL2X_PLAN = ROOT / "v6.2/v6.2.3/value-lab/v3-scale12k/audit_7993000_20261223/queue_plan.json"
EVAL2X_PATHS = {"TRITON_CACHE_DIR", "PYTHONPATH", "STONE_EVAL2X_NATIVE_ENCODER"}
# ResolveOpponentSearch inherits these from the learner unless explicitly set.
OPP_FLAGS = OPP + """opp_end_turn_completion=0 opp_deterministic_search=1 opp_two_layer=0
opp_reply_mode=neural opp_choice_cover_max=4 opp_ev_max_per_root=0
opp_ev_keep_policy_top=0 opp_ev_fresh_worlds=0 opp_afterstate_ev=0
opp_adv_spread_gate=0 opp_prior_temp=1 opp_search_random_prob=0""".split()
LEARNER_KEYS = {flag.split("=", 1)[0][4:] for flag in OPP_FLAGS} | {
    "include_privileged", "mull_draws", "mull_temp"}
ISOLATED_LEARNER_KEYS = set("""ev_two_layer deck_plans plan_scale threat_eval defense_fallback
blunder_guards trailing_hp intent_search plan_eval reply_top reply_w reply_nodes reply_blend
reply_beta reply_gate trunc_plies trunc_worlds trunc_rollout_k trunc_temp trunc_lethal_k
trunc_margin beam_w beam_boost_w beam_branch beam_top_k""".split())


def baseline_for(preset):
    return {"v7": V7_BASELINE, "v71": V71_BASELINE}[preset]


def is_isolated_engine(engine_dll):
    directory = Path(engine_dll).resolve().parent
    return (Path(engine_dll).resolve() == V71_ENGINE.resolve() or re.match(r"v[0-9]+(?:[.][0-9]+)?-", directory.name.lower()) is not None or
            any(part.lower().startswith("goal60-search") for part in directory.parts))


def opponent_flags(engine_dll, opp_preset="r5-3722"):
    if opp_preset in FROZEN:
        if not is_isolated_engine(engine_dll):
            raise ValueError(f"The {opp_preset} opponent requires an isolated engine")
        return baseline_for(opp_preset)["opponent_flags"].copy()
    if not is_isolated_engine(engine_dll):
        return OPP_FLAGS
    return ["opp_reply_mode=none" if flag == "opp_reply_mode=neural" else flag for flag in OPP_FLAGS] + [
        "opp_mull_draws=16"]


def merge_learner_flags(overrides, *, isolated_engine=False):
    flags = dict(flag.split("=", 1) for flag in SEARCH_R12)
    allowed = LEARNER_KEYS | ISOLATED_LEARNER_KEYS if isolated_engine else LEARNER_KEYS
    for flag in overrides:
        key, sep, value = flag.partition("=")
        key = key.strip().lower()
        if not sep or not key or not value or value != value.strip():
            raise ValueError(f"Expected learner flag key=val: {flag!r}")
        if key.startswith(("opp_", "zero_search")) or (key == "include_privileged" and value != "0"):
            raise ValueError(f"Forbidden learner flag: {flag}")
        # Older engines share these search and mulligan options between both players.
        if key not in allowed or (not isolated_engine and key == "mull_draws" and value != "16"):
            raise ValueError(f"Flag cannot be isolated to the learner on this engine: {flag}")
        flags[key] = value
    return [f"{key}={value}" for key, value in flags.items()]


def verify_shard_summary(summary, count, max_shard_errors=0, swap=None, *, opp_preset="r5-3722"):
    errors, games = summary["errors"], summary["games"]
    if (type(errors) is not int or type(games) is not int or not 0 <= errors <= max_shard_errors
            or games < 0 or games + errors != count * 2):
        raise ValueError(f"Invalid shard game/error count: {summary}")
    if summary.get("include_privileged", 0) != 0 or summary.get("zero_search", False):
        raise ValueError("Privileged or zero-search rollout is forbidden")
    if opp_preset == "v71":
        valid_cfg = summary["opp_cfg"] == V71_SEARCH
        draws = summary.get("opp_mull_draws")
        expected_draws = 64
    elif opp_preset == "v7":
        valid_cfg = summary["opp_cfg"] == V7_SEARCH
        draws = summary.get("opp_mull_draws")
        expected_draws = 32
    else:
        valid_cfg = {**GATE_DEFAULTS, **summary["opp_cfg"]} == {**GATE_DEFAULTS, **SEARCH}
        draws = summary.get("opp_mull_draws", summary.get("mull_draws", 16))
        expected_draws = 16
    if not valid_cfg:
        raise ValueError(f"Unexpected frozen opponent config: {summary['opp_cfg']}")
    if draws != expected_draws:
        raise ValueError("Unexpected frozen opponent mulligan draws")
    if swap is not None and summary.get("swap_decks", False) != swap:
        raise ValueError("Shard swap_decks mismatch")


def eval2x_environment(enabled, plan=None):
    plan = EVAL2X_PLAN if plan is None else Path(plan)
    if not enabled or not plan.is_file():
        return {}
    arms = json.loads(plan.read_bytes())["arms"]
    env = next(iter(arms.values()))["environment"]
    if any(arm["environment"] != env for arm in arms.values()):
        raise ValueError("Eval2x audit arms have different environments")
    return {key: value for key, value in env.items()
            if key not in EVAL2X_PATHS or Path(value).exists()}


def digest_json(data, *, canonical=True):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=canonical).encode()).hexdigest()


def _turn0_inherits_aux_alpha(a):
    return (getattr(a, "v62_aux_autonet_turn0_ckpt", None) is not None
            and getattr(a, "v62_aux_autonet_turn0_alpha", None) is None)


def fingerprint(a, flags, env):
    hashes = {}

    def file(path):
        if path is None:
            return None
        path = Path(path).resolve(strict=True)
        if path not in hashes:
            hashes[path] = sha256_file(path)
        return dict(path=str(path), sha256=hashes[path])

    def members(spec):
        return [file(p) for p in csv_items(spec)]

    policy = members(a.v62_policy_ensemble)
    values = members(a.v62_value_ensemble)
    mulligan = members(a.v62_mulligan_ckpt)
    auxiliary = members(getattr(a, "v62_aux_autonet_ckpt", None))
    # Keep fingerprints of existing non-hybrid evaluations resumable.
    aux_fingerprint = (dict(aux_autonet=auxiliary, aux_autonet_alpha=a.v62_aux_autonet_alpha,
                            aux_autonet_turn0=a.v62_aux_autonet_turn0) if auxiliary else {})
    if not auxiliary and _turn0_inherits_aux_alpha(a):
        aux_fingerprint["aux_autonet_alpha"] = a.v62_aux_autonet_alpha
    policy_alpha = getattr(a, "v62_aux_autonet_policy_alpha", 0.0)
    if policy_alpha > 0:
        auxiliary_policy = members(getattr(a, "v62_aux_autonet_policy_ckpt", None))
        if auxiliary_policy:
            aux_fingerprint.update(aux_autonet_policy=auxiliary_policy, aux_autonet_policy_alpha=policy_alpha)
    for bucket in AUTONET_VALUE_BUCKETS:
        key = f"aux_autonet_{bucket}"
        checkpoint = getattr(a, f"v62_{key}_ckpt", None)
        alpha = getattr(a, f"v62_{key}_alpha", None)
        if checkpoint is not None:
            aux_fingerprint[key] = members(checkpoint)
        if alpha is not None:
            aux_fingerprint[f"{key}_alpha"] = alpha
    deck_file = Path(resolve_decks_file(a.decks_file))
    if not deck_file.is_absolute():
        deck_file = EXP / deck_file
    primary_file = None
    if a.primary_decks.startswith("@"):
        primary_file = file(EXP / a.primary_decks[1:])
    preset = getattr(a, "opp_preset", "r5-3722")
    pinned = {}
    opp_path = a.opp_ckpt
    if preset in FROZEN:
        b = baseline_for(preset)
        for entry in b["checkpoints"].values():
            if file(resolve_v7_path(entry["path"]))["sha256"] != entry["sha256"]:
                raise ValueError(f"{preset} checkpoint SHA256 mismatch: {entry['path']}")
        pinned = dict(opp_preset=preset, opp_baseline=b)
        opp_path = resolve_v7_path(b["checkpoints"][b["ckpt"]]["path"])
    return dict(ckpt=file(a.ckpt), opp_ckpt=file(opp_path), value_ckpt=file(a.value_ckpt),
                policy_ensemble=policy, policy_weights=ensemble_weights(policy, a.v62_policy_weights),
                value_ensemble=values, value_weights=ensemble_weights(values, a.v62_value_weights),
                value_mask_modes=ensemble_mask_modes(values, a.v62_value_mask_modes0, a.v62_eot_mask_mode0),
                mulligan_ensemble=mulligan, mulligan_weights=ensemble_weights(mulligan),
                eot_only_value=a.v62_eot_only_value, eot_mask_mode=a.v62_eot_mask_mode0,
                policy_logit_scale=a.policy_logit_scale, learner_flags=flags,
                opponent_flags=opponent_flags(a.engine_dll, preset),
                engine_dll=file(a.engine_dll), decks_file=file(deck_file), primary_decks=a.primary_decks,
                primary_decks_file=primary_file, cross_decks=a.cross_decks, eval2x=a.eval2x,
                eval2x_environment=env, **aux_fingerprint, **pinned)


def server_command(a, role):
    cmd = [PYTHON, EXP / "v62/gpu_server.py", "--port", "0", "--device", "cuda", "--bf16",
           "--max-batch", str(a.server_max_batch), "--coalesce-ms", str(a.server_coalesce_ms)]
    if role == "shared":
        return cmd + model_arguments(a, "learner") + model_arguments(a, "opponent")
    return cmd + model_arguments(a, role)


def model_arguments(a, role):
    cmd = []
    if role == "opponent":
        if getattr(a, "opp_preset", "r5-3722") in FROZEN:
            b = baseline_for(a.opp_preset)

            def path(name):
                return str(resolve_v7_path(b["checkpoints"][name]["path"]).resolve())

            def members(key):
                return ",".join(map(path, b[key]))

            def weights(key):
                # The server normalizes the supplied weights; use the original inputs once.
                return ",".join(map(str, b[key + "_input"]))

            return cmd + [
                "--v62-ckpt1", path(b["ckpt"]),
                "--v62-policy-ensemble1", members("policy_ensemble"), "--v62-policy-weights1", weights("policy_weights"),
                "--v62-value-ensemble1", members("value_ensemble"), "--v62-value-weights1", weights("value_weights"),
                "--v62-value-mask-modes1", ",".join(b["value_mask_modes"]),
                *(["--v62-eot-only-value"] if b["eot_only_value"] else []), "--v62-eot-mask-mode1", b["eot_mask_mode"],
                "--v62-aux-autonet-ckpt1", members("aux_autonet"),
                "--v62-aux-autonet-alpha1", str(b["aux_autonet_alpha"]), "--v62-aux-autonet-turn01",
                "--v62-aux-autonet-policy-ckpt1", members("aux_autonet_policy"),
                "--v62-aux-autonet-policy-alpha1", str(b["aux_autonet_policy_alpha"]),
                "--policy-logit-scale1", str(b["policy_logit_scale"]),
                *(["--v62-aux-autonet-turn0-ckpt1", members("aux_autonet"),
                   "--v62-aux-autonet-turn0-alpha1", str(b["aux_autonet_turn0_alpha"])]
                  if "aux_autonet_turn0_alpha" in b else []),
            ]
        return cmd + ["--legacy-ckpt1", a.opp_ckpt.resolve()]
    cmd += ["--v62-ckpt0", a.ckpt.resolve(), "--policy-logit-scale0", str(a.policy_logit_scale),
            "--v62-eot-mask-mode0", a.v62_eot_mask_mode0]
    if a.v62_eot_only_value:
        cmd.append("--v62-eot-only-value")
    if a.value_ckpt:
        cmd += ["--v62-value-ckpt0", a.value_ckpt.resolve()]
    for key in ("policy_ensemble", "policy_weights", "value_ensemble", "value_weights", "mulligan_ckpt"):
        value = getattr(a, "v62_" + key)
        if value is not None:
            if key.endswith(("ensemble", "ckpt")):
                value = ",".join(str(Path(p).resolve()) for p in csv_items(value))
            cmd += ["--v62-" + key.replace("_", "-") + "0", value]
    if a.v62_value_mask_modes0 is not None:
        cmd += ["--v62-value-mask-modes0", a.v62_value_mask_modes0]
    if paths := csv_items(getattr(a, "v62_aux_autonet_ckpt", None)):
        cmd += ["--v62-aux-autonet-ckpt0", ",".join(str(Path(p).resolve()) for p in paths),
                "--v62-aux-autonet-alpha0", str(a.v62_aux_autonet_alpha)]
        if a.v62_aux_autonet_turn0:
            cmd.append("--v62-aux-autonet-turn00")
    elif _turn0_inherits_aux_alpha(a):
        cmd += ["--v62-aux-autonet-alpha0", str(a.v62_aux_autonet_alpha)]
    for bucket in AUTONET_VALUE_BUCKETS:
        key = f"v62_aux_autonet_{bucket}"
        checkpoint = getattr(a, f"{key}_ckpt", None)
        alpha = getattr(a, f"{key}_alpha", None)
        if checkpoint is not None:
            resolved = ",".join(str(Path(p).resolve()) for p in csv_items(checkpoint))
            cmd += [f"--v62-aux-autonet-{bucket}-ckpt0", resolved]
        if alpha is not None:
            cmd += [f"--v62-aux-autonet-{bucket}-alpha0", str(alpha)]
    if paths := csv_items(getattr(a, "v62_aux_autonet_policy_ckpt", None)):
        cmd += ["--v62-aux-autonet-policy-ckpt0", ",".join(str(Path(p).resolve()) for p in paths),
                "--v62-aux-autonet-policy-alpha0", str(a.v62_aux_autonet_policy_alpha)]
    return cmd


@contextmanager
def server(a, role, index, env):
    log = a.out_dir / f"gpu_{role}{index}.log"
    # Do not inherit stale acceleration switches from an unrelated experiment.
    child_env = {k: v for k, v in os.environ.items() if not k.startswith(("STONE_EVAL2X_", "MW_"))}
    child_env.update(env)
    port = None
    with log.open("wb") as output, log.open("rb") as reader:
        proc = sp.Popen(server_command(a, role), cwd=EXP, stdout=output, stderr=sp.STDOUT, env=child_env)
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
                    yield port
                    return
            raise RuntimeError(f"GPU server failed to start. See {log}")
        finally:
            try:
                if port and proc.poll() is None:
                    control_rpc(port, "shutdown")
                    proc.wait(timeout=10)
            finally:
                _stop_process(proc)


def rollout(a, flags, ports, first, count, swap):
    with tempfile.TemporaryDirectory(dir=a.out_dir) as tmp:
        out = Path(tmp) / "games.rollout.jsonl"
        preset = getattr(a, "opp_preset", "r5-3722")
        cmd = [DOTNET, a.engine_dll.resolve(), "autostone-rollout", f"first={first}", f"seeds={count}",
               f"workers={a.workers}", f"decks={resolve_decks_file(a.decks_file)}",
               f"model=gpu:127.0.0.1:{ports[0]}/0", f"opp_model=gpu:127.0.0.1:{ports[1]}/1",
               f"out={out}", "temp=0", "record=0", f"swap_decks={int(swap)}", *flags, *opponent_flags(a.engine_dll, preset)]
        if preset in FROZEN:
            cmd.append("report_full_opp_cfg=1")
        if a.primary_decks != "all":
            cmd.append(f"primary_decks={a.primary_decks}")
        run = sp.run(cmd, cwd=EXP, capture_output=True,
                     env=dict(os.environ, DOTNET_gcServer="0", AUTOSTONE_EXACT_CACHE=str(int(getattr(a, "exact_client_cache", False)))))
        lines = [line for line in run.stdout.splitlines() if line.lstrip().startswith(b"{")]
        if run.returncode or not lines:
            raise RuntimeError((run.stdout + run.stderr)[-4000:].decode(errors="replace"))
        summary = json.loads(lines[-1])
        verify_shard_summary(summary, count, a.max_shard_errors, swap, opp_preset=preset)
        with out.open(encoding="utf-8-sig") as stream:
            games = compact(stream, first, count, require_cthun=False, max_errors=a.max_shard_errors,
                            swapped=swap, key_swap=True)
        if len(games) != summary["games"]:
            raise ValueError("Rollout row count does not match summary")
        return summary, games


def shard_record(matchup, job, summary, games, start, end):
    first, count, swap = job
    rows = list(games.values())
    meta = dict(version=1, matchup=matchup, first=first, count=count, swap_decks=swap,
                start=start, end=end, rollout_summary=summary, rows=rows,
                sha256=digest_json(rows, canonical=False))
    meta["shard_sha256"] = digest_json(meta)
    return meta


def verify_record(meta, job, max_errors, matchup=None):
    first, count, swap = job
    if "matchup" in meta or matchup is not None:
        if meta.get("version") != 1 or (meta["first"], meta["count"], meta["swap_decks"]) != job:
            raise ValueError("Shard metadata mismatch")
        if matchup is not None and meta["matchup"] != matchup:
            raise ValueError("Shard matchup fingerprint mismatch")
        if digest_json({k: v for k, v in meta.items() if k != "shard_sha256"}) != meta.get("shard_sha256"):
            raise ValueError("Corrupt shard metadata or rows")
    preset = meta.get("matchup", {}).get("opp_preset", "r5-3722")
    verify_shard_summary(meta["rollout_summary"], count, max_errors, swap, opp_preset=preset)
    if digest_json(meta["rows"], canonical=False) != meta.get("sha256"):
        raise ValueError("Corrupt shard rows")
    games = compact(map(json.dumps, meta["rows"]), first, count, require_cthun=False,
                    max_errors=max_errors, swapped=swap, key_swap=True)
    if len(games) != meta["rollout_summary"]["games"]:
        raise ValueError("Shard row count does not match summary")
    return games


def add_games(games, new):
    if games.keys() & new.keys():
        raise ValueError("Duplicate shard game keys")
    games.update(new)


def load_comparison(directory, max_errors=0, matchup=None):
    games = {}
    reference = None
    paths = sorted((directory / "shards").glob("*.json"))
    if not paths:
        raise ValueError(f"No comparison shards in {directory}")
    for path in paths:
        meta = json.loads(path.read_bytes())
        if "matchup" in meta:
            job = (meta["first"], meta["count"], meta["swap_decks"])
            identity = meta["matchup"]
            if matchup is not None and identity["opp_ckpt"]["sha256"] != matchup["opp_ckpt"]["sha256"]:
                raise ValueError(f"Comparison opponent checkpoint mismatch: {path}")
            if matchup is not None and identity.get("opp_baseline") != matchup.get("opp_baseline"):
                raise ValueError(f"Comparison opponent preset mismatch: {path}")
        else:
            # eval_live.py names shards by first seed and (optionally) swap direction.
            first = int(path.stem.split("_", 1)[0])
            summary = meta["rollout_summary"]
            count = (summary["games"] + summary["errors"]) // 2
            job = (first, count, meta.get("swap_decks", False))
            identity = {k: v for k, v in meta.items() if k not in (
                "first", "count", "start", "end", "rollout_summary", "sha256", "rows", "swap_decks", "record")}
            if matchup is not None and (matchup.get("opp_preset") in FROZEN or meta.get("opp_is_v62", False) or
                    (meta.get("opp_ckpt") and Path(meta["opp_ckpt"]).resolve() != Path(matchup["opp_ckpt"]["path"]))):
                raise ValueError(f"Comparison opponent checkpoint mismatch: {path}")
        if reference is not None and reference != identity:
            raise ValueError(f"Mixed matchup fingerprints in comparison directory: {path}")
        reference = identity
        add_games(games, verify_record(meta, job, max_errors))
    return games


def cluster_interval(diffs, lower, upper):
    """Normal 95% CI with seed-clustered standard error, including partial seeds."""
    clusters = defaultdict(list)
    for key, value in diffs.items():
        clusters[key[0]].append(value)
    n, g = len(diffs), len(clusters)
    if g < 2:
        return None
    center = mean(diffs.values())
    variance = g / (g - 1) * sum((sum(v) - len(v) * center) ** 2 for v in clusters.values()) / n**2
    radius = 1.96 * math.sqrt(variance)
    return [max(lower, center - radius), min(upper, center + radius)]


def paired_comparison(games, baseline):
    common = games.keys() & baseline.keys()
    diffs = {}
    for key in sorted(common):
        row, other = games[key], baseline[key]
        if any(row[field] != other[field] for field in ("Primary", "Opponent")):
            raise ValueError(f"Deck mismatch for paired game {key}")
        diffs[key] = 100 * (score(row) - score(other))
    gains = sum(v > 0 for v in diffs.values())
    losses = sum(v < 0 for v in diffs.values())

    def avg(values):
        values = list(values)
        return mean(values) if values else None

    return dict(common_games=len(common), common_seeds=len({key[0] for key in common}),
                delta_pp=avg(diffs.values()), ci95_pp=cluster_interval(diffs, -100, 100),
                gains=gains, losses=losses, ties=len(common) - gains - losses,
                mcnemar_p=exact_sign_p(gains, losses) if common else None,
                S1_pp=avg(v for k, v in diffs.items() if k[1] == 1),
                S2_pp=avg(v for k, v in diffs.items() if k[1] == 2))


def deck_stats(games, field):
    decks = defaultdict(list)
    for row in games.values():
        decks[row[field]].append(row)
    result = {}
    for deck, rows in sorted(decks.items()):
        seats = [[score(r) for r in rows if r["Seat"] == seat] for seat in (1, 2)]
        result[deck] = dict(games=len(rows), overall=mean(map(score, rows)),
                            S1=mean(seats[0]) if seats[0] else None, S2=mean(seats[1]) if seats[1] else None)
    return result


def aggregate_stats(games, errors):
    if {r["Seat"] for r in games.values()} == {1, 2}:
        return stats(games, errors)
    # A nonzero shard error allowance can leave only one seat represented.
    rows = list(games.values())

    def avg(values):
        values = list(values)
        return mean(values) if values else None

    def mfd(opponent):
        seats = [(r, 3 - r["Seat"] if opponent else r["Seat"]) for r in rows]
        turns = sum(r[f"TurnsSeat{s}"] for r, s in seats)
        return 100 * sum(r[f"MissedFreeDamageSeat{s}"] for r, s in seats) / turns if turns else None

    return dict(games=len(rows), overall=avg(map(score, rows)), draws=sum(r["Winner"] == 0 for r in rows),
                S1=avg(score(r) for r in rows if r["Seat"] == 1), S2=avg(score(r) for r in rows if r["Seat"] == 2),
                avg_turns=avg(r["Turns"] for r in rows), learner_MFD_pct=mfd(False), opp_MFD_pct=mfd(True), errors=errors)


def report(result):
    def fmt(v, scale=1):
        return "NA" if v is None else f"{v * scale:.2f}"

    def ci(v, scale=1):
        return "NA" if v is None else f"[{fmt(v[0], scale)}, {fmt(v[1], scale)}]"

    s, cross = result["stats"], result["cross_stats"]
    matchup = result["matchup"]
    k, m = {"v7": (48, 20), "v71": (112, 28)}.get(matchup.get("opp_preset"), (16, 12))
    lines = ["# Goal60 paired evaluation", "", f"Learner: `{matchup['ckpt']['path']}`",
             f"Opponent: `{matchup['opp_ckpt']['path']}` (K={k}, M={m}, exact_lethal=1)", "",
             f"Games: {s['games']}; win rate (draws count half): **{fmt(s['overall'], 100)}%**; "
             f"S1: {fmt(s['S1'], 100)}%; S2: {fmt(s['S2'], 100)}%.",
             f"Seed-clustered 95% CI (%): {ci(cross['ci95'], 100)}; "
             f"mirror W/L/T: {cross['mirror_gains']}/{cross['mirror_losses']}/{cross['mirror_ties']}.",
             f"MFD learner/opponent: {fmt(s['learner_MFD_pct'])}%/{fmt(s['opp_MFD_pct'])}%; "
             f"average turns: {fmt(s['avg_turns'])}; errors: {s['errors']}.",
             f"Active wall time: {s['wall_s']:.1f}s; games/hour: {s['games_per_hr']:.1f}."]
    for title, breakdown in result["per_deck"].items():
        lines += ["", f"## {title}", "", "| Deck | Games | Win % | S1 % | S2 % |", "|---|---:|---:|---:|---:|"]
        for deck, d in breakdown.items():
            lines.append(f"| {deck} | {d['games']} | {fmt(d['overall'], 100)} | {fmt(d['S1'], 100)} | {fmt(d['S2'], 100)} |")
    if result["paired"]:
        lines += ["", "## Paired comparisons", "",
                  "| Reference | Common games | Delta (pp) | 95% CI (pp) | Gains/losses | Exact McNemar p | S1/S2 (pp) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for directory, d in result["paired"].items():
            p = "NA" if d["mcnemar_p"] is None else f"{d['mcnemar_p']:.4g}"
            lines.append(f"| {directory} | {d['common_games']} | {fmt(d['delta_pp'])} | {ci(d['ci95_pp'])} | "
                         f"{d['gains']}/{d['losses']} | {p} | {fmt(d['S1_pp'])}/{fmt(d['S2_pp'])} |")
    return "\n".join(lines) + "\n"


def evaluate(a):
    flags = merge_learner_flags(a.learner_flag, isolated_engine=is_isolated_engine(a.engine_dll))
    env = eval2x_environment(a.eval2x)
    matchup = fingerprint(a, flags, env)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    folder = a.out_dir / "shards"
    folder.mkdir(exist_ok=True)
    end = a.first + a.seeds
    jobs = [(first, min(a.shard_seeds, end - first), swap)
            for first in range(a.first, end, a.shard_seeds)
            for swap in ((False, True) if a.cross_decks else (False,))]

    def path_for(job):
        return folder / f"{job[0]}_s{int(job[2])}.json"

    unexpected = set(folder.glob("*.json")) - {path_for(job) for job in jobs}
    if unexpected:
        raise ValueError(f"Unexpected shards in output directory: {sorted(unexpected)}")
    done, pending = [], []
    for job in jobs:
        path = path_for(job)
        if not path.exists():
            pending.append(job)
        else:
            meta = json.loads(path.read_bytes())
            done.append((verify_record(meta, job, a.max_shard_errors, matchup), meta))
    refs = {str(path.resolve()): load_comparison(path, a.max_shard_errors, matchup) for path in a.compare_dir}
    if pending:
        with ExitStack() as stack:
            capacity = min(a.local_slots, len(pending))
            if a.shared_model_servers:
                shared = [stack.enter_context(server(a, "shared", i, env))
                          for i in range(min(capacity, a.shared_model_servers))]
                ports = [shared, shared]
            else:
                learners, opponents = split_servers(a.split_model_servers)
                ports = [[stack.enter_context(server(a, role, i, env)) for i in range(min(capacity, n))]
                         for role, n in (("learner", learners), ("opponent", opponents))]
            active = defaultdict(int)
            lock = Lock()

            def run_shard(job):
                with lock:
                    chosen = tuple(min(group, key=active.__getitem__) for group in ports)
                    for port in chosen:
                        active[port] += job[1]
                try:
                    start = time.time()
                    summary, games = rollout(a, flags, chosen, *job)
                    meta = shard_record(matchup, job, summary, games, start, time.time())
                    verify_record(meta, job, a.max_shard_errors, matchup)
                    save(path_for(job), meta)
                    return games, meta
                finally:
                    with lock:
                        for port in chosen:
                            active[port] -= job[1]

            with ThreadPoolExecutor(max_workers=a.local_slots) as pool:
                for future in as_completed([pool.submit(run_shard, job) for job in pending]):
                    done.append(future.result())
                    print(f"Shards: {len(done)}/{len(jobs)}", flush=True)
    games = {}
    for rows, _ in done:
        add_games(games, rows)
    errors = sum(meta["rollout_summary"]["errors"] for _, meta in done)
    wall = last = 0
    for start, stop in sorted((meta["start"], meta["end"]) for _, meta in done):
        if not 0 <= start <= stop or not math.isfinite(stop):
            raise ValueError("Invalid shard time interval")
        wall += max(0, stop - max(last, start))
        last = max(last, stop)
    cross = cross_pair_stats(games)
    if not a.cross_decks:
        cross["ci95"] = cluster_interval({k: score(r) for k, r in games.items()}, 0, 1)
    result = dict(matchup=matchup, first=a.first, seeds=a.seeds,
                  stats=dict(aggregate_stats(games, errors), wall_s=wall, games_per_hr=len(games) * 3600 / wall if wall else 0),
                  cross_stats=cross, per_deck={"Primary/Own deck": deck_stats(games, "Primary"),
                                              "vs Opponent deck": deck_stats(games, "Opponent")},
                  paired={name: paired_comparison(games, ref) for name, ref in refs.items()})
    save(a.out_dir / "summary.json", result)
    save(a.out_dir / "REPORT.md", report(result))
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    learner = parser.add_mutually_exclusive_group(required=True)
    learner.add_argument("--ckpt", type=Path)
    learner.add_argument("--legacy-ckpt", type=Path)
    parser.add_argument("--legacy-value-ckpt")
    parser.add_argument("--out-dir", type=Path, required=True)
    value = parser.add_mutually_exclusive_group()
    value.add_argument("--value-ckpt", type=Path)
    value.add_argument("--v62-value-ensemble")
    for key in ("policy-ensemble", "policy-weights", "value-weights", "value-mask-modes0", "mulligan-ckpt"):
        parser.add_argument("--v62-" + key)
    parser.add_argument("--v62-aux-autonet-ckpt")
    parser.add_argument("--v62-aux-autonet-alpha", type=float)
    parser.add_argument("--v62-aux-autonet-turn0", action=argparse.BooleanOptionalAction)
    add_autonet_value_args(parser)
    parser.add_argument("--v62-aux-autonet-policy-ckpt")
    parser.add_argument("--v62-aux-autonet-policy-alpha", type=float)
    parser.add_argument("--v62-eot-only-value", action=argparse.BooleanOptionalAction)
    parser.add_argument("--v62-eot-mask-mode0", choices=EOT_MASK_MODES)
    parser.add_argument("--policy-logit-scale", type=float)
    parser.add_argument("--learner-flag", action="append", default=[])
    parser.add_argument("--engine-dll", type=Path)
    parser.add_argument("--opp-ckpt", type=Path)
    parser.add_argument("--opp-preset", choices=("r5-3722", "v7", "v71"), default="r5-3722")
    parser.add_argument("--first", type=int, default=7120000)
    parser.add_argument("--seeds", type=positive, default=153)
    parser.add_argument("--decks-file", default="standard-decks-legend18.json")
    parser.add_argument("--primary-decks", type=primary_filter, default="all")
    parser.add_argument("--cross-decks", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=positive, default=4)
    parser.add_argument("--local-slots", type=positive, default=16)
    parser.add_argument("--shard-seeds", type=positive, default=2)
    parser.add_argument("--server-max-batch", type=positive, default=128)
    parser.add_argument("--server-coalesce-ms", type=float, help="Default: 0 for a single game worker, 0.5 otherwise")
    parser.add_argument("--exact-client-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compact-graphs", action=argparse.BooleanOptionalAction,
                        help="Bound graph retention and share eval2x workspace (on for new runs; inherit on resume)")
    servers = parser.add_mutually_exclusive_group()
    servers.add_argument("--split-model-servers", default="2:2")
    servers.add_argument("--shared-model-servers", type=positive)
    parser.add_argument("--max-shard-errors", type=int, default=0)
    parser.add_argument("--eval2x", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compare-dir", action="append", type=Path, default=[])
    a = parser.parse_args(argv)
    if a.server_coalesce_ms is None:
        # AutoRun.Play blocks on every inference. There is no second producer to wait for at 1:1.
        a.server_coalesce_ms = 0.0 if a.local_slots == a.workers == 1 else 0.5
    if a.legacy_ckpt is not None:
        for key, value in vars(a).items():
            if value is not None and (key.startswith("v62_") or key in ("value_ckpt", "policy_logit_scale")):
                parser.error(f"--{key.replace('_', '-')} cannot be used with --legacy-ckpt")
    elif a.legacy_value_ckpt is not None:
        parser.error("--legacy-value-ckpt requires --legacy-ckpt")
    elif a.shared_model_servers:
        parser.error("--shared-model-servers requires --legacy-ckpt")
    # Apply V62 defaults only after checking for explicitly supplied options.
    for key, default in dict(v62_aux_autonet_alpha=0.5, v62_aux_autonet_turn0=False,
                             v62_aux_autonet_policy_alpha=0.0, v62_eot_only_value=False,
                             v62_eot_mask_mode0="legacy", policy_logit_scale=0.0).items():
        if getattr(a, key) is None:
            setattr(a, key, default)
    if a.opp_preset in FROZEN and a.opp_ckpt is not None:
        parser.error("--opp-ckpt cannot override a pinned ensemble")
    a.engine_dll = a.engine_dll or {"v7": V7_ENGINE, "v71": V71_ENGINE}.get(a.opp_preset, ENGINE)
    b = baseline_for(a.opp_preset) if a.opp_preset in FROZEN else None
    a.opp_ckpt = (resolve_v7_path(b["checkpoints"][b["ckpt"]]["path"])
                  if b else a.opp_ckpt or LEGACY)
    try:
        opponent_flags(a.engine_dll, a.opp_preset)
        merge_learner_flags(a.learner_flag, isolated_engine=is_isolated_engine(a.engine_dll))
        split_servers(a.split_model_servers)
        csv_items(a.legacy_value_ckpt)
        ensemble_weights(csv_items(a.v62_policy_ensemble), a.v62_policy_weights)
        values = csv_items(a.v62_value_ensemble)
        ensemble_weights(values, a.v62_value_weights)
        ensemble_mask_modes(values, a.v62_value_mask_modes0, a.v62_eot_mask_mode0)
        csv_items(a.v62_mulligan_ckpt)
        auxiliary = csv_items(a.v62_aux_autonet_ckpt)
        alpha = autonet_alpha(a.v62_aux_autonet_alpha)
        resolve_autonet_value_routes(a, auxiliary, alpha)
        csv_items(a.v62_aux_autonet_policy_ckpt)
        autonet_alpha(a.v62_aux_autonet_policy_alpha, allow_zero=True)
        if (a.max_shard_errors < 0 or not math.isfinite(a.server_coalesce_ms) or a.server_coalesce_ms < 0
                or not math.isfinite(a.policy_logit_scale)):
            raise ValueError("Invalid error limit, coalesce time or logit scale")
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
    return a


def main():
    evaluate(parse_args())


if __name__ == "__main__":
    main()
