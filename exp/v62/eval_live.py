"""Paired v6.2 evaluation and cached pure-policy throughput on the frozen engine."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import socket
from statistics import mean, stdev
import struct
import subprocess as sp
import sys
import tempfile
from threading import Lock
import time
import uuid


EXP = Path(__file__).resolve().parents[1]
ZERO_ENGINE = EXP / "bin/zero-search-check/Experiment.dll"
DEFAULT_DECKS_FILE = "standard-decks-v3722.json"
DEFAULT_PRIMARY_DECKS = "@runs/v98-deckfocus/primary_deck_cthun_druid.txt"
ROOT = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve()
GAP = ROOT / "policy-gap-1215"
LEGACY = ROOT / "checkpoints/r5-3722.pt"
PYTHON = Path(sys.executable)
DOTNET = Path(shutil.which("dotnet") or "dotnet")
PURE = """search_mode=legacy rollout_k=1 two_layer=0 plan_reuse=0 ev_rerank_top=0
ev_rerank_rollout=0 reply_mode=none exact_lethal=0 lethal_k=0 lethal_ms=0
mull_draws=16 include_privileged=0 end_turn_completion=0 deterministic_search=1""".split()
SEARCH_NO_LETHAL = """search_mode=gumbel rollout_k=16 gumbel_m=12 q_agg=world2max
q_norm=minmax ev_rerank_top=6 ev_rerank_rollout=1 ev_worlds=12 eot_eval=neural
exact_lethal=0 lethal_k=0 lethal_ms=0 plan_reuse=1 root_dedupe_pos=1 anti_optimism=1
ev_prior_lambda=0.002 mull_draws=16 include_privileged=0 end_turn_completion=0
deterministic_search=1""".split()
SEARCH_R12 = """search_mode=gumbel rollout_k=16 gumbel_m=12 q_agg=world2max
q_norm=minmax ev_rerank_top=6 ev_rerank_rollout=1 ev_worlds=12 eot_eval=neural
exact_lethal=1 lethal_k=64 lethal_ms=15 plan_reuse=1 root_dedupe_pos=1 anti_optimism=1
ev_prior_lambda=0.002 mull_draws=16 include_privileged=0 end_turn_completion=0
deterministic_search=1""".split()
OPP_PURE = """opp_search_mode=legacy opp_rollout_k=1 opp_two_layer=0 opp_plan_reuse=0
opp_gumbel_m=8 opp_ev_prior_lambda=0
opp_ev_rerank_top=0 opp_ev_rerank_rollout=0 opp_reply_mode=none opp_exact_lethal=0
opp_lethal_k=0 opp_lethal_ms=0 opp_deterministic_search=1""".split()
OPP = """opp_search_mode=gumbel opp_rollout_k=16 opp_gumbel_m=12 opp_q_agg=world2max
opp_q_norm=minmax opp_ev_rerank_top=6 opp_ev_rerank_rollout=1 opp_ev_worlds=12
opp_eot_eval=neural opp_exact_lethal=1 opp_lethal_k=64 opp_lethal_ms=15 opp_plan_reuse=1
opp_root_dedupe_pos=1 opp_anti_optimism=1 opp_ev_prior_lambda=0""".split()
FIELDS = """Seed Seat Primary Opponent Winner Turns TurnsSeat1 TurnsSeat2
MissedFreeDamageSeat1 MissedFreeDamageSeat2""".split()
POLICY = dict(RolloutK=1, GumbelM=8, EvRerankTop=0, EvWorlds=12, SearchMode="legacy",
              ExactLethal=False, LethalK=0, LethalMs=0, PlanReuse=False, afterstate_ev=False,
              EvPriorLambda=0, EvMaxPerRoot=0, EvKeepPolicyTop=False, EvFreshWorlds=False,
              MullTemp=0)
SEARCH = dict(POLICY, RolloutK=16, GumbelM=12, EvRerankTop=6, SearchMode="gumbel",
              ExactLethal=True, LethalK=64, LethalMs=15, PlanReuse=True)


def control_rpc(port, op):
    # Use the server's length-prefixed control protocol without importing torch.
    payload = b"\0" + json.dumps({"op": op}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(struct.pack(">I", len(payload)) + payload)
        with sock.makefile("rb") as stream:
            size, = struct.unpack(">I", stream.read(4))
            reply = stream.read(size)
    if len(reply) != size or reply[:1] != b"\0":
        raise RuntimeError(f"{op} failed: {reply[:200]!r}")
    result = json.loads(reply[1:])
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def resolve_device(spec="auto"):
    if spec == "auto":
        return "mps" if sys.platform == "darwin" else "cuda"
    return spec


@contextmanager
def server(a, index, role=None):
    device = resolve_device(getattr(a, "device", "auto"))
    cmd = [PYTHON, EXP / "v62/gpu_server.py", "--port", "0", "--device", device]
    if role != "opponent":
        cmd.extend(["--v62-ckpt0", a.ckpt])
    if getattr(a, "server_max_batch", 0) > 0:
        cmd.extend(["--max-batch", str(a.server_max_batch)])
    if getattr(a, "server_coalesce_ms", -1.0) >= 0:
        cmd.extend(["--coalesce-ms", str(a.server_coalesce_ms)])
    if device == "cuda":
        cmd.append("--bf16")
    if a.command == "eval-v6":
        if getattr(a, "value_ckpt", None) and role != "opponent":
            cmd.extend(["--v62-value-ckpt0", a.value_ckpt])
        if getattr(a, "use_q_head", False) and role != "opponent":
            cmd.append("--use-q-head0")
        if not getattr(a, "v62_eot_mask", True):
            cmd.append("--no-v62-eot-mask")
        if getattr(a, "v62_eot_only_value", False):
            cmd.append("--v62-eot-only-value")
        for slot in range(2):
            mode = getattr(a, f"v62_eot_mask_mode{slot}", None)
            if mode is not None:
                cmd.extend([f"--v62-eot-mask-mode{slot}", mode])
        scale = getattr(a, "policy_logit_scale", 0.0)
        if role != "opponent" and (a.mode == "search" or scale > 0):
            cmd.extend(["--policy-logit-scale0", str(scale)])
        if role != "learner" and getattr(a, "opp_is_v62", False):
            cmd.extend(["--v62-ckpt1", a.opp_ckpt])
            if getattr(a, "opp_value_ckpt", None):
                cmd.extend(["--v62-value-ckpt1", a.opp_value_ckpt])
            if a.opp_mode == "search" or scale > 0:
                cmd.extend(["--policy-logit-scale1", str(scale)])
        elif role != "learner":
            cmd.extend(["--legacy-ckpt1", a.opp_ckpt])
    log = a.out_dir / f"gpu{index}.log"
    port = None
    with log.open("wb") as output, log.open("rb") as reader:
        proc = sp.Popen(cmd, cwd=EXP, stdout=output, stderr=sp.STDOUT)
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
                if proc.poll() is None:
                    proc.kill()
                proc.wait()


def max_shard_errors(a):
    if a.max_shard_errors is not None:
        if a.max_shard_errors < 0:
            raise ValueError("--max-shard-errors must be nonnegative")
        return a.max_shard_errors
    return 0 if a.decks_file == DEFAULT_DECKS_FILE else 1


ZERO_FLAGS = [f for f in PURE + OPP_PURE
              if not f.startswith(("mull_draws=", "opp_ev_prior_lambda="))] + [
    "zero_search=1", "mull_draws=0", "opp_end_turn_completion=0",
    "afterstate_ev=0", "opp_afterstate_ev=0", "adv_spread_gate=0", "opp_adv_spread_gate=0",
    "ev_prior_lambda=0", "opp_ev_prior_lambda=0"]


# Older engines omitted these fields when the gates were disabled.
GATE_DEFAULTS = dict(AdvSpreadGate=0, PriorTemp=1, SearchRandomProb=0)


def verify_zero(summary, enabled, temp):
    if summary.get("zero_search", False) is not enabled:
        raise ValueError("Rollout zero_search mismatch. Check engine DLL and cache.")
    if not enabled:
        return
    expected = dict(POLICY, MullTemp=temp, **GATE_DEFAULTS)
    if (summary.get("mull_draws") != 0 or summary.get("max_distinct_search_roots") != 0
            or any(summary.get(k, 0) for k in ("gate_triggered", "gate_random_triggered", "afterstate_hits", "afterstate_fallbacks",
                                               "afterstate_ev", "include_privileged"))
            or any({**GATE_DEFAULTS, **summary.get(k, {})} != expected
                   for k in ("learner_cfg", "opp_cfg"))):
        raise ValueError(f"Invalid zero-search rollout: {summary}")


def search_overrides(a):
    return {key: getattr(a, key) for key in ("ev_prior_lambda", "prior_temp")
            if getattr(a, "mode", None) == "search" and getattr(a, key, None) is not None}


def verify(summary, count, arm="P1", *, mode="pure", opp_mode="search", max_errors=0, zero_search=False,
           exact_lethal=False, swap_decks=False, record=True, opp_is_v62=False,
           ev_prior_lambda=None, prior_temp=None):
    if summary.get("swap_decks", False) is not swap_decks or summary.get("record", True) is not record:
        raise ValueError("Rollout swap_decks or record mismatch. Check engine DLL and cache.")
    verify_zero(summary, zero_search, int(arm == "bench-speed"))
    errors = summary["errors"]
    if (not 0 <= errors <= max_errors or summary["games"] + errors != count * 2
            or summary["mull_draws"] != (0 if zero_search else 16)
            or summary.get("gate_random_triggered", 0)
            or (arm == "bench-speed" and any(summary.get(k, {}).get("SearchRandomProb", 0)
                                             for k in ("learner_cfg", "opp_cfg")))):
        raise ValueError(f"Invalid rollout: {summary}")
    if arm != "bench-speed" and not zero_search:
        learner = POLICY if arm == "P1" else dict(SEARCH, EvPriorLambda=.002)
        if mode == "search":
            learner = (dict(SEARCH, EvPriorLambda=.002) if exact_lethal else
                       dict(SEARCH, ExactLethal=False, LethalK=0, LethalMs=0, EvPriorLambda=.002))
            if ev_prior_lambda is not None:
                learner["EvPriorLambda"] = ev_prior_lambda
            if prior_temp is not None:
                learner["PriorTemp"] = prior_temp
        opponent = POLICY if opp_mode == "pure" else SEARCH
        if opp_is_v62 and opp_mode == "search":
            opponent = learner if mode == "search" else dict(SEARCH, EvPriorLambda=.002)
        if ({**GATE_DEFAULTS, **summary["learner_cfg"]} != {**GATE_DEFAULTS, **learner}
                or {**GATE_DEFAULTS, **summary["opp_cfg"]} != {**GATE_DEFAULTS, **opponent}):
            raise ValueError(f"Unexpected {arm} config: {summary}")


def primary_filter(value):
    return "all" if value.strip().lower() in ("", "all") else value


def compact(lines, first, count, require_cthun=True, max_errors=0, *, swapped=False, key_swap=False):
    games = {}
    suffix = (int(swapped),) if key_swap else ()
    for line in lines:
        raw = json.loads(line)
        row = {field: raw[field] for field in FIELDS}
        key = (row["Seed"], row["Seat"]) + suffix
        if key_swap:
            if raw.get("Swap", int(swapped)) != int(swapped):
                raise ValueError(f"Invalid swap for {key}")
            row["Swap"] = int(swapped)
        if (key in games or not row["Primary"] or not row["Opponent"]
                or (require_cthun and row["Opponent" if swapped else "Primary"] != "克苏恩德")
                or row["Winner"] not in (0, 1, 2)
                or any(type(row[f]) is not int for f in FIELDS if f not in ("Primary", "Opponent"))):
            raise ValueError(f"Invalid game {key}")
        games[key] = row
    expected = {(s, i) + suffix for s in range(first, first + count) for i in (1, 2)}
    if not games.keys() <= expected or len(expected) - len(games) > max_errors:
        raise ValueError(f"Incomplete shard at {first}")
    return games


def rollout(a, port, first, count, max_errors=0, *, swap_decks=False, record=True):
    engine_dll = a.engine_dll or (GAP / "engine/Experiment.dll")
    bench = a.command == "bench-speed"
    gpu = f"gpu:127.0.0.1:{port}"
    decks = GAP / "mirror.json" if bench or a.decks == "mirror" else resolve_decks_file(a.decks_file)
    exact_lethal = bool(getattr(a, "exact_lethal", False))
    opp_is_v62 = bool(getattr(a, "opp_is_v62", False))
    flags = (ZERO_FLAGS if a.zero_search else PURE if bench or a.mode == "pure"
             else SEARCH_R12 if exact_lethal else SEARCH_NO_LETHAL)
    overrides = search_overrides(a)
    if overrides:
        flags = [f for f in flags if f.partition("=")[0] not in overrides]
        flags.extend(f"{k}={v}" for k, v in overrides.items())
    with tempfile.TemporaryDirectory(dir=a.out_dir) as tmp:
        out = Path(tmp) / "games.rollout.jsonl"
        cmd = [DOTNET, engine_dll, "autostone-rollout",
               f"first={first}", f"seeds={count}", f"workers={a.workers}", f"decks={decks}",
               *([] if a.primary_decks == "all" else [f"primary_decks={a.primary_decks}"]),
               f"model={gpu}/0", "opp_model=self" if bench else f"opp_model={gpu}/1",
               f"out={out}", f"temp={int(bench)}", *flags]
        if swap_decks:
            cmd.append("swap_decks=1")
        if not record:
            cmd.append("record=0")
        if not bench and not a.zero_search:
            if opp_is_v62 and a.opp_mode == "search":
                search = flags if a.mode == "search" else SEARCH_R12
                cmd.extend("opp_" + flag for flag in search
                           if not flag.startswith(("mull_draws=", "include_privileged=")))
            else:
                cmd.extend(OPP_PURE if a.opp_mode == "pure" else OPP)
        start = time.perf_counter()
        run = sp.run(cmd, cwd=EXP, capture_output=True, env=dict(os.environ, DOTNET_gcServer="0"))
        wall = time.perf_counter() - start
        lines = [line for line in run.stdout.splitlines() if line.lstrip().startswith(b"{")]
        if run.returncode or not lines:
            raise RuntimeError((run.stdout + run.stderr)[-2000:].decode(errors="replace"))
        summary = json.loads(lines[-1])
        if bench:
            verify(summary, count, "bench-speed", zero_search=a.zero_search, swap_decks=swap_decks, record=record)
        else:
            verify(summary, count, mode=a.mode, opp_mode=a.opp_mode, max_errors=max_errors,
                   zero_search=a.zero_search, exact_lethal=exact_lethal, swap_decks=swap_decks,
                   record=record, opp_is_v62=opp_is_v62, **overrides)
        games = {}
        if not bench:
            with out.open(encoding="utf-8-sig") as stream:
                games = compact(stream, first, count, require_cthun=a.primary_decks == DEFAULT_PRIMARY_DECKS,
                                max_errors=max_errors, swapped=swap_decks,
                                key_swap=bool(getattr(a, "cross_decks", False)))
        return summary, wall, games


def save(path, data):
    tmp = path.with_name(path.name + uuid.uuid4().hex)
    tmp.write_text(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)


def resolve_decks_file(value: str) -> str:
    path = Path(value)
    if (EXP / value).is_file() or path.is_absolute():
        return value
    return str(path.resolve()) if path.is_file() else value


def archive(arm, first, count):
    games = {}
    for seed in range(first - first % 25, first + count, 25):
        base = GAP / arm / str(seed)
        meta = json.loads(base.with_suffix(".json").read_bytes())
        blob = base.with_suffix(".jsonl").read_bytes()
        if (meta["arm"] != arm or meta["first"] != seed
                or hashlib.sha256(blob).hexdigest() != meta["sha256"]):
            raise ValueError(f"Invalid archive {base}")
        verify(meta["rollout_summary"], 25, arm)
        games.update(compact(blob.splitlines(), seed, 25))
    return {k: v for k, v in games.items() if first <= k[0] < first + count}


def score(row):
    return .5 if row["Winner"] == 0 else float(row["Winner"] == row["Seat"])


def stats(games, errors=0):
    rows = list(games.values())

    def mfd(opponent):
        def total(field):
            return sum(r[field + str(3 - r["Seat"] if opponent else r["Seat"])] for r in rows)
        turns = total("TurnsSeat")
        return 100 * total("MissedFreeDamageSeat") / turns if turns else None

    return dict(games=len(rows), overall=mean(map(score, rows)),
                S1=mean(score(r) for r in rows if r["Seat"] == 1),
                S2=mean(score(r) for r in rows if r["Seat"] == 2),
                draws=sum(r["Winner"] == 0 for r in rows), avg_turns=mean(r["Turns"] for r in rows),
                learner_MFD_pct=mfd(False), opp_MFD_pct=mfd(True), errors=errors)


def exact_sign_p(x, y):
    n = x + y
    return min(1., 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / (1 << n))


def cross_pair_stats(games):
    gains = losses = ties = 0
    clusters = []
    for seed in sorted({key[0] for key in games}):
        scores = []
        for seat in (1, 2):
            left = games.get((seed, seat, 0))
            right = games.get((seed, 3 - seat, 1))
            if left is None or right is None:
                continue
            total = score(left) + score(right)
            gains += total > 1
            losses += total < 1
            ties += total == 1
            scores.append(total)
        if len(scores) == 2:
            clusters.append(sum(scores) / 4)
    ci = None
    if clusters:
        center = mean(clusters)
        radius = 1.96 * stdev(clusters) / math.sqrt(len(clusters)) if len(clusters) > 1 else 0.
        ci = [max(0., center - radius), min(1., center + radius)]
    return dict(complete_seeds=len(clusters), mirror_pairs=gains + losses + ties,
                mirror_gains=gains, mirror_losses=losses, mirror_ties=ties,
                ci95=ci, mcnemar_p=exact_sign_p(gains, losses))


def paired(games, baseline):
    if games.keys() != baseline.keys() or any(
            r["Opponent"] != baseline[k]["Opponent"] for k, r in games.items()):
        raise ValueError("Seed, seat or opponent mismatch")
    diff = {k: score(r) - score(baseline[k]) for k, r in games.items()}
    clusters = [50 * (v + diff[s, 2]) for (s, seat), v in diff.items() if seat == 1]
    delta = mean(clusters)
    ci = None
    if len(clusters) > 1:
        radius = 1.96 * stdev(clusters) / math.sqrt(len(clusters))
        ci = [max(-100, delta - radius), min(100, delta + radius)]
    x = sum(v > 0 for v in diff.values())
    y = sum(v < 0 for v in diff.values())
    p = exact_sign_p(x, y)
    a, b = (mean(map(score, g.values())) for g in (games, baseline))
    elo = 400 * math.log10(a * (1 - b) / (b * (1 - a))) if 0 < a < 1 and 0 < b < 1 else None
    return dict(delta_pp=delta, ci95_pp=ci, gains=x, losses=y, mcnemar_p=p,
                S1_pp=100 * mean(v for (_, i), v in diff.items() if i == 1),
                S2_pp=100 * mean(v for (_, i), v in diff.items() if i == 2), implied_elo=elo)


def report(result):
    s = result["stats"]
    def fmt(value):
        return "NA" if value is None else f"{value:.2f}"

    learner = ("K16 M12（精确斩杀）" if result.get("exact_lethal") else "K16 M12（无斩杀搜索）") if result.get("mode") == "search" else "纯策略"
    opponent = Path(result.get("opp_ckpt", LEGACY)).parent.name
    strategy = "纯策略" if result.get("opp_mode") == "pure" else "K16 M12"
    mirror = "（镜像）" if result.get("decks") == "mirror" else ""
    primary = result.get("primary_decks", DEFAULT_PRIMARY_DECKS)
    primary = {DEFAULT_PRIMARY_DECKS: "克苏恩德", "all": "全部牌组"}.get(primary, primary)
    lines = [f"# v6.2 {learner}对阵 {opponent} {strategy}{mirror}（主牌组：{primary}）", "", result["ckpt"], "",
             f"{s['games']} 局，胜率 {s['overall']:.2%}（平局计半胜），先手 {s['S1']:.2%}，"
             f"后手 {s['S2']:.2%}，平局 {s['draws']}，平均 {s['avg_turns']:.2f} 回合。",
             f"我方 / 对手 MFD：{fmt(s['learner_MFD_pct'])}% / {fmt(s['opp_MFD_pct'])}%。"
             f"错误 {s['errors']}，耗时 {s['wall_s']:.1f} 秒，{s['games_per_hr']:.1f} 局/小时。"]
    if result.get("value_ckpt"):
        lines.append(f"我方价值模型：{result['value_ckpt']}")
    if result.get("opp_value_ckpt"):
        lines.append(f"对手价值模型：{result['opp_value_ckpt']}")
    if result.get("v62_eot_only_value"):
        lines.append("v62_eot_only_value=True")
    if not result.get("v62_eot_mask", True):
        lines.append("v62_eot_mask=False")
    for slot in range(2):
        key = f"v62_eot_mask_mode{slot}"
        if result.get(key) is not None:
            lines.append(f"{key}={result[key]}")
    if result.get("mode") == "search":
        lines.extend(f"{k}={result[k]}" for k in ("ev_prior_lambda", "prior_temp") if result.get(k) is not None)
    if result.get("cross_decks"):
        d = result["cross_stats"]
        bounds = ", ".join(f"{v:.2%}" for v in d["ci95"]) if d["ci95"] else "NA"
        lines.extend(["", f"每种子 4 局交叉换牌，严格镜像增/减/平 "
                      f"{d['mirror_gains']}/{d['mirror_losses']}/{d['mirror_ties']}，"
                      f"按 {d['complete_seeds']} 个完整种子聚类 95% CI：{bounds}，"
                      f"精确 McNemar p={d['mcnemar_p']:.4g}。"])
    if result.get("zero_search"):
        lines.extend(["", "双方换牌和出牌均为零搜索。此标记仅描述本次对局，不涉及权重来源。"])
    if result["paired"]:
        lines.extend(["",
             "|R12 基线|胜率|差值 (pp)|按种子聚类 95% CI (pp)|增/减|精确 McNemar p|先手/后手 (pp)|Elo 差|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, d in result["paired"].items():
        label = "P1 纯策略" if arm == "P1" else "P0 K16 M12"
        bounds = ", ".join(map(fmt, d["ci95_pp"])) if d["ci95_pp"] else "NA"
        lines.append(f"|{label}|{result['baselines'][arm]['overall']:.2%}|{d['delta_pp']:+.2f}|"
                     f"{bounds}|{d['gains']}/{d['losses']}|{d['mcnemar_p']:.4g}|"
                     f"{d['S1_pp']:+.2f}/{d['S2_pp']:+.2f}|{fmt(d['implied_elo'])}|")
    return "\n".join(lines) + "\n"


def evaluate(a):
    max_errors = max_shard_errors(a)
    end = a.first + a.seeds
    require_cthun = a.primary_decks == DEFAULT_PRIMARY_DECKS
    if a.opp_ckpt.resolve() == LEGACY.resolve():
        a.opp_ckpt = LEGACY
    use_q_head = bool(getattr(a, "use_q_head", False))
    cross_decks = bool(getattr(a, "cross_decks", False))
    opp_is_v62 = bool(getattr(a, "opp_is_v62", False))
    standard = (not cross_decks and not opp_is_v62 and not use_q_head
                and require_cthun and a.opp_ckpt == LEGACY and a.opp_mode == "search"
                and a.decks == "standard" and a.decks_file == DEFAULT_DECKS_FILE)
    default_engine = GAP / "engine/Experiment.dll"
    custom_engine = a.engine_dll is not None and (
        not default_engine.exists() or a.engine_dll.resolve() != default_engine.resolve())
    if custom_engine:
        standard = False
    refs = {}
    if standard and 6650000 <= a.first and end <= 6650200:
        refs = {arm: archive(arm, a.first, a.seeds) for arm in ("P1", "P0")}
        max_errors = 0
    # Original shards have no matchup metadata and imply the default settings.
    exact_lethal = bool(getattr(a, "exact_lethal", False))
    shard_seeds = int(getattr(a, "shard_seeds", 25))
    defaults = dict(zero_search=False, mode="pure", exact_lethal=False, opp_ckpt=str(LEGACY), opp_mode="search", decks="standard",
                    decks_file=DEFAULT_DECKS_FILE, primary_decks=DEFAULT_PRIMARY_DECKS, engine_dll=None,
                    use_q_head=False, cross_decks=False, opp_is_v62=False,
                    value_ckpt=None, value_ckpt_sha256=None, ev_prior_lambda=None, prior_temp=None,
                    opp_value_ckpt=None, opp_value_ckpt_sha256=None,
                    v62_eot_mask=True, v62_eot_only_value=False,
                    v62_eot_mask_mode0=None, v62_eot_mask_mode1=None)
    value_ckpt = getattr(a, "value_ckpt", None)
    opp_value_ckpt = getattr(a, "opp_value_ckpt", None)
    overrides = search_overrides(a)
    matchup = dict(zero_search=a.zero_search, mode=a.mode, exact_lethal=exact_lethal, opp_ckpt=str(a.opp_ckpt), opp_mode=a.opp_mode, decks=a.decks,
                   decks_file=a.decks_file, primary_decks=a.primary_decks,
                   cross_decks=cross_decks, opp_is_v62=opp_is_v62,
                   value_ckpt=str(value_ckpt) if value_ckpt else None,
                   value_ckpt_sha256=hashlib.sha256(value_ckpt.read_bytes()).hexdigest() if value_ckpt else None,
                   opp_value_ckpt=str(opp_value_ckpt) if opp_value_ckpt else None,
                   opp_value_ckpt_sha256=hashlib.sha256(opp_value_ckpt.read_bytes()).hexdigest() if opp_value_ckpt else None,
                   ev_prior_lambda=overrides.get("ev_prior_lambda"), prior_temp=overrides.get("prior_temp"),
                   engine_dll=str(a.engine_dll) if custom_engine else None, use_q_head=use_q_head,
                   v62_eot_mask=getattr(a, "v62_eot_mask", True),
                   v62_eot_only_value=getattr(a, "v62_eot_only_value", False),
                   v62_eot_mask_mode0=getattr(a, "v62_eot_mask_mode0", None),
                   v62_eot_mask_mode1=getattr(a, "v62_eot_mask_mode1", None))
    folder = a.out_dir / "shards"
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256(a.ckpt.read_bytes()).hexdigest()
    jobs = [(s, min(shard_seeds, end - s)) for s in range(a.first, end, shard_seeds)]
    if cross_decks:
        jobs = [(s, count, swap) for s, count in jobs for swap in (False, True)]

    def shard(job, port=None):
        first, count = job[:2]
        swap = job[2] if cross_decks else False
        path = folder / (f"{first}_s{int(swap)}.json" if cross_decks else f"{first}.json")
        options = dict(swap_decks=swap, record=not cross_decks)
        if port is not None:
            start = time.time()
            summary, _, games = rollout(a, port, first, count, max_errors=max_errors, **options)
            for ref in refs.values():
                paired(games, {k: ref[k] for k in games})
            blob = json.dumps(list(games.values()), ensure_ascii=False).encode()
            save(path, dict(ckpt_sha256=digest, start=start, end=time.time(),
                            rollout_summary=summary, sha256=hashlib.sha256(blob).hexdigest(),
                            rows=list(games.values()), **matchup, **(options if cross_decks else {})))
        meta = json.loads(path.read_bytes())
        if meta["ckpt_sha256"] != digest:
            raise ValueError(f"Different checkpoint in {path}. Use a separate output directory.")
        if any(meta.get(k, defaults[k]) != value for k, value in matchup.items()):
            raise ValueError(f"Different matchup in {path}. Use a separate output directory.")
        if cross_decks and any(meta.get(k) is not v for k, v in options.items()):
            raise ValueError(f"Different swap_decks or record in {path}")
        verify(meta["rollout_summary"], count, mode=a.mode, opp_mode=a.opp_mode, max_errors=max_errors,
               zero_search=a.zero_search, exact_lethal=exact_lethal, opp_is_v62=opp_is_v62, **overrides, **options)
        blob = json.dumps(meta["rows"], ensure_ascii=False).encode()
        if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise ValueError(f"Corrupt shard {path}")
        return compact(map(json.dumps, meta["rows"]), first, count, require_cthun=require_cthun,
                       max_errors=max_errors, swapped=swap, key_swap=cross_decks), meta

    done, pending = [], []
    for job in jobs:
        try:
            done.append(shard(job))
        except (FileNotFoundError, json.JSONDecodeError):
            pending.append(job)
    if pending:
        with ExitStack() as stack:
            if getattr(a, "split_model_servers", None):
                learners, opponents = a.split_model_servers
                lports = [stack.enter_context(server(a, f"learner{i}", "learner")) for i in range(learners)]
                oports = [stack.enter_context(server(a, f"opponent{i}", "opponent")) for i in range(opponents)]
                active = {port: 0 for port in lports + oports}
                lock = Lock()
                sequence = 0

                def run_split(job):
                    nonlocal sequence
                    count = job[1]
                    with lock:
                        # Rotate ties so each process sees both deck-swap directions.
                        offset = sequence + sequence // 2
                        sequence += 1
                        chosen = tuple(min(ports, key=lambda port: (active[port],
                                            (ports.index(port)-offset) % len(ports)))
                                       for ports in (lports, oports))
                        for port in chosen:
                            active[port] += count
                    try:
                        return shard(job, chosen)
                    finally:
                        with lock:
                            for port in chosen:
                                active[port] -= count
            else:
                ports = [stack.enter_context(server(a, i)) for i in range(a.local_servers)]
            with ThreadPoolExecutor(max_workers=a.local_slots) as pool:
                if getattr(a, "split_model_servers", None):
                    futures = [pool.submit(run_split, job) for job in pending]
                else:
                    futures = [pool.submit(shard, job, ports[i % len(ports)]) for i, job in enumerate(pending)]
                done.extend(f.result() for f in futures)
    games = {k: r for rows, _ in done for k, r in rows.items()}
    total_errors = sum(int(m["rollout_summary"].get("errors", 0)) for _, m in done)
    # Union of active intervals excludes downtime between resumed runs.
    wall = last = 0
    for start, stop in sorted((m["start"], m["end"]) for _, m in done):
        wall += max(0, stop - max(last, start))
        last = max(last, stop)
    result = dict(ckpt=str(a.ckpt), ckpt_sha256=digest, first=a.first, seeds=a.seeds,
                  stats=dict(stats(games, errors=total_errors), wall_s=wall, games_per_hr=len(games) * 3600 / wall),
                  baselines={k: stats(v) for k, v in refs.items()},
                  paired={k: paired(games, v) for k, v in refs.items()}, **matchup)
    if cross_decks:
        result["cross_stats"] = cross_pair_stats(games)
    save(a.out_dir / "summary.json", result)
    save(a.out_dir / "REPORT.md", report(result))


def benchmark(a):
    with server(a, 0) as port:
        rollout(a, port, a.first - 1, 1)
        s, wall, _ = rollout(a, port, a.first, a.seeds)
        result = dict(ckpt=str(a.ckpt), first=a.first, seeds=a.seeds, workers=a.workers,
                      games=s["games"], steps=s["steps"], errors=s["errors"], wall_s=wall,
                      games_per_hr=s["games"] * 3600 / wall, steps_per_sec=s["steps"] / wall,
                      server_stats=control_rpc(port, "stats"))
        result["zero_search"] = a.zero_search
        save(a.out_dir / "speed.json", result)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def split_servers(value):
    try:
        a, b = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected LEARNERS:OPPONENTS") from exc
    if a < 1 or b < 1:
        raise argparse.ArgumentTypeError("both server counts must be positive")
    return a, b


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, first, seeds, workers in [("eval-v6", 6650000, 200, 4), ("bench-speed", 6652000, 96, 24)]:
        sub = commands.add_parser(name, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        sub.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
        sub.add_argument("--ckpt", type=Path, required=True, help="v6.2 checkpoint (.pt)")
        sub.add_argument("--out-dir", type=Path, required=True, help="output directory")
        sub.add_argument("--engine-dll", type=Path, default=None)
        sub.add_argument("--zero-search", action="store_true", help="Direct play only, independent of checkpoint origin")
        sub.add_argument("--first", type=int, default=first, help="first measured seed")
        sub.add_argument("--seeds", type=positive, default=seeds, help="paired seeds")
        sub.add_argument("--workers", type=positive, default=workers, help="workers per engine")
        sub.add_argument("--server-max-batch", type=int, default=0)
        sub.add_argument("--server-coalesce-ms", type=float, default=-1.0)
        sub.add_argument("--decks-file", type=str, default=DEFAULT_DECKS_FILE)
        sub.add_argument("--primary-decks", type=primary_filter, default=DEFAULT_PRIMARY_DECKS,
                         help="primary deck filter, or all to omit the filter")
        if name == "eval-v6":
            sub.add_argument("--value-ckpt", type=Path)
            sub.add_argument("--opp-value-ckpt", type=Path, default=None)
            sub.add_argument("--ev-prior-lambda", type=float)
            sub.add_argument("--prior-temp", type=float)
            sub.add_argument("--cross-decks", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--opp-is-v62", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--use-q-head", action=argparse.BooleanOptionalAction, default=False)
            sub.add_argument("--v62-eot-mask", action=argparse.BooleanOptionalAction, default=True)
            sub.add_argument("--v62-eot-only-value", action=argparse.BooleanOptionalAction, default=False)
            for slot in range(2):
                sub.add_argument(f"--v62-eot-mask-mode{slot}", choices=("legacy", "keep_curr_turn", "none"))
            sub.add_argument("--policy-logit-scale", type=float, default=0.0,
                             help="Multiply v6.2 policy logits (0=auto: 30x for dueling_advantage in search)")
            sub.add_argument("--exact-lethal", action=argparse.BooleanOptionalAction, default=False,
                             help="Enable exact_lethal=1 lethal_k=64 lethal_ms=15 in --mode search (matches R12)")
            sub.add_argument("--shard-seeds", type=positive, default=25, help="Paired seeds per shard")
            sub.add_argument("--max-shard-errors", type=int, default=None)
            sub.add_argument("--mode", choices=["pure", "search"], default="pure")
            sub.add_argument("--opp-ckpt", type=Path, default=LEGACY)
            sub.add_argument("--opp-mode", choices=["search", "pure"])
            sub.add_argument("--decks", choices=["standard", "mirror"], default="standard")
            sub.add_argument("--local-servers", type=positive, default=2, help="GPU servers")
            sub.add_argument("--local-slots", type=positive, default=8, help="concurrent shards")
            sub.add_argument("--split-model-servers", type=split_servers,
                             help="separate learner/opponent GPU processes, e.g. 2:1")
    a = parser.parse_args(argv)
    if getattr(a, "opp_value_ckpt", None) and not a.opp_is_v62:
        parser.error("--opp-value-ckpt requires --opp-is-v62")
    if a.zero_search:
        if getattr(a, "mode", "pure") != "pure" or getattr(a, "opp_mode", None) == "search":
            parser.error("--zero-search requires pure play on both sides")
        a.mode = a.opp_mode = "pure"
        a.engine_dll = a.engine_dll or ZERO_ENGINE
    elif a.command == "eval-v6":
        a.opp_mode = a.opp_mode or "search"
    if a.engine_dll:
        a.engine_dll = a.engine_dll.resolve()
    return a


def main():
    a = parse_args()
    if a.command == "eval-v6" and a.opp_ckpt != LEGACY:
        a.opp_ckpt = a.opp_ckpt.resolve()
    a.ckpt = a.ckpt.resolve(strict=True)
    if getattr(a, "value_ckpt", None):
        a.value_ckpt = a.value_ckpt.resolve(strict=True)
    if getattr(a, "opp_value_ckpt", None):
        a.opp_value_ckpt = a.opp_value_ckpt.resolve(strict=True)
    a.out_dir = a.out_dir.resolve()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "speed.json"):
        path = a.out_dir / name
        if path.exists() and json.loads(path.read_bytes()).get("zero_search", False) is not a.zero_search:
            raise ValueError("Different zero_search mode. Use a separate output directory.")
    (evaluate if a.command == "eval-v6" else benchmark)(a)


if __name__ == "__main__":
    main()
