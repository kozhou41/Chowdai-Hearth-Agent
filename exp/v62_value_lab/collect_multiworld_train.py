"""Collect online paired CRN continuations and encode their EOT soft labels."""

import argparse
from contextlib import ExitStack
import glob
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from exp.v62.encoder_v2 import V622Encoder, catalog
from exp.v62.eot_mask import EOT_MASK_MODES, mask_v62_eot_jsonl
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.eval_live import DOTNET, PYTHON
from exp.v62.goal60_eval import V7_BASELINE, resolve_v7_path
from exp.v62.process_utils import _ready_port, _stop_process
from .build_eot_corpus import ENCODING, FORBID, excluded_seeds, seed_ranges
from .common import TOKENIZER, sha256, write_json

EXP = Path(__file__).resolve().parents[1]
ENGINE = EXP / "bin/Release/net10.0/Experiment.dll"
DEFAULT_R1_CKPT = resolve_v7_path(V7_BASELINE["checkpoints"]["policy_ss4"]["path"])


def input_paths(inputs):
    paths = set()
    for item in inputs:
        for match in glob.glob(str(item), recursive=True):
            path = Path(match)
            if path.is_dir():
                paths.update(path.rglob("*.jsonl"))
                paths.update(path.rglob("*.jsonl.gz"))
            else:
                paths.add(path)
    if not paths:
        raise ValueError("No multiworld inputs")
    return sorted(p.resolve() for p in paths)


def read_rows(paths):
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def world_labels(row, max_worlds):
    """Only paired successful replicates contribute to either side's mean."""
    a, b, seen = [], [], set()
    for world in row["Replicates"]:
        w = world["W"]
        if not isinstance(w, int) or w < 0 or w in seen:
            raise ValueError(f"Invalid or duplicate world index in {row['PairId']}")
        seen.add(w)
        if (max_worlds and w >= max_worlds) or world.get("ErrorA") is not None or world.get("ErrorB") is not None:
            continue
        pa, pb = world["OwnWinA"], world["OwnWinB"]
        if pa not in (0, .5, 1) or pb not in (0, .5, 1):
            raise ValueError(f"Invalid world outcome in {row['PairId']}")
        a.append(pa)
        b.append(pb)
    return (sum(a) / len(a), sum(b) / len(b), len(a)) if a else (0., 0., 0)


def encode_endpoint(enc, row, side, mask_mode):
    seat, events = row["Seat"], row[f"EotEvents{side}"]
    if seat not in (1, 2):
        raise ValueError(f"Invalid EOT seat: {seat}")
    game = {f"EventsSeat{seat}": events}
    sample = dict(Seat=seat, Turn=row["Turn"], EventCursor=len(events), State=row[f"EotState{side}"])
    game, sample = mask_v62_eot_jsonl(game, sample, mode=mask_mode)
    return enc.encode_jsonl_step(game, sample)


def world_outcomes(row, max_worlds):
    return {w["W"]: (w["OwnWinA"], w["OwnWinB"]) for w in row["Replicates"]
            if (not max_worlds or w["W"] < max_worlds) and
            w.get("ErrorA") is None and w.get("ErrorB") is None}


def blend_mw_hindsight_targets(row, blend):
    pa, pb = float(row["MeanWinA"]), float(row["MeanWinB"])
    if blend <= 0:
        return pa, pb, False
    horizons = []
    for suffix in ("2", "3"):
        a, b = row.get(f"MeanHindsight{suffix}A"), row.get(f"MeanHindsight{suffix}B")
        if all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in (a, b)):
            horizons.append((float(a), float(b)))
    if not horizons:
        return pa, pb, False
    ha = sum(x for x, _ in horizons) / len(horizons)
    hb = sum(y for _, y in horizons) / len(horizons)
    return (1 - blend) * pa + blend * ha, (1 - blend) * pb + blend * hb, True


def encode_divergence(enc, row):
    seat, events = row["Seat"], row["DivEvents"]
    step = enc.encode_jsonl_step({f"EventsSeat{seat}": events},
        dict(Seat=seat, Turn=row["Turn"], EventCursor=len(events), State=row["DivState"], Actions=row["DivActions"]))
    ia, ib = row["ActionIdxA"], row["ActionIdxB"]
    n = len(step.action_pos)
    if (n != len(row["DivActions"]) or not isinstance(ia, int) or not isinstance(ib, int)
            or not 0 <= ia < n or not 0 <= ib < n or ia == ib):
        raise ValueError(f"Invalid divergence action indices/count in {row['PairId']}")
    return step


def _pack(a, dual=False):
    minimum = a.min_valid_worlds if a.min_valid_worlds is not None else a.max_worlds or 1
    if min(a.max_pairs, a.max_worlds) < 0 or min(minimum, a.max_events) < 1 or (a.max_worlds and minimum > a.max_worlds):
        raise ValueError("Invalid max-pairs, max-worlds, min-valid-worlds or max-events")
    if not math.isfinite(a.hindsight_blend) or not 0 <= a.hindsight_blend <= 1:
        raise ValueError("--hindsight-blend must be finite and in [0, 1]")
    paths = input_paths(a.inputs)
    ranges = seed_ranges(a.forbid_seed_ranges)
    forbidden = excluded_seeds(a.forbid_seeds_from)
    tok = V62Tokenizer.load(a.tokenizer)
    enc = V622Encoder(tok, max_events=a.max_events, **ENCODING)
    if dual:
        # Independent catalogs keep the legacy value artifact identical to pack.
        pol_tok = V62Tokenizer.load(a.tokenizer)
        pol_enc = V622Encoder(pol_tok, max_events=a.max_events, **ENCODING)
        pol_steps, pol_indices, outcomes = [], [], []
        fields = {"idx_a": "ActionIdxA", "idx_b": "ActionIdxB", "div_step_idx": "DivStepIndex",
                  "pol_top1_idx": "PolicyTop1Idx", "is_greedy_a": "IsGreedyA", "is_greedy_b": "IsGreedyB",
                  "val_a": "ValA", "val_b": "ValB", "pol_logit_a": "PolicyLogitA", "pol_logit_b": "PolicyLogitB"}
        pol_columns = {key: [] for key in fields}
        width = a.max_worlds
    rows = read_rows(paths)
    if a.sort_by_pair_id:
        rows = sorted(rows, key=lambda row: row["PairId"])
    steps_a, steps_b, seeds, turns, strata, pair_ids, pa, pb, counts = ([] for _ in range(9))
    seats, own_turns = [], []
    seen = set()
    blended_pairs = 0
    for row in rows:
        seed, pair_id = int(row["Seed"]), row["PairId"]
        if seed in forbidden or any(lo <= seed <= hi for lo, hi in ranges):
            raise ValueError(f"Forbidden seed {seed} in pair {pair_id}")
        if pair_id in seen:
            raise ValueError(f"Duplicate pair ID: {pair_id}")
        seen.add(pair_id)
        if row.get("AaMismatch"):
            raise ValueError(f"A/A mismatch in pair {pair_id}")
        x, y, n = world_labels(row, a.max_worlds)
        if dual and not a.max_worlds:
            width = max(width, max((w["W"] + 1 for w in row["Replicates"]), default=0))
        if n < minimum:
            continue
        if a.max_pairs and len(pair_ids) >= a.max_pairs:
            continue
        if a.hindsight_blend > 0:
            x, y, used_hindsight = blend_mw_hindsight_targets(row, a.hindsight_blend)
            if used_hindsight:
                blended_pairs += 1
        steps_a.append(encode_endpoint(enc, row, "A", a.mask_mode))
        steps_b.append(encode_endpoint(enc, row, "B", a.mask_mode))
        seeds.append(seed)
        turns.append(row["Turn"])
        seats.append(row["Seat"])
        own_turns.append(row.get("OwnTurn", (int(row["Turn"]) + 1) // 2))
        strata.append(row["Stratum"])
        pair_ids.append(pair_id)
        pa.append(x)
        pb.append(y)
        counts.append(n)
        if dual and row.get("DivValid") and row.get("DivState") is not None and row.get("DivActions"):
            pol_steps.append(encode_divergence(pol_enc, row))
            for key, field in fields.items():
                pol_columns[key].append(row.get(field, False) if key.startswith("is_greedy") else row[field])
            pol_indices.append(len(pair_ids) - 1)
            outcomes.append(world_outcomes(row, a.max_worlds))
    if not pair_ids:
        raise ValueError("No valid pairs satisfy the requested world count")
    cat = catalog(tok)
    data = dict(steps_a=steps_a, steps_b=steps_b, seeds=torch.tensor(seeds, dtype=torch.int32),
                turns=torch.tensor(turns, dtype=torch.int32), strata=strata, pair_ids=pair_ids,
                seats=torch.tensor(seats, dtype=torch.int32), own_turns=torch.tensor(own_turns, dtype=torch.int32),
                p_a=torch.tensor(pa, dtype=torch.float32), p_b=torch.tensor(pb, dtype=torch.float32),
                n_worlds=torch.tensor(counts, dtype=torch.int32),
                weights=torch.tensor(counts if a.weight_mode == "valid_worlds" else [1]*len(counts), dtype=torch.float32),
                mask_mode=a.mask_mode, max_events=a.max_events, encoding=ENCODING,
                tokenizer_sha256=sha256(a.tokenizer), oov={c: i for c, i in cat.ids.items() if i > cat.size})
    if a.hindsight_blend > 0:
        data["hindsight_blend"] = float(a.hindsight_blend)
    value_path = a.out_value_pt if dual else a.out_pt
    value_path.parent.mkdir(parents=True, exist_ok=True)
    if dual:
        if value_path.resolve() == a.out_policy_pt.resolve():
            raise ValueError("Value and policy outputs must be distinct")
        ix = torch.tensor(pol_indices, dtype=torch.long)
        policy = {k: data[k][ix] for k in ("p_a", "p_b", "n_worlds", "weights", "seeds", "turns", "seats", "own_turns")}
        policy.update({k: [data[k][i] for i in pol_indices] for k in ("strata", "pair_ids")})
        for key, values in pol_columns.items():
            dtype = torch.bool if key.startswith("is_greedy") else torch.int64 if key in (
                "idx_a", "idx_b", "div_step_idx", "pol_top1_idx") else torch.float32
            policy[key] = torch.tensor(values, dtype=dtype)
        wa = torch.full((len(pol_steps), width), float("nan"), dtype=torch.float32)
        wb = torch.full_like(wa, float("nan"))
        for i, worlds in enumerate(outcomes):
            for w, (x, y) in worlds.items():
                wa[i, w], wb[i, w] = x, y
        pc = catalog(pol_tok)
        policy.update(steps=pol_steps, world_wins_a=wa, world_wins_b=wb, max_events=a.max_events,
                      encoding=ENCODING, tokenizer_sha256=data["tokenizer_sha256"],
                      oov={c: i for c, i in pc.ids.items() if i > pc.size})
        a.out_policy_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(policy, a.out_policy_pt)
    torch.save(data, value_path)
    summary = dict(pairs=len(pair_ids), seeds=len(set(seeds)), min_valid_worlds=minimum,
                   max_worlds=a.max_worlds, mask_mode=a.mask_mode, out_pt=str(value_path),
                   hindsight_blend=a.hindsight_blend, blended_pairs=blended_pairs)
    if dual:
        summary.update(policy_pairs=len(pol_steps), out_policy_pt=str(a.out_policy_pt))
    print(json.dumps(summary), flush=True)
    return summary


def pack(a):
    return _pack(a)


def pack_dual(a):
    return _pack(a, dual=True)


def collect(a):
    min_own_turn = getattr(a, "min_own_turn", None)
    max_own_turn = getattr(a, "max_own_turn", None)
    turn_late_bias = getattr(a, "turn_late_bias", None)
    if min_own_turn is not None and min_own_turn < 1:
        raise ValueError("min-own-turn must be >= 1")
    if max_own_turn is not None and max_own_turn < 1:
        raise ValueError("max-own-turn must be >= 1")
    if min_own_turn is not None and max_own_turn is not None and max_own_turn < min_own_turn:
        raise ValueError("max-own-turn must be >= min-own-turn")
    if turn_late_bias is not None and (not math.isfinite(turn_late_bias) or turn_late_bias < 0):
        raise ValueError("turn-late-bias must be finite and >= 0")
    out_dir = a.out_dir or (a.out.parent if a.out else None)
    if out_dir is None:
        raise ValueError("Provide --out-dir or --out")
    out_dir = out_dir.resolve()
    output = a.out.resolve() if a.out else out_dir / "pairs.jsonl.gz"
    out_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    if min(a.seeds, a.workers, a.replicates, a.roots_per_game, a.min_turn, a.max_batch) < 1 or a.rollout_k < 2 or min(a.max_pairs, a.min_turn_gap) < 0:
        raise ValueError("Invalid collection counts")
    if any(not math.isfinite(x) or x < 0 for x in (a.cont_temp, a.rollout_temp, a.coalesce_ms)):
        raise ValueError("Invalid sampling temperatures or coalescing time")
    engine = getattr(a, "engine_dll", ENGINE).resolve()
    for path in (engine, a.ckpt):
        if not path.is_file():
            raise FileNotFoundError(path)
    server_cmd = [PYTHON, "-B", EXP / "v62/gpu_server.py", "--port", "0", "--device", a.device,
                  "--v62-ckpt0", a.ckpt.resolve(), "--bf16" if a.bf16 else "--no-bf16",
                  "--max-batch", str(a.max_batch), "--coalesce-ms", str(a.coalesce_ms)]
    if a.tokenizer:
        server_cmd += ["--tokenizer", a.tokenizer.resolve()]
    if a.value_ckpt:
        server_cmd += ["--v62-value-ckpt0", a.value_ckpt.resolve()]
    if getattr(a, "policy_logit_scale0", None) is not None:
        server_cmd += ["--policy-logit-scale0", str(a.policy_logit_scale0)]
    if a.v62_eot_only_value:
        server_cmd.append("--v62-eot-only-value")
    if a.v62_eot_mask_mode0:
        server_cmd += ["--v62-eot-mask-mode0", a.v62_eot_mask_mode0]
    with ExitStack() as stack:
        ports = []
        for i in range(a.local_servers):
            log = out_dir / f"gpu{i}.log"
            with log.open("wb") as stream:
                proc = subprocess.Popen(server_cmd, cwd=EXP, stdout=stream, stderr=subprocess.STDOUT)
            stack.callback(_stop_process, proc)
            ports.append(_ready_port(proc, log))
        model = "|".join(f"gpu:127.0.0.1:{port}/0" for port in ports)
        keys = ("first", "seeds", "workers", "decks", "primary_decks", "replicates", "world_prior", "rollout_k",
                "rollout_temp", "roots_per_game", "min_turn", "min_turn_gap", "max_pairs", "pair_policy", "cont_temp")
        cmd = [DOTNET, engine, "autostone-multiworld-train", f"model={model}", f"out={output}",
               f"aa_check={int(a.aa_check)}"] + [f"{key}={getattr(a, key)}" for key in keys]
        if getattr(a, "hindsight_eval", False):
            cmd.append("hindsight_eval=1")
        if getattr(a, "capture_div", None) is not None:
            cmd.append(f"capture_div={int(a.capture_div)}")
        for key in ("sample_mode", "min_own_turn", "max_own_turn", "turn_late_bias", "replay_mode"):
            val = getattr(a, key, None)
            if val is not None:
                cmd.append(f"{key}={val}")
        log = out_dir / "engine.log"
        with log.open("wb") as stream:
            result = subprocess.run(cmd, cwd=EXP, stdout=stream, stderr=subprocess.STDOUT)
        summary = None
        with log.open(encoding="utf-8-sig", errors="replace") as stream:
            for line in stream:
                if line.startswith("{"):
                    try:
                        candidate = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "pairs" in candidate and "aa_mismatches" in candidate:
                        summary = candidate
        if summary is None:
            raise RuntimeError(f"Collector failed (exit {result.returncode}); inspect {log}")
        summary["output"] = str(output)
        summary["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        write_json(out_dir / "summary.json", summary)
        if result.returncode or (a.aa_check and (summary["aa_mismatches"] or summary["replicate_errors"])):
            raise RuntimeError(f"Multiworld collection failed; inspect {log} and summary.json")
        if not summary["pairs"] or not output.is_file():
            raise RuntimeError(f"Collector produced no pairs; inspect {log}")
        print(json.dumps(summary), flush=True)
        return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--ckpt", type=Path, default=DEFAULT_R1_CKPT)
    c.add_argument("--engine-dll", type=Path, default=ENGINE)
    c.add_argument("--policy-logit-scale0", type=float, default=None)
    c.add_argument("--capture-div", action=argparse.BooleanOptionalAction, default=None)
    c.add_argument("--sample-mode", choices=("scheduled", "legacy"), default=None)
    c.add_argument("--hindsight-eval", action="store_true")
    c.add_argument("--replay-mode", choices=("replan", "strict"), default=None)
    c.add_argument("--min-own-turn", type=int, default=None)
    c.add_argument("--max-own-turn", type=int, default=None)
    c.add_argument("--turn-late-bias", type=float, default=None)
    for name in ("value-ckpt", "tokenizer", "out-dir", "out"):
        c.add_argument("--"+name, type=Path)
    c.add_argument("--device", default="cuda")
    c.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--v62-eot-only-value", action="store_true")
    c.add_argument("--v62-eot-mask-mode0", choices=EOT_MASK_MODES)
    c.add_argument("--local-servers", type=int, choices=(1, 2), default=1)
    c.add_argument("--world-prior", choices=("pool", "list", "none"), default="pool")
    c.add_argument("--pair-policy", choices=("mixed", "top2", "macro_close", "dual"), default="mixed")
    c.add_argument("--decks", default="standard-decks-legend18.json")
    c.add_argument("--primary-decks", default="all")
    c.add_argument("--aa-check", action="store_true")
    for name, default in dict(first=8000000, seeds=100, workers=12, replicates=16, rollout_k=16,
                              rollout_temp=1., roots_per_game=3, min_turn=2, min_turn_gap=2, max_pairs=0,
                              cont_temp=0., max_batch=64, coalesce_ms=1.).items():
        c.add_argument("--"+name.replace("_", "-"), type=type(default), default=default)
    for command in ("pack", "pack-dual"):
        q = sub.add_parser(command)
        q.add_argument("--inputs", nargs="+", required=True)
        if command == "pack-dual":
            q.add_argument("--out-value-pt", type=Path, required=True)
            q.add_argument("--out-policy-pt", type=Path, required=True)
        else:
            q.add_argument("--out-pt", type=Path, required=True)
        q.add_argument("--mask-mode", choices=("legacy", "keep_curr_turn"), default="legacy")
        q.add_argument("--tokenizer", type=Path, default=TOKENIZER)
        q.add_argument("--max-events", type=int, default=128)
        q.add_argument("--max-pairs", type=int, default=0)
        q.add_argument("--max-worlds", type=int, default=0)
        q.add_argument("--min-valid-worlds", type=int, help="Default: max-worlds if nonzero, otherwise 1")
        q.add_argument("--forbid-seed-ranges", default=FORBID)
        q.add_argument("--forbid-seeds-from", type=Path, nargs="+", default=[])
        q.add_argument("--weight-mode", choices=("uniform", "valid_worlds"), default="uniform")
        q.add_argument("--sort-by-pair-id", action="store_true")
        q.add_argument("--hindsight-blend", type=float, default=0.0)
    args = p.parse_args(argv)
    if args.command == "pack" and args.min_valid_worlds is None:
        args.min_valid_worlds = args.max_worlds or 1
    return args


def main(argv=None):
    args = parse_args(argv)
    return {"collect": collect, "pack": pack, "pack-dual": pack_dual}[args.command](args)


if __name__ == "__main__":
    main()
