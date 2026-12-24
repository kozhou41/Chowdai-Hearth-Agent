"""Encode a seed-disjoint EOT corpus from raw rollout JSONL files."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

import numpy as np
import torch

from exp.v62.encoder_v2 import V622Encoder, catalog
from exp.v62.eot_mask import EOT_MASK_MODES, _eot_end_index_jsonl, mask_v62_eot_jsonl
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_rl import _merge_oov
from .common import BASE, TOKENIZER, load_pt, sha256, write_json

DEFAULT_INPUTS = [str(BASE / "rl-vqp-statefix-v2/rollout_*/*.jsonl"),
                  str(BASE / "rl-selfsearch-v3/rollout_03/*.jsonl")]
FORBID = "5400000:5402999,5500000:5501999,5700000:5700999,6650000:6699999,7100000:7299999,7360000:7399999,7500000:7999999"
ENCODING = dict(n_card_tokens=1, categorical=True, canonical_hand_slot=False,
                max_refs=192, max_entities=128, max_seq_len=1024)


def paths_for(inputs):
    paths = set()
    for item in inputs:
        for match in glob.glob(str(item), recursive=True):
            p = Path(match)
            paths.update(p.rglob("*.jsonl") if p.is_dir() else [p])
    if not paths:
        raise ValueError("No input JSONL files")
    return sorted(p.resolve() for p in paths)


def validation_seed(seed, frac):
    return zlib.crc32(f"vlab_eot_v1:{seed}".encode()) / 2**32 < frac


def excluded_seeds(paths):
    seeds = set()
    def pt_seeds(data):
        if not isinstance(data, dict):
            raise ValueError("Expected seed metadata dictionary")
        result = set()
        found = False
        for key in ("seed", "seeds", "all_seeds"):
            if key in data:
                values = data[key]
                result.update(map(int, values if hasattr(values, "__iter__") else [values]))
                found = True
        if "rows" in data and isinstance(data["rows"], list) and all(
                isinstance(r, dict) and "Seed" in r for r in data["rows"]):
            result.update(int(r["Seed"]) for r in data["rows"])
            found = True
        for value in data.values():
            if isinstance(value, dict) and any(k in value for k in ("seed", "seeds", "all_seeds", "rows")):
                result.update(pt_seeds(value))
                found = True
        if not found:
            raise ValueError("No seed column found in exclusion .pt")
        return result
    for p in paths:
        if p.suffix == ".pt":
            seeds.update(pt_seeds(load_pt(p)))
        else:
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt", encoding="utf-8-sig") as stream:
                seeds.update(int(json.loads(line)["Seed"]) for line in stream if line.strip())
    return seeds


def _encode_file(job):
    path, tokenizer, mode, max_events, ranges, forbidden = job
    tok = V62Tokenizer.load(tokenizer)
    enc = V622Encoder(tok, max_events=max_events, **ENCODING)
    records, games, burns = [], 0, 0
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            game = json.loads(line)
            games += 1
            seed, winner = int(game["Seed"]), game.get("Winner")
            if winner not in (0, 1, 2) or seed in forbidden or any(lo <= seed <= hi for lo, hi in ranges):
                continue
            for sample in game.get("EotSamples", []):
                seat = sample["Seat"]
                if seat not in (1, 2):
                    raise ValueError(f"Invalid EOT seat: {seat}")
                cursor = sample.get("EventCursor", 0)
                recent = game[f"EventsSeat{seat}"][max(0, cursor - 256):cursor]
                end = _eot_end_index_jsonl(recent)
                burns += int(end is not None and end < len(recent))
                masked_game, masked_sample = mask_v62_eot_jsonl(game, sample, mode=mode)
                step = enc.encode_jsonl_step(masked_game, masked_sample)
                turn = sample.get("Turn", recent[end-1]["Turn"] if end else 0)
                records.append((step, .5 if winner == 0 else float(winner == seat), seed, turn, seat))
    cat = catalog(tok)
    return records, games, burns, {c: i for c, i in cat.ids.items() if i > cat.size}, sha256(path)


def _pack(records, mode, max_events, oov, tokenizer_hash):
    steps = [r[0] for r in records]
    return dict(steps=steps, y=torch.tensor([r[1] for r in records], dtype=torch.float32),
                seeds=torch.tensor([r[2] for r in records], dtype=torch.int32),
                turns=torch.tensor([r[3] for r in records], dtype=torch.int32),
                seats=torch.tensor([r[4] for r in records], dtype=torch.uint8),
                dense128=torch.from_numpy(np.stack([s.numeric["dense"][1][0] for s in steps])
                                          if steps else np.empty((0, 128), dtype=np.float32)),
                mask_mode=mode, max_events=max_events, oov=oov, tokenizer_sha256=tokenizer_hash,
                encoding=ENCODING)


def seed_ranges(spec):
    ranges = [tuple(map(int, r.split(":"))) for r in spec.split(",") if r]
    if any(len(r) != 2 or r[0] > r[1] for r in ranges):
        raise ValueError("Invalid forbidden seed range")
    return ranges


def load_raw_corpus(inputs, tokenizer_path, mask_mode, *, val_frac=.05, max_events=128,
                    workers=10, forbid_seed_ranges=FORBID, forbid_seeds_from=()):
    """Encode and split raw games entirely in memory."""
    if not 0 < val_frac < 1 or min(workers, max_events) < 1 or mask_mode not in EOT_MASK_MODES:
        raise ValueError("Invalid split fraction, workers, max-events or mask mode")
    inputs = tuple(inputs)
    ranges = seed_ranges(forbid_seed_ranges)
    paths = paths_for(inputs)
    forbid_seeds_from = tuple(map(Path, forbid_seeds_from))
    forbidden = excluded_seeds(forbid_seeds_from)
    tok = V62Tokenizer.load(tokenizer_path)
    jobs = [(path, tokenizer_path, mask_mode, max_events, ranges, forbidden) for path in paths]
    train, val, hashes = [], [], {}
    games = burns = 0
    def collect(results):
        nonlocal games, burns
        for path, (rows, count, trailing, oov, digest) in zip(paths, results, strict=True):
            games += count
            burns += trailing
            hashes[str(path)] = digest
            _merge_oov((SimpleNamespace(step=r[0]) for r in rows), oov, tok)
            for r in rows:
                (val if validation_seed(r[2], val_frac) else train).append(r)
            print(f"{path.name}: {len(rows)} EOTs", flush=True)
    if workers == 1:
        collect(map(_encode_file, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            collect(executor.map(_encode_file, jobs))
    cat = catalog(tok)
    oov = {c: i for c, i in cat.ids.items() if i > cat.size}
    digest = sha256(tokenizer_path)
    all_seeds = {r[2] for part in (train, val) for r in part}
    summary = dict(total_games=games, trailing_burn_eots=burns, oov_count=len(oov),
                   seed_min=min(all_seeds, default=None), seed_max=max(all_seeds, default=None),
                   tokenizer_sha256=digest, inputs_sha256=hashes, encoding=ENCODING,
                   config=dict(inputs=list(map(str, inputs)), tokenizer=str(tokenizer_path), mask_mode=mask_mode,
                               val_frac=val_frac, max_events=max_events, workers=workers,
                               forbid_seed_ranges=forbid_seed_ranges),
                   forbid_seeds_from={str(p): sha256(p) for p in forbid_seeds_from})
    for name, rows in (("train", train), ("val", val)):
        summary[f"{name}_eots"] = len(rows)
        summary[f"{name}_seeds"] = len({r[2] for r in rows})
    return (_pack(train, mask_mode, max_events, oov, digest),
            _pack(val, mask_mode, max_events, oov, digest), summary)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", nargs="+", default=DEFAULT_INPUTS)
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    p.add_argument("--mask-mode", choices=EOT_MASK_MODES, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--val-frac", type=float, default=.05)
    p.add_argument("--max-events", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--forbid-seed-ranges", default=FORBID)
    p.add_argument("--forbid-seeds-from", type=Path, nargs="+", default=[])
    p.add_argument("--save-val-only", action="store_true")
    a = p.parse_args(argv)
    try:
        train, val, summary = load_raw_corpus(a.inputs, a.tokenizer, a.mask_mode, val_frac=a.val_frac,
            max_events=a.max_events, workers=a.workers, forbid_seed_ranges=a.forbid_seed_ranges,
            forbid_seeds_from=a.forbid_seeds_from)
    except ValueError as exc:
        p.error(str(exc))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    summary["config"].update(out_dir=str(a.out_dir), save_val_only=a.save_val_only)
    for name, data in (("train", train), ("val", val)):
        if name == "train" and a.save_val_only:
            continue
        out = a.out_dir / f"{name}.pt"
        torch.save(data, out)
        summary[f"{name}_sha256"] = sha256(out)
    write_json(a.out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
