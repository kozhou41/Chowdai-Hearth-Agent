"""Pack on-policy EOT buffers and optional raw rollouts with a separate holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import torch

from exp.v62.encoder_v2 import catalog
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_rl import _merge_oov
from .build_eot_corpus import ENCODING, _encode_file, _pack, excluded_seeds, paths_for, seed_ranges
from .common import TOKENIZER, load_pt, sha256, write_json


FORBID = "5400000:5400999,5500000:5501999,5700000:5700999,6650000:6699999,7100000:7299999,7360000:7399999,7500000:7999999"
MASK_MODE = "legacy"


def _val_paths(inputs):
    paths = []
    for pattern in inputs:
        literal = Path(pattern)
        matches = ([literal.resolve()] if literal.is_file() else
                   sorted(Path(p).resolve() for p in glob.glob(str(pattern), recursive=True)))
        if not matches or any(not p.is_file() for p in matches):
            raise ValueError(f"No buffer files matching {pattern}")
        paths.extend(matches)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Provide distinct training buffer files")
    return paths


def _metadata(data, kind):
    return (data.get("meta") or {}).get(kind)


def _meta_seeds(data):
    return {int(row["seed"]) for kind in ("eot", "turn0")
            for row in (_metadata(data, kind) or []) if row.get("seed") is not None}


def _excluded_seeds(paths):
    result = set()
    for path in map(Path, paths):
        if path.suffix == ".pt":
            data = load_pt(path)
            if isinstance(data.get("meta"), dict) and any(k in data["meta"] for k in ("eot", "turn0")):
                seeds = _meta_seeds(data)
                if not seeds:
                    raise ValueError(f"No seeds in exclusion buffer: {path}")
                result.update(seeds)
                continue
            del data
        result.update(excluded_seeds([path]))
    return result


def _records(data, tok, path, max_events, missing_seed):
    sampling = data.get("sampling") or {}
    for info in (data, sampling):
        if info.get("mask_mode", MASK_MODE) != MASK_MODE or info.get("max_events", max_events) != max_events:
            raise ValueError(f"{path}: incompatible mask mode or max-events")
    if data.get("encoding", ENCODING) != ENCODING:
        raise ValueError(f"{path}: incompatible encoding")
    rows = data["eot"]
    meta = _metadata(data, "eot")
    if meta is not None and len(meta) != len(rows):
        raise ValueError(f"{path}: EOT metadata length mismatch")
    if data.get("oov"):
        _merge_oov((SimpleNamespace(step=step, trajectory=None) for step, _ in rows), data["oov"], tok)
    records = []
    for i, (step, y) in enumerate(rows):
        info = meta[i] if meta is not None else {}
        seed = info.get("seed")
        y = float(y)
        if not 0 <= y <= 1:
            raise ValueError(f"{path}: invalid EOT label at row {i}")
        records.append((step, y, int(seed) if seed is not None else missing_seed,
                        int(info.get("turn") or 0), int(info.get("seat") or 0)))
    return records


def _weighted_rows(rows, weight):
    # Repeat whole copies, then sample the fractional remainder without replacement.
    copies = int(weight)
    count = int(weight * len(rows)) - copies * len(rows)
    indices = sorted(random.Random(1219).sample(range(len(rows)), count))
    return rows * copies + [rows[i] for i in indices]


def build_corpus(val_bufs, holdout_val_buf, tokenizer_path, *, val_buf_weights=None,
                 extra_raw_jsonl=(), max_events=128, encode_workers=10,
                 forbid_seed_ranges=FORBID, forbid_seeds_from=()):
    if min(max_events, encode_workers) < 1:
        raise ValueError("max-events and encode-workers must be positive")
    paths = _val_paths(val_bufs)
    holdout = Path(holdout_val_buf).resolve(strict=True)
    if any(path == holdout or path.samefile(holdout) for path in paths):
        raise ValueError("Holdout buffer must not be included in training buffers")
    weights = [1.] * len(paths) if val_buf_weights is None else val_buf_weights
    if len(weights) != len(paths) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Provide one finite nonnegative weight per expanded buffer file")
    ranges = seed_ranges(forbid_seed_ranges)
    tok = V62Tokenizer.load(tokenizer_path)
    holdout_data = load_pt(holdout)
    forbidden = _excluded_seeds(forbid_seeds_from) | _meta_seeds(holdout_data)
    val = _records(holdout_data, tok, holdout, max_events, -2)
    del holdout_data

    train, counts = [], {}
    for path, weight in zip(paths, weights):
        data = load_pt(path)
        bad = sorted(s for s in _meta_seeds(data)
                     if s in forbidden or any(lo <= s <= hi for lo, hi in ranges))
        if bad:
            raise ValueError(f"{path}: forbidden training seeds: {bad[:10]}")
        rows = _weighted_rows(_records(data, tok, path, max_events, -1), weight)
        train.extend(rows)
        counts[str(path)] = len(rows)
        del data, rows

    if extra_raw_jsonl:
        raw_paths = paths_for(extra_raw_jsonl)
        jobs = [(path, tokenizer_path, MASK_MODE, max_events, ranges, forbidden) for path in raw_paths]

        def collect(results):
            for path, (rows, _, _, oov, _) in zip(raw_paths, results, strict=True):
                if oov:
                    _merge_oov((SimpleNamespace(step=r[0]) for r in rows), oov, tok)
                train.extend(rows)
                counts[str(path)] = len(rows)

        if encode_workers == 1:
            collect(map(_encode_file, jobs))
        else:
            with ProcessPoolExecutor(max_workers=encode_workers) as pool:
                collect(pool.map(_encode_file, jobs))

    if not train or not val:
        raise ValueError("Training and holdout corpora must both contain EOT rows")
    if {r[2] for r in train} & {r[2] for r in val}:
        raise ValueError("Training and holdout seed overlap")
    cat = catalog(tok)
    oov = {c: i for c, i in cat.ids.items() if i > cat.size}
    digest = sha256(tokenizer_path)
    summary = dict(train_eots=len(train), val_eots=len(val), per_source_counts=counts,
                   oov_count=len(oov))
    return (_pack(train, MASK_MODE, max_events, oov, digest),
            _pack(val, MASK_MODE, max_events, oov, digest), summary)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-bufs", nargs="+", required=True)
    p.add_argument("--val-buf-weights", type=float, nargs="+")
    p.add_argument("--extra-raw-jsonl", nargs="+", default=[])
    p.add_argument("--holdout-val-buf", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    p.add_argument("--max-events", type=int, default=128)
    p.add_argument("--encode-workers", type=int, default=10)
    p.add_argument("--forbid-seed-ranges", default=FORBID)
    p.add_argument("--forbid-seeds-from", type=Path, nargs="+", default=[])
    a = p.parse_args(argv)
    try:
        paths = _val_paths(a.val_bufs)
        inputs = paths + [a.holdout_val_buf, a.tokenizer, *a.forbid_seeds_from]
        if a.extra_raw_jsonl:
            inputs.extend(paths_for(a.extra_raw_jsonl))
        for name in ("train.pt", "val.pt", "summary.json"):
            output = a.out_dir / name
            if any(output.resolve() == path.resolve() or
                   (output.exists() and path.exists() and output.samefile(path)) for path in inputs):
                raise ValueError(f"Output would overwrite input: {output}")
        train, val, summary = build_corpus(paths, a.holdout_val_buf, a.tokenizer,
            val_buf_weights=a.val_buf_weights, extra_raw_jsonl=a.extra_raw_jsonl,
            max_events=a.max_events, encode_workers=a.encode_workers,
            forbid_seed_ranges=a.forbid_seed_ranges, forbid_seeds_from=a.forbid_seeds_from)
    except ValueError as exc:
        p.error(str(exc))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    summary["out_dir"] = str(a.out_dir)
    torch.save(train, a.out_dir / "train.pt")
    torch.save(val, a.out_dir / "val.pt")
    write_json(a.out_dir / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    main()
