"""Fuse public 256d card text embeddings with our frozen VP3 card reader."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp.v62.encoder_v2 import catalog
from exp.v62.eval_live import ROOT
from exp.v62.goal60_eval import V7_BASELINE, resolve_v7_path, sha256_file
from exp.v62.gpu_server import load_v62


BASE = ROOT / "v82-assets/card_text_emb_256.json"
OUT = BASE.with_name("card_text_emb_fused_512.json")
VP3 = V7_BASELINE["checkpoints"]["base"]
HALF = 256
PAIRS = (("TLC_452t2", "TLC_452t15"), ("CORE_EX1_116", "CS2_023"), ("EX1_116", "CS2_023"),
         ("CS2_034", "CS1h_001"))


@torch.inference_mode()
def reader_vectors(model, tokenizer, batch_size):
    cat = catalog(tokenizer)
    delta = model.card_id_delta
    if model.config.d_model != 384 or not cat.size:
        raise ValueError("Expected a nonempty catalog and a 384-dimensional VP3 reader")
    if delta is not None and delta.num_embeddings < cat.size + 1:
        raise ValueError("Card ID delta is smaller than the tokenizer catalog")
    vectors = []
    for start in range(1, cat.size + 1, batch_size):
        end = min(start + batch_size, cat.size + 1)
        ids, mask = cat.bpe(range(start, end))
        v = model.reader(ids, mask).mean(dim=1)
        if delta is not None:
            v = v + delta.weight[start:end]
        vectors.append(v.float().numpy())
    return list(cat.ids), np.concatenate(vectors)


def project(vectors, dim=HALF):
    centered = np.asarray(vectors, dtype=np.float64)
    if centered.ndim != 2 or min(centered.shape) < dim or not np.isfinite(centered).all():
        raise ValueError("Invalid reader vectors for centered SVD")
    centered = centered - centered.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:dim]
    pivots = np.argmax(np.abs(basis), axis=1)
    signs = np.where(basis[np.arange(dim), pivots] < 0, -1., 1.)
    energy = np.square(s)
    if not energy.sum():
        raise ValueError("VP3 reader vectors have zero variance")
    return (centered @ basis.T) * signs, float(energy[:dim].sum() / energy.sum())


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Embedding is zero or nonfinite")
    return vector / norm


def fuse(base, projected, dim=HALF):
    zero = np.zeros(dim)
    fused = {}
    for card in sorted(base.keys() | projected.keys()):
        scale = np.sqrt(0.5) if card in base and card in projected else 1.
        halves = [unit(np.asarray(src[card], dtype=np.float64)) * scale if card in src else zero
                  for src in (base, projected)]
        if any(h.shape != (dim,) for h in halves):
            raise ValueError(f"Expected {dim}-dimensional embedding halves for {card}")
        fused[card] = np.concatenate(halves).astype(np.float32)
    return fused


def cosine(rows, a, b):
    return float(unit(np.asarray(rows[a])) @ unit(np.asarray(rows[b]))) if a in rows and b in rows else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--vp3-ckpt", type=Path, default=resolve_v7_path(VP3["path"]))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--cpu-threads", type=int, default=2)
    a = p.parse_args(argv)
    if min(a.batch_size, a.cpu_threads) < 1:
        p.error("Batch size and CPU threads must be positive")
    if sha256_file(a.vp3_ckpt) != VP3["sha256"]:
        p.error("--vp3-ckpt must be the frozen VP3 checkpoint from v7_baseline.json")
    if a.out.resolve() in (a.base.resolve(), a.vp3_ckpt.resolve()):
        p.error("--out must not overwrite the base embeddings or the VP3 checkpoint")
    torch.set_num_threads(a.cpu_threads)
    base = json.loads(a.base.read_text(encoding="utf-8-sig"))["embeddings"]
    model, tokenizer = load_v62(a.vp3_ckpt, None)
    cards, vectors = reader_vectors(model.cpu(), tokenizer, a.batch_size)
    reduced, variance = project(vectors)
    fused = fuse(base, dict(zip(cards, reduced)))
    report = dict(count=len(fused), dim=2 * HALF, explained_variance=variance,
                  pair_cosines={f"{x} vs {y}": dict(base=cosine(base, x, y), fused=cosine(fused, x, y))
                                for x, y in PAIRS})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=a.out.parent, delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(dict(model="text-embedding-v4+vp3-svd", **report,
                           embeddings={k: v.tolist() for k, v in fused.items()}), stream,
                      separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        tmp.replace(a.out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    main()
