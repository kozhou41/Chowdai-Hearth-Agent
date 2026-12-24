"""Train paired EOT values: python -m exp.v62.train_cf_v1."""
import argparse
import gzip
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from exp.v62.encoder_v2 import CompactStep, V622Encoder, collate_steps_v2
from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.sibling_fork import masked_step


class Pair(NamedTuple):
    seed: int
    steps: tuple[CompactStep, CompactStep]
    labels: tuple[float, float]
    ev: tuple[float | None, float | None]


def seed_split(seed):
    digest = hashlib.sha256(str(seed).encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if u < .67 else "val" if u < .835 else "test"


def load_pairs(paths, encoder):
    splits = {k: [] for k in ("train", "val", "test")}
    counts = dict(total=0, usable=0, replanned=0, random_path=0, discordant=0)
    for path in paths:
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as f:
            for r in map(json.loads, f):
                counts["total"] += 1
                if r.get("Error") is not None or not all(
                    r.get("HasEot"+k) and r.get("OwnWin"+k) is not None
                    and (not r.get("DivergedDuringForce"+k) or r.get("Replanned"+k))
                    for k in "AB"
                ):
                    continue
                seed = int(r["Seed"])
                pair = Pair(seed, tuple(masked_step(encoder, r["Eot"+k]) for k in "AB"),
                            tuple(float(r["OwnWin"+k]) for k in "AB"),
                            (r.get("EvProbA"), r.get("EvProbB")))
                splits[seed_split(seed)].append(pair)
                counts["usable"] += 1
                counts["replanned"] += any(r.get("Replanned"+k) for k in "AB")
                counts["random_path"] += any(r.get("IsRandom"+k) for k in "AB")
                counts["discordant"] += pair.labels[0] != pair.labels[1]
    print(json.dumps(counts), flush=True)
    return splits, counts


def losses(v, z, mode="both"):
    outcome = F.binary_cross_entropy_with_logits(v, z)
    contrast = (v.sigmoid().diff(dim=1) - z.diff(dim=1)).square().mean()
    return outcome, contrast if mode == "both" else outcome.new_zeros(())


def utility_ci(seeds, gains):
    gains = np.asarray(gains, dtype=float)
    mean = float(gains.mean())
    # Cluster sandwich variance of the pair-weighted mean, with G/(G-1) correction.
    _, ids = np.unique(seeds, return_inverse=True)
    scores = np.bincount(ids, weights=gains - mean)
    g = len(scores)
    if g < 2:
        return mean, None
    half = 1.96 * (g / (g - 1) * float(scores @ scores))**.5 / len(gains)
    return mean, [mean - half, mean + half]


def metrics(rows, v, z):
    outcome, contrast = losses(v, z)
    dp = v.sigmoid().diff(dim=1).flatten()
    dz = z.diff(dim=1).flatten()
    disc = dz != 0
    acc = (dp[disc] * dz[disc] > 0).float()
    u, ci = utility_ci([r.seed for r in rows], ((dp > 0) * dz).numpy())
    ev = [(b > a) * (r.labels[1] - r.labels[0]) for r in rows
          for a, b in [r.ev] if a is not None and b is not None]
    return dict(outcome_bce=outcome.item(), contrast_mse=contrast.item(),
                disc_acc=acc.mean().item() if len(acc) else None, U=u, U_ci95=ci,
                ev_U=sum(ev)/len(ev) if ev else None)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--pair-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--trainable", choices=["last4", "value_head", "all_game"], default="last4")
    p.add_argument("--loss", choices=["both", "bce"], default="both")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    for name, default in (("max-events", 128), ("lr", 1e-5), ("epochs", 3),
                          ("batch-size", 64), ("seed", 1219)):
        p.add_argument("--"+name, type=type(default), default=default)
    a = p.parse_args(argv)
    if a.batch_size < 1 or a.epochs < 0 or a.max_events < 1:
        p.error("Invalid batch size, epoch count or event limit")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    if not isinstance(model, V622Model):
        raise TypeError("Expected V622Model")
    c = replace(model.config, max_events=a.max_events)
    enc = V622Encoder(tok, c.n_card_tokens, c.max_events, c.max_refs, c.max_entities,
                      c.max_seq_len, c.categorical, c.canonical_hand_slot, comp_role_vocab=c.comp_role_vocab)
    splits, counts = load_pairs(a.pair_jsonl, enc)
    if not all(splits.values()):
        p.error("Need usable physical seeds in each hash split: train, val and test")
    model.to(a.device).requires_grad_(a.trainable == "all_game")
    model.reader.requires_grad_(False)
    model.value_head.requires_grad_(True)
    if a.trainable == "last4":
        model.game_blocks[-4:].requires_grad_(True)
        model.norm.requires_grad_(True)
    model.build_card_cache(tok, allow_train=True)
    opt = torch.optim.Adam((v for v in model.parameters() if v.requires_grad), lr=a.lr)

    def batches(rows):
        for i in range(0, len(rows), a.batch_size):
            yield rows[i:i+a.batch_size]

    def forward(rows):
        steps = [s for r in rows for s in r.steps]
        batch = collate_steps_v2(steps, tok, device=a.device, use_cache=True)
        v = model(batch, value_only=True)[1].reshape(-1, 2)
        z = torch.tensor([r.labels for r in rows], device=a.device, dtype=torch.float)
        return v, z

    @torch.no_grad()
    def evaluate(rows):
        model.eval()
        vs, zs = zip(*(forward(b) for b in batches(rows)))
        return metrics(rows, torch.cat(vs).cpu(), torch.cat(zs).cpu())

    a.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
    ckpt.update(config=c, model=model.state_dict())
    history, best = [], None
    for epoch in range(a.epochs + 1):
        if epoch:
            model.train()
            rng.shuffle(splits["train"])
            for batch in batches(splits["train"]):
                opt.zero_grad()
                outcome, contrast = losses(*forward(batch), a.loss)
                (outcome + contrast).backward()
                opt.step()
        val = evaluate(splits["val"])
        record = dict(epoch=epoch, val=val, test=evaluate(splits["test"]))
        history.append(record)
        print(json.dumps(record), flush=True)
        score = (val["U"], -val["outcome_bce"])
        if best is None or score > best:
            best, best_epoch = score, epoch
            torch.save(ckpt, a.out_dir / "best.pt")
    summary = dict(counts=counts, sizes={k: len(v) for k, v in splits.items()},
                   best_epoch=best_epoch, history=history)
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
