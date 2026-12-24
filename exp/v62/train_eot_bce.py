"""Fine-tune an EOT value checkpoint: python -m exp.v62.train_eot_bce."""
import argparse
import json
import random
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from exp.v62.encoder_v2 import V622Encoder, collate_steps_v2
from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.sibling_fork import masked_step
from exp.v62.train_bc import auc
from exp.v62.train_rl import _merge_oov


def split_pairs(paths, encoder, frac):
    groups = {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as f:
            for r in map(json.loads, f):
                if r["Status"] == "ok" and all(r.get("HasEot"+k) and r.get("LastEventOwnEnd"+k)
                                               and r.get("OwnWin"+k) is not None for k in "AB"):
                    groups.setdefault(r["Seed"], []).extend(
                        (masked_step(encoder, r["Eot"+k]), float(r["OwnWin"+k])) for k in "AB")
    seeds = sorted(groups)
    if len(seeds) < 2 or not 0 < frac < 1:
        raise ValueError("Need two distinct seeds and 0 < val-frac < 1")
    n = min(len(seeds)-1, max(1, round(frac * len(seeds))))
    return [{s: groups[s] for s in part} for part in (seeds[n:], seeds[:n])]


def probes(rows, meta):
    # Masked hand slots are zero. Board slots are zero-based, scaled by 16.
    templates, early = {}, []
    for (step, _), info in zip(rows, meta, strict=True):
        pos, entities = step.numeric["entity"]
        for i, (p, x) in enumerate(zip(pos, entities)):
            zone = x[:9].argmax() if len(x) == 55 else round(x[0]*8)
            gid = step.card_gid[p]
            a = x[-44:]
            if not gid or not ((zone == 3 and a[13] and np.isclose(a[0], .1)) or
                               (zone == 4 and not a[6] and np.isclose(a[20], .1))):
                continue
            templates.setdefault((gid, zone), x)
            if info["turn"] in (1, 2):
                early.append((step, i, gid, zone))
    result = {"PLAY": [], "UNPLAY": []}
    for step, i, gid, zone in early:
        target = templates.get((gid, 7-zone))
        if target is None:
            continue
        alt = deepcopy(step)
        d = alt.numeric["dense"][1][0]
        entities = alt.numeric["entity"][1]
        play = zone == 3
        board = (target if play else entities[i])[-44:]
        atk, hp, _, _, frozen, dr = board[:6]
        delta = np.array([1, 2*atk, 2*hp, -1, -.1, .1, dr, 2*atk*(1-frozen)])
        entities[i] = target
        entities[i, -46] = d[6]/16 if play else 0
        d[[6, 8, 10, 16, 18, 25, 27, 31]] += delta if play else -delta
        result["PLAY" if play else "UNPLAY"].append((step, alt) if play else (alt, step))
    return result


def load_p1(args, tok):
    paths = sorted(args.p1_dir.glob("*/val_buf.pt"))
    def load(path):
        buf = torch.load(path, map_location="cpu", weights_only=False)
        rows = buf["eot"]
        _merge_oov((SimpleNamespace(step=s) for s, _ in rows), buf.get("oov", {}), tok)
        return rows, buf["meta"]["eot"]
    if not paths:
        raise ValueError("No P1 validation buffer")
    val, meta = load(paths[0])
    pool = [row for path in paths[1:] for row in load(path)[0]] if args.p1_mix else []
    return val, probes(val, meta), pool


def main(argv=None):
    p = argparse.ArgumentParser()
    for name in ("init-ckpt", "tokenizer", "out-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--pair-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--p1-dir", type=Path)
    for name, default in (("p1-mix", 0), ("val-frac", .25), ("epochs", 2), ("batch-size", 64), ("lr", 1e-5)):
        p.add_argument("--"+name, type=type(default), default=default)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--train-scope", choices=["head", "last2", "backbone"], default="last2")
    a = p.parse_args(argv)
    if a.p1_mix < 0 or (a.p1_mix and not a.p1_dir) or a.batch_size < 1 or a.epochs < 0:
        p.error("Invalid mix, batch size or epoch count; mixing requires --p1-dir")
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    if not isinstance(model, V622Model):
        raise TypeError("Expected V622Model")
    c = model.config
    enc = V622Encoder(tok, c.n_card_tokens, c.max_events, c.max_refs, c.max_entities,
                      c.max_seq_len, c.categorical, c.canonical_hand_slot, comp_role_vocab=c.comp_role_vocab)
    train, val = split_pairs(a.pair_jsonl, enc, a.val_frac)
    train, val = ([row for group in split.values() for row in group] for split in (train, val))
    p1, tests, pool = load_p1(a, tok) if a.p1_dir else ([], {}, [])
    model.to(a.device).requires_grad_(a.train_scope == "backbone")
    model.reader.requires_grad_(False)
    model.value_head.requires_grad_(True)
    if a.train_scope == "last2":
        model.game_blocks[-2:].requires_grad_(True)
        model.norm.requires_grad_(True)
    model.build_card_cache(tok, allow_train=True)
    opt = torch.optim.Adam((v for v in model.parameters() if v.requires_grad), lr=a.lr)

    def logits(steps):
        batch = collate_steps_v2(steps, tok, device=a.device, use_cache=True)
        return model(batch, value_only=True)[1].flatten()

    def batches(rows):
        return (rows[i:i+a.batch_size] for i in range(0, len(rows), a.batch_size))

    @torch.no_grad()
    def evaluate(epoch):
        model.eval()
        def predict(steps):
            return torch.cat([logits(b).cpu() for b in batches(steps)])
        def score(rows):
            steps, labels = zip(*rows)
            x, y = predict(steps), torch.tensor(labels, dtype=torch.float)
            return x, y, F.binary_cross_entropy_with_logits(x, y).item()
        x, y, bce = score(val)
        dy = y[::2] - y[1::2]
        wins = ((x[::2]-x[1::2])*dy > 0)[dy != 0]
        metrics = dict(epoch=epoch, pair_bce=bce, discordant_acc=wins.float().mean().item() if len(wins) else None)
        if p1:
            x, y, metrics["p1_bce"] = score(p1)
            metrics["p1_auc"] = auc(x.numpy(), y.numpy())
        for key, pairs in tests.items():
            if pairs:
                hand, board = predict([s for pair in pairs for s in pair]).sigmoid().view(-1, 2).T
                diff = board - hand
                metrics[key] = dict(n=len(diff), mean=diff.mean().item(), std=diff.std(unbiased=False).item(),
                                    neg_pct=100*(diff < 0).float().mean().item())
        if "PLAY" in metrics and "UNPLAY" in metrics:
            metrics["GAP(U-P)"] = metrics["UNPLAY"]["mean"] - metrics["PLAY"]["mean"]
        return metrics

    a.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
    ckpt["model"] = model.state_dict()
    history, best, rng = [], float("inf"), random.Random(0)
    for epoch in range(a.epochs+1):
        if epoch:
            model.train()
            rows = train + rng.sample(pool, a.p1_mix)
            rng.shuffle(rows)
            for batch in batches(rows):
                steps, labels = zip(*batch)
                opt.zero_grad()
                y = torch.tensor(labels, dtype=torch.float, device=a.device)
                F.binary_cross_entropy_with_logits(logits(steps), y).backward()
                opt.step()
        metrics = evaluate(epoch)
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if metrics["pair_bce"] < best:
            best = metrics["pair_bce"]
            torch.save(ckpt, a.out_dir / "best.pt")
    torch.save(ckpt, a.out_dir / "final.pt")
    (a.out_dir / "summary.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
