"""Training-only privileged EOT value estimator and seed-held-out evaluation."""
import argparse
from collections import Counter, defaultdict, deque
import glob
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exp.v62 import train_rl as rl


def aligned(game, stats):
    pending = defaultdict(deque)
    for step in game.get("Steps", []):
        i = step.get("ChosenIdx", -1)
        if 0 <= i < len(step["Actions"]) and step["Actions"][i]["ActionType"] == 5:
            pending[step["Seat"]].append(step)
    for sample in game.get("EotSamples", []):
        queue = pending[sample["Seat"]]
        # Consume all eligible end-turns, retaining only the immediate predecessor.
        match = None
        while queue and queue[0]["Turn"] <= sample["Turn"] and (
                queue[0]["EventCursor"] <= sample["EventCursor"]):
            if match is not None:
                stats["skipped"] += 1
            match = queue.popleft()
        if match is None or sample["Turn"] - match["Turn"] not in (0, 1):
            stats["missing"] += 1
            stats["skipped"] += int(match is not None)
            continue
        for field in ("OppHandIds", "OppDeckCounts"):
            if match.get(field) is None:
                raise ValueError(f"Missing {field} for seed {game['Seed']} turn {sample['Turn']}")
        yield sample, match
    stats["skipped"] += sum(map(len, pending.values()))


def build(a):
    base, tok = rl.load_v62(a.init_ckpt, None)
    cfg = base.config
    enc = rl.V622Encoder(tok, cfg.n_card_tokens, max_events=a.max_events or cfg.max_events,
                         categorical=cfg.categorical, canonical_hand_slot=cfg.canonical_hand_slot)
    cat = enc.catalog

    def gids(cards):
        ids = []
        for card in cards:
            if card not in cat.ids:
                cat.ids[card] = len(cat.rows)
                cat.rows.append(tok.encode_text(card))
            ids.append(cat.ids[card])
        return np.asarray(ids, dtype=np.int32)

    stats = Counter(games=0, incomplete=0, missing=0, skipped=0)
    rows = []
    for path in sorted({Path(p) for g in a.jsonl_globs for p in glob.glob(g, recursive=True)}):
        for game in rl.games(path):
            stats["games"] += 1
            if game.get("Winner") not in (0, 1, 2):
                stats["incomplete"] += 1
                continue
            for sample, step in aligned(game, stats):
                seat = sample["Seat"]
                deck = step["OppDeckCounts"]
                rows.append(dict(
                    key=(game["Seed"], game["Seat"], seat, sample["Turn"]),
                    z=rl.reward(game, seat),
                    step=enc.encode_jsonl_step(*rl.mask_v62_eot_jsonl(game, sample)),
                    opp_hand_gids=gids(step["OppHandIds"]),
                    opp_deck_gids=gids(c["Id"] for c in deck),
                    opp_deck_counts=np.asarray([c["Count"] for c in deck], np.float32)))
    oov = {c: i for c, i in cat.ids.items() if i > cat.size}
    stats.update(rows=len(rows), oov=len(oov))
    if not rows:
        raise ValueError(f"No aligned rows: {dict(stats)}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(rows=rows, oov=oov, stats=dict(stats)), a.out)
    print(json.dumps(stats))


class Pool(nn.Module):
    def __init__(self, width, d, deck=False):
        super().__init__()
        self.query = nn.Linear(width, d)
        self.kv = nn.Linear(width + 2 * deck, 2 * d)

    def forward(self, h, cards, ids, counts=None):
        x = cards[ids]
        if counts is not None:
            freq = counts / counts.sum(1, keepdim=True).clamp_min(1)
            x = torch.cat((x, counts.log1p()[..., None], freq[..., None]), -1)
        k, v = self.kv(x).chunk(2, -1)
        scores = (self.query(h)[:, None] * k).sum(-1).float() / math.sqrt(k.size(-1))
        mask = ids.eq(0)
        weights = scores.masked_fill(mask, -1e30).softmax(1).masked_fill(mask, 0)
        return (weights[..., None] * v).sum(1)


class OmniEotModel(nn.Module):
    def __init__(self, base, freeze_backbone=False, d_priv=128):
        super().__init__()
        self.base = base
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            base.requires_grad_(False)
        base.reader.requires_grad_(False)
        width = base.config.d_model
        self.hand = Pool(width, d_priv)
        self.deck = Pool(width, d_priv, True)
        self.delta = nn.Sequential(nn.Linear(width + 2*d_priv + 2, d_priv),
                                   nn.GELU(), nn.Linear(d_priv, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.base.eval()
        return self

    def forward(self, batch):
        captured = []
        hook = self.base.value_head.register_forward_pre_hook(
            lambda module, args: captured.append(args[0]))
        try:
            _, logits = self.base(batch, value_only=True)
        finally:
            hook.remove()
        h = captured[0].flatten(1)
        cards = self.base._summary
        hand, deck, counts = (batch[k] for k in PRIV)
        features = torch.cat((h, self.hand(h, cards, hand), self.deck(h, cards, deck, counts),
                              hand.ne(0).sum(1, keepdim=True) / 10,
                              counts.sum(1, keepdim=True) / 30), 1)
        return logits + self.delta(features).flatten()


PRIV = ("opp_hand_gids", "opp_deck_gids", "opp_deck_counts")


def collate(rows, tok, device):
    batch = rl.collate_steps_v2([r["step"] for r in rows], tok, device, use_cache=True)
    for name in PRIV:
        values = [torch.from_numpy(r[name]) for r in rows]
        batch[name] = nn.utils.rnn.pad_sequence(values, batch_first=True).to(device)
    return batch


def split(rows, folds, fold):
    train, held = [], []
    for row in rows:
        (held if row["key"][0] % folds == fold else train).append(row)
    if not train or not held:
        raise ValueError(f"Empty training or validation split for fold {fold}")
    return train, held


def batches(rows, a):
    group = []
    for row in sorted(rows, key=lambda r: len(r["step"].token_ids)):
        if group and (len(group) >= a.micro_batch or
                      (len(group)+1) * len(row["step"].token_ids) > a.max_batch_tokens):
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def fit(model, rows, tok, device, a):
    model.train()
    decay = {m.weight for m in model.modules() if isinstance(m, nn.Linear) and m.weight.ndim >= 2}
    opt = torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if p.requires_grad and (p in decay) == flag],
             weight_decay=.01 if flag else 0.) for flag in (True, False)], lr=a.lr)
    total = math.ceil(len(rows) / a.effective_batch) * a.epochs
    warm = max(1, round(.05 * total))
    step = 0
    for _ in range(a.epochs):
        random.shuffle(rows)
        for start in range(0, len(rows), a.effective_batch):
            group = rows[start:start+a.effective_batch]
            scale = ((step+1)/warm if step < warm else
                     .5 * (1 + math.cos(math.pi * (step-warm) / max(1, total-warm))))
            for pg in opt.param_groups:
                pg["lr"] = a.lr * scale
            opt.zero_grad(set_to_none=True)
            for micro in batches(group, a):
                batch = collate(micro, tok, device)
                z = torch.tensor([r["z"] for r in micro], device=device)
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    loss = F.binary_cross_entropy_with_logits(model(batch).float(), z, reduction="sum")
                (loss / len(group)).backward()
            opt.step()
            step += 1


def metrics(preds):
    z = np.array([r["z"] for r in preds])
    result = {"rows": len(z)}
    for name in ("base", "omni"):
        p = np.array([r["p_" + name] for r in preds])
        q = p.clip(1e-15, 1-1e-15)
        neg = np.sort(p[z == 0])
        pos = p[z == 1]
        auc = None
        if len(pos) and len(neg):
            auc = float((neg.searchsorted(pos) + neg.searchsorted(pos, "right")).mean() / (2*len(neg)))
        result[name] = dict(bce=float(-(z*np.log(q)+(1-z)*np.log1p(-q)).mean()),
                            brier=float(((p-z)**2).mean()), auc=auc)
    return result


def evaluate(a):
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if a.device == "auto" else a.device)
    data = torch.load(a.buf, map_location="cpu", weights_only=False)
    rows = data["rows"]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate EOT keys cannot be represented in oof_preds.pt")
    baseline, tok = rl.load_v62(a.init_ckpt, None)
    cat = rl.catalog(tok)
    rl._merge_oov([], data["oov"], tok)
    if any(cat.ids[c] != gid for c, gid in data["oov"].items()):
        raise ValueError("Buffer and checkpoint catalogs disagree")
    # The reader only caches through cat.size. This catalog is local to evaluation.
    cat.size = len(cat.rows) - 1
    baseline.to(device).eval().requires_grad_(False)
    baseline.build_card_cache(tok, allow_train=True)
    preds, reports = {}, []
    for fold in range(a.folds):
        train, held = split(rows, a.folds, fold)
        base, _ = rl.load_v62(a.init_ckpt, None)
        model = OmniEotModel(base, a.freeze_backbone).to(device)
        base.build_card_cache(tok, allow_train=True)
        fit(model, train, tok, device, a)
        model.eval()
        with torch.no_grad():
            for group in batches(held, a):
                batch = collate(group, tok, device)
                pb = baseline(batch, value_only=True)[1].sigmoid().tolist()
                po = model(batch).sigmoid().tolist()
                for r, b, o in zip(group, pb, po, strict=True):
                    preds[r["key"]] = dict(p_omni=o, p_base=b, z=r["z"])
        reports.append(dict(fold=fold, train_rows=len(train),
                            **metrics([preds[r["key"]] for r in held])))
        del model, base
    summary = dict(folds=reports, **metrics(preds.values()))
    output = json.dumps(summary, indent=2, allow_nan=False)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "summary.json").write_text(output, encoding="utf8")
    torch.save(preds, a.out_dir / "oof_preds.pt")
    print(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    b = sub.add_parser("build")
    b.set_defaults(run=build)
    b.add_argument("--jsonl-globs", nargs="+", required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-events", type=int, default=0)
    e = sub.add_parser("eval-oof")
    e.set_defaults(run=evaluate)
    for p in (b, e):
        p.add_argument("--init-ckpt", type=Path, required=True)
    e.add_argument("--buf", type=Path, required=True)
    e.add_argument("--out-dir", type=Path, required=True)
    e.add_argument("--freeze-backbone", action="store_true")
    e.add_argument("--device", default="auto")
    e.add_argument("--lr", type=float, default=3e-5)
    for name, default in [("folds", 2), ("epochs", 2), ("max-batch-tokens", 30000),
                          ("micro-batch", 256), ("effective-batch", 512), ("seed", 1219)]:
        e.add_argument("--" + name, type=int, default=default)
    a = parser.parse_args(argv)
    if a.run == evaluate and not 0 < a.lr < math.inf:
        parser.error("--lr must be positive and finite")
    if a.run == evaluate and (a.folds < 2 or min(a.epochs, a.micro_batch, a.effective_batch,
                                                a.max_batch_tokens) < 1):
        parser.error("Require >=2 folds and positive epochs and batch limits")
    a.run(a)


if __name__ == "__main__":
    main()
