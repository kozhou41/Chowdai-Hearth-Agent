"""Train an AutoStone policy on CRN hindsight divergence preferences."""

import argparse
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_autostone as auto
from v62.protected_seeds import seed_ranges
from v62_value_lab.train_autonet_value import blend_mw_hindsight_targets


@dataclass
class PolicyPair:
    row: dict
    state: dict
    history: dict
    idx_a: int
    idx_b: int
    pa: float
    pb: float
    progress: bool


def _read_rows(paths):
    for path in paths:
        opener = gzip.open if Path(path).suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _progress_divergent(row):
    a, b = row.get("EotStateA"), row.get("EotStateB")
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    try:
        da = np.asarray(auto.dense_features(a), dtype=np.float32)
        db = np.asarray(auto.dense_features(b), dtype=np.float32)
    except (KeyError, TypeError, ValueError):
        return False
    return len(da) >= 115 and bool(np.any(np.abs(da[108:115] - db[108:115]) > 1e-5))


def load_policy_pairs(paths, vocab, config, *, forbid_seeds="", hindsight_blend=0.0):
    forbidden = seed_ranges(forbid_seeds)
    result = []
    seeds = set()
    global_strip_ids, _ = auto.eot_mask_tag_ids(vocab, config)
    for raw in _read_rows(paths):
        if not raw.get("DivValid"):
            continue
        seed = int(raw["Seed"])
        if any(lo <= seed <= hi for lo, hi in forbidden):
            raise ValueError(f"Forbidden seed {seed}")
        if raw.get("DivState") is None or raw.get("DivActions") is None:
            continue
        ia, ib = int(raw["ActionIdxA"]), int(raw["ActionIdxB"])
        if ia == ib or not (0 <= ia < len(raw["DivActions"]) and 0 <= ib < len(raw["DivActions"])):
            raise ValueError(f"Invalid divergence action indices in {raw.get('PairId')}")
        pa, pb, _ = blend_mw_hindsight_targets(raw, hindsight_blend)
        state = auto.encode_state(dict(State=raw["DivState"], Actions=raw["DivActions"]), vocab,
                                  actions=True, config=config)
        state = auto.strip_global_dead_tags_row(state, global_strip_ids, version=config.eot_mask_version)
        state = auto.normalize_comp_roles_row(state, config.comp_role_vocab)
        history = auto.encode_events(raw.get("DivEvents") or [], vocab)
        result.append(PolicyPair(raw, state, history, ia, ib, float(pa), float(pb),
                                 _progress_divergent(raw)))
        seeds.add(seed)
    return result, seeds


def _batch(model, pairs, indices, device):
    rows = [pairs[i].state for i in indices]
    histories = [pairs[i].history for i in indices]
    return auto.pack_states(rows, device, config=model.config) | auto.pack_history(histories, device)


@torch.inference_mode()
def reference_logits(model, pairs, device, batch_size):
    model.eval()
    result = []
    for start in range(0, len(pairs), batch_size):
        ix = list(range(start, min(start + batch_size, len(pairs))))
        batch = _batch(model, pairs, ix, device)
        out = model(batch, return_aux=False)["policy_logits"].float().cpu()
        mask = batch["act_mask"].cpu()
        result.extend(out[i, :int(mask[i].sum())].clone() for i in range(len(ix)))
    return result


def _pad_logits(values, device):
    width = max((len(v) for v in values), default=0)
    out = torch.full((len(values), width), -torch.inf, device=device)
    for i, value in enumerate(values):
        out[i, :len(value)] = value.to(device)
    return out


def _metrics(model, pairs, refs, device, batch_size):
    if not pairs:
        return dict(val_div_sign_acc=None, val_div_regret_pp=None, val_kl=None,
                    val_entropy=None, val_n_pairs=0)
    all_acc, all_decisive, all_regret, all_kl, all_ent = [], [], [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            ix = list(range(start, min(start + batch_size, len(pairs))))
            batch = _batch(model, pairs, ix, device)
            logits = model(batch, return_aux=False)["policy_logits"].float()
            ref = _pad_logits([refs[i] for i in ix], device)
            mask = batch["act_mask"]
            logp = F.log_softmax(logits.masked_fill(~mask, -torch.inf), -1)
            logpr = F.log_softmax(ref.masked_fill(~mask, -torch.inf), -1)
            pi_ref = logpr.exp().masked_fill(~mask, 0.)
            all_kl.append((pi_ref * (logpr - logp).masked_fill(~mask, 0.)).sum(-1))
            all_ent.append(-(logp.exp().masked_fill(~mask, 0.) * logp.masked_fill(~mask, 0.)).sum(-1))
            pa = torch.tensor([pairs[i].pa for i in ix], device=device)
            pb = torch.tensor([pairs[i].pb for i in ix], device=device)
            ia = torch.tensor([pairs[i].idx_a for i in ix], device=device)
            ib = torch.tensor([pairs[i].idx_b for i in ix], device=device)
            diff = logits.gather(1, ia[:, None]).squeeze(1) - logits.gather(1, ib[:, None]).squeeze(1)
            d = pa - pb
            all_acc.append((diff.sign() == d.sign()).float())
            all_decisive.append(d.abs() >= .05)
            all_regret.append(50 * (d.abs() - diff.sign() * d))
    acc, decisive = torch.cat(all_acc), torch.cat(all_decisive)
    return dict(val_div_sign_acc=float(acc[decisive].mean()) if decisive.any() else None,
                val_div_regret_pp=float(torch.cat(all_regret).mean()),
                val_kl=float(torch.cat(all_kl).mean()), val_entropy=float(torch.cat(all_ent).mean()),
                val_n_pairs=len(pairs))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--ref-ckpt", type=Path)
    p.add_argument("--train-pairs", nargs="+", type=Path, required=True)
    p.add_argument("--val-pairs", nargs="+", type=Path, required=True)
    p.add_argument("--forbid-seeds", default="")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--hindsight-blend", type=float, default=.45)
    p.add_argument("--min-delta", type=float, default=.03)
    p.add_argument("--delta-power", type=float, default=.75)
    p.add_argument("--progress-weight", type=float, default=2.5)
    p.add_argument("--dpo-beta", type=float, default=.5)
    p.add_argument("--kl-weight", type=float, default=.15)
    p.add_argument("--ent-bonus", type=float, default=.005)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--min-lr", type=float, default=2e-6)
    p.add_argument("--wd", type=float, default=.01)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2200)
    a = p.parse_args(argv)
    if a.ref_ckpt is None:
        a.ref_ckpt = a.init_ckpt
    if not (0 <= a.hindsight_blend <= 1 and 0 <= a.min_delta and 0 <= a.delta_power and
            0 <= a.progress_weight and 0 <= a.dpo_beta and 0 <= a.kl_weight and a.ent_bonus >= 0 and
            a.epochs >= 1 and a.batch_size >= 1 and a.lr > 0 and 0 < a.min_lr <= a.lr and a.wd >= 0):
        p.error("Invalid hindsight policy training option")
    return a


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    model, vocab = auto.load_checkpoint(a.init_ckpt, device)
    ref, ref_vocab = auto.load_checkpoint(a.ref_ckpt, device)
    if vocab != ref_vocab or model.config != ref.config:
        raise ValueError("Init and reference checkpoints must have identical vocab/config")
    train, train_seeds = load_policy_pairs(a.train_pairs, vocab, model.config,
                                           forbid_seeds=a.forbid_seeds, hindsight_blend=a.hindsight_blend)
    val, val_seeds = load_policy_pairs(a.val_pairs, vocab, model.config,
                                       forbid_seeds=a.forbid_seeds, hindsight_blend=0.0)
    if train_seeds & val_seeds:
        raise ValueError("Train and validation seeds overlap")
    if not train or not val:
        raise ValueError("No valid CRN divergence pairs")
    ref_logits = reference_logits(ref, train, device, a.batch_size)
    val_ref_logits = reference_logits(ref, val, device, a.batch_size)
    ref.cpu()
    del ref
    if device.type == "cuda":
        torch.cuda.empty_cache()
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(1, a.epochs), eta_min=a.min_lr)
    rng = np.random.default_rng(a.seed)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = a.out_dir / "metrics.jsonl"
    best_key = (math.inf, -math.inf)
    with metrics_path.open("w", encoding="utf-8") as stream:
        for epoch in range(1, a.epochs + 1):
            model.train()
            order = rng.permutation(len(train))
            losses = []
            for start in range(0, len(order), a.batch_size):
                ix = [int(x) for x in order[start:start + a.batch_size]]
                batch = _batch(model, train, ix, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
                    logits = model(batch, return_aux=False)["policy_logits"].float()
                    ref_batch = _pad_logits([ref_logits[i] for i in ix], device)
                    ia = torch.tensor([train[i].idx_a for i in ix], device=device)
                    ib = torch.tensor([train[i].idx_b for i in ix], device=device)
                    pa = torch.tensor([train[i].pa for i in ix], device=device)
                    pb = torch.tensor([train[i].pb for i in ix], device=device)
                    d = pa - pb
                    active = (d.abs() >= a.min_delta) & (ia != ib)
                    if not active.any():
                        continue
                    diff = (logits.gather(1, ia[:, None]).squeeze(1) - logits.gather(1, ib[:, None]).squeeze(1)) - \
                           (ref_batch.gather(1, ia[:, None]).squeeze(1) - ref_batch.gather(1, ib[:, None]).squeeze(1))
                    dpo = F.softplus(-a.dpo_beta * d.sign() * diff)
                    prog = torch.tensor([a.progress_weight if train[i].progress else 1. for i in ix], device=device)
                    weights = d.abs().clamp_min(.02).pow(a.delta_power) * prog
                    weights = weights.masked_fill(~active, 0.)
                    mask = batch["act_mask"]
                    logp = F.log_softmax(logits.masked_fill(~mask, -torch.inf), -1)
                    logpr = F.log_softmax(ref_batch.masked_fill(~mask, -torch.inf), -1)
                    pi_ref = logpr.exp().masked_fill(~mask, 0.)
                    kl = (pi_ref * (logpr - logp).masked_fill(~mask, 0.)).sum(-1).mean()
                    ent = -(logp.exp().masked_fill(~mask, 0.) * logp.masked_fill(~mask, 0.)).sum(-1).mean()
                    loss = (dpo * weights).sum() / weights.sum().clamp_min(1e-12) + a.kl_weight * kl - a.ent_bonus * ent
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                losses.append(float(loss.detach()))
            scheduler.step()
            record = dict(epoch=epoch, train_loss=float(np.mean(losses)) if losses else None,
                          lr=scheduler.get_last_lr()[0], **_metrics(model, val, val_ref_logits, device, a.batch_size))
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            meta = dict(train_seeds=sorted(train_seeds), val_seeds=sorted(val_seeds),
                        hindsight_blend=a.hindsight_blend, min_delta=a.min_delta, delta_power=a.delta_power,
                        progress_weight=a.progress_weight, dpo_beta=a.dpo_beta, kl_weight=a.kl_weight,
                        ent_bonus=a.ent_bonus, initialization="hindsight_policy")
            extra = dict(epoch=epoch, hindsight_policy_meta=meta)
            auto.save_checkpoint(a.out_dir / "last.pt", model, vocab, **extra)
            key = (record["val_div_regret_pp"], -(record["val_div_sign_acc"] or -math.inf))
            if key < best_key:
                best_key = key
                auto.save_checkpoint(a.out_dir / "best.pt", model, vocab, **extra)
    return record


if __name__ == "__main__":
    main()
