"""Train cached card-ID residuals and the value backbone on EOT and multiworld pairs."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import torch
import torch.nn.functional as F

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp.train_autostone import NZOTH_PAYOFFS, OWN_CARD_ZONES, PORTAL_PROGRESS, PROGRESS_TOKEN_NAMES
from exp.v62.encoder_v2 import DIMS_V3, catalog
from exp.v62.gpu_server import V622Model, load_v62
from .common import FROZEN, batches, global_metrics, predict, value_logits
from .train_eot_value import _load_global, _load_mw


FORBID = "7120000-7120999,7993000-7993999,9100000-9100999,5400000-5400999,8700000-8700999"


def seed_ranges(spec):
    ranges = []
    for item in spec.split(",") if spec else ():
        lo, hi = map(int, item.replace(":", "-").split("-"))
        if not 0 <= lo <= hi:
            raise ValueError(f"Invalid forbidden seed range: {item}")
        ranges.append((lo, hi))
    return ranges


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("init-ckpt", "out-dir", "val-pt", "mw-pt", "mw-val-pt"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--train-pts", nargs="+", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--mw-val-extra-pt", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--forbid-seeds", default=FORBID)
    for name, default in dict(
            stage1_epochs=2, stage2_epochs=6, card_id_lr=2e-4, backbone_lr=2.5e-5,
            stage2_lr_mult=.5, card_id_wd=.05, backbone_wd=.02, mw_soft_weight=.25,
            mw_huber_weight=4., mw_logit_bce_weight=1.5, mw_logit_temp=.5,
            progress_sample_weight=1.,
            batch_size=128, mw_batch_size=64, max_batch_tokens=28000, grad_accum=2,
            seed=2026).items():
        p.add_argument("--"+name.replace("_", "-"), type=type(default), default=default)
    a = p.parse_args(argv)
    if (min(a.stage1_epochs, a.stage2_epochs) < 0 or not a.stage1_epochs+a.stage2_epochs or
            a.progress_sample_weight < 1 or
            min(a.batch_size, a.mw_batch_size, a.max_batch_tokens, a.grad_accum) < 1 or
            any(not math.isfinite(v) or v < 0 for v in vars(a).values() if isinstance(v, float)) or
            min(a.card_id_lr, a.backbone_lr, a.stage2_lr_mult, a.mw_logit_temp) <= 0 or
            not a.mw_soft_weight+a.mw_huber_weight+a.mw_logit_bce_weight):
        p.error("Invalid training hyperparameters")
    try:
        seed_ranges(a.forbid_seeds)
    except ValueError as exc:
        p.error(f"Invalid --forbid-seeds: {exc}")
    return a


def load_corpus(path, tok, cfg, paired, forbidden=()):
    data = (_load_mw if paired else _load_global)(path, tok)
    for key, val in data.get("encoding", {}).items():
        if getattr(cfg, key, None) != val:
            raise ValueError(f"Checkpoint/corpus encoding mismatch ({path}): {key}")
    step_keys = ("steps_a", "steps_b") if paired else ("steps",)
    columns = ("p_a", "p_b", "weights") if paired else ("y",)
    n = len(data[step_keys[0]])
    if "seeds" not in data:
        raise ValueError(f"Missing corpus seeds: {path}")
    seeds = torch.as_tensor(data["seeds"])
    if seeds.shape != (n,) or seeds.is_floating_point() or seeds.is_complex() or seeds.dtype == torch.bool:
        raise ValueError(f"Malformed corpus seeds: {path}")
    keep = torch.ones(n, dtype=torch.bool)
    for lo, hi in forbidden:
        keep &= (seeds < lo) | (seeds > hi)
    ix = keep.nonzero().flatten()
    if not len(ix) and (paired or not forbidden):
        raise ValueError(f"No rows remain after seed filtering: {path}")
    # Only retain columns needed for training or evaluation.
    result = {key: [data[key][i] for i in ix.tolist()] for key in step_keys}
    result.update({key: data[key][ix] for key in columns})
    result["seeds"] = seeds[ix].long()
    if paired and not result["weights"].sum() > 0:
        raise ValueError(f"No positive multiworld weights after seed filtering: {path}")
    # OOV cards require uncached, locally remapped inputs, not checkpoint-stable IDs.
    size = catalog(tok).size
    for key in step_keys:
        for step in result[key]:
            for gids in (step.card_gid, step.src_gid, step.tgt_gid):
                if gids.min(initial=0) < 0 or gids.max(initial=0) > size:
                    raise ValueError(f"Card ID outside the fixed catalog in {path}; re-encode with a matching tokenizer")
    print(f"{path}: {len(ix)} rows, {n-len(ix)} forbidden rows removed", flush=True)
    return result


def check_seeds(train, validation, forbidden):
    train_seeds = {s for data in train for s in data["seeds"].tolist()}
    val_seeds = {s for data in validation if data is not None for s in data["seeds"].tolist()}
    overlap = train_seeds & val_seeds
    if overlap:
        raise ValueError(f"Training and validation seed overlap ({len(overlap)}): {sorted(overlap)[:10]}")
    if any(lo <= s <= hi for s in train_seeds for lo, hi in forbidden):
        raise ValueError("Forbidden seed remains in training data")
    return dict(train_seeds=len(train_seeds), validation_seeds=len(val_seeds), seed_overlap=0)


def _progress_signature(step, progress_ids, payoff_ids, portal_ids, nzoth_pool_id):
    # Components and history are not current entities or proof of ownership.
    deck = step.card_gid[step.numeric["deck"][0]]
    portals = sorted(card for card in deck if card in portal_ids)
    payoff = not payoff_ids.isdisjoint(deck)
    tokens = []
    positions, entities = step.numeric["entity"]
    for pos, attrs in zip(positions, entities):
        card = step.card_gid[pos]
        categorical = len(attrs) == DIMS_V3["entity"]
        zone = attrs[:9].argmax() if categorical else round(attrs[0] * 8)
        offset = 11 if categorical else 3
        payoff |= card in payoff_ids and zone in OWN_CARD_ZONES
        quest = zone in (6, 7) and attrs[offset + 2] > .5 and card != nzoth_pool_id
        if card in progress_ids or quest:
            tokens.append((card, zone, round(float(attrs[offset + 2]), 2), round(float(attrs[offset + 8]), 3)))
    return sorted(tokens), portals, payoff


def progress_step(step, progress_ids, payoff_ids=frozenset(), portal_ids=frozenset(), nzoth_pool_id=-1):
    dense = step.numeric["dense"][1][0]
    if (dense[[108, 109, 112, 113]] > 0).any():
        return True
    tokens, portals, payoff = _progress_signature(step, progress_ids, payoff_ids, portal_ids, nzoth_pool_id)
    return bool(tokens or portals or (payoff and len(dense) > 114 and dense[114] > 0))


def progress_divergent_pair(a, b, progress_ids, payoff_ids=frozenset(), portal_ids=frozenset(), nzoth_pool_id=-1):
    da, db = (step.numeric["dense"][1][0] for step in (a, b))
    if (abs(da[108:114] - db[108:114]) > 1e-5).any():
        return True
    ta, pa, own_a = _progress_signature(a, progress_ids, payoff_ids, portal_ids, nzoth_pool_id)
    tb, pb, own_b = _progress_signature(b, progress_ids, payoff_ids, portal_ids, nzoth_pool_id)
    return ta != tb or pa != pb or bool((own_a or own_b) and min(len(da), len(db)) > 114
                                       and abs(da[114] - db[114]) > 1e-5)


def progress_weights(train, mw, tok, multiplier, meta=None):
    if multiplier == 1:
        return None, 1.
    ids = catalog(tok).ids
    progress_ids = {ids[name] for name in PROGRESS_TOKEN_NAMES if name in ids}
    payoff_ids = {ids[name] for name in NZOTH_PAYOFFS if name in ids}

    portal_ids = {ids[name] for name in (*PORTAL_PROGRESS, "TIME_020") if name in ids}
    signals = progress_ids, payoff_ids, portal_ids, ids.get("GLOBAL_NZOTH_DR_POOL", -1)

    weights = torch.ones(len(train["steps"]), dtype=torch.float32)
    active = torch.tensor([progress_step(step, *signals) for step in train["steps"]], dtype=torch.bool)
    weights[active] = multiplier
    paired = torch.tensor([progress_divergent_pair(a, b, *signals)
                           for a, b in zip(mw["steps_a"], mw["steps_b"])], dtype=torch.bool)
    mw["weights"] = mw["weights"].clone()
    mw["weights"][paired] *= multiplier
    summary = dict(progress_sample_weight=multiplier, progress_active_rows=int(active.sum()),
                   progress_divergent_pairs=int(paired.sum()))
    print(json.dumps(summary), flush=True)
    if meta is not None:
        meta.update(summary)
    return weights, float(weights.mean())


def global_loss(logits, targets, weights=None, mean_weight=1.):
    if weights is None:
        return F.binary_cross_entropy_with_logits(logits, targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (bce * weights).sum() / (len(logits) * mean_weight)


def multiworld_loss(va, vb, pa, pb, weights, args):
    target = pa-pb
    soft = (F.binary_cross_entropy_with_logits(va, pa, reduction="none") +
            F.binary_cross_entropy_with_logits(vb, pb, reduction="none")) / 2
    huber = F.smooth_l1_loss(va.sigmoid()-vb.sigmoid(), target, reduction="none")
    logit_bce = F.binary_cross_entropy_with_logits((va-vb)/args.mw_logit_temp,
                                                  .5+.5*target, reduction="none")
    loss = args.mw_soft_weight*soft + args.mw_huber_weight*huber + args.mw_logit_bce_weight*logit_bce
    return (loss*weights).sum()/weights.sum().clamp_min(1e-12)


def multiworld_metrics(va, vb, pa, pb):
    """Unweighted pair metrics; ties choose randomly in expectation."""
    pred = va.float().sigmoid()-vb.float().sigmoid()
    target = pa.float()-pb.float()
    # Use logits for ordering to avoid sigmoid saturation introducing false ties.
    direction = (va-vb).sign()
    decisive = target != 0
    correct = torch.where(direction == 0, .5, (direction == target.sign()).float())
    centered_pred, centered_target = pred-pred.mean(), target-target.mean()
    denom = centered_pred.norm()*centered_target.norm()
    return dict(pair_mse=float((pred-target).square().mean()),
                pearson_r=float((centered_pred*centered_target).sum()/denom) if denom > 0 else None,
                sign_acc=float(correct[decisive].mean()) if decisive.any() else None,
                choice_regret_pp=float(50*(target.abs()-direction*target).mean()))


def enable_card_ids(model, tok):
    if not isinstance(model, V622Model):
        raise TypeError("Expected a v6.2.2/3 initial checkpoint")
    size = catalog(tok).size+1
    if model.card_id_delta is None:
        upgraded = V622Model(replace(model.config, card_id_vocab=size))
        missing, unexpected = upgraded.load_state_dict(model.state_dict(), strict=False)
        if missing != ["card_id_delta.weight"] or unexpected:
            raise ValueError(f"Unexpected checkpoint differences: {missing}, {unexpected}")
        model = upgraded
    elif model.card_id_delta.num_embeddings < size:
        raise ValueError("Initial card-ID vocabulary does not cover the tokenizer catalog")
    for name, param in model.named_parameters():
        param.requires_grad_(not name.startswith(FROZEN))
    return model


def epoch_jobs(train, mw, args, rng, joint):
    def shuffled(steps, batch_size, budget):
        order = list(range(len(steps)))
        rng.shuffle(order)
        return list(batches(steps, batch_size, budget, order))

    anchors = shuffled(train["steps"], args.batch_size, args.max_batch_tokens)
    if not joint:
        return [(False, ix) for ix in anchors]
    endpoints = [max((a, b), key=lambda step: step.value_pos)
                 for a, b in zip(mw["steps_a"], mw["steps_b"], strict=True)]
    pairs = shuffled(endpoints, args.mw_batch_size, max(1, args.max_batch_tokens//2))
    jobs = []
    anchor_index = 0
    for ix in pairs:
        if anchor_index == len(anchors):
            anchors = shuffled(train["steps"], args.batch_size, args.max_batch_tokens)
            anchor_index = 0
        jobs.extend(((False, anchors[anchor_index]), (True, ix)))
        anchor_index += 1
    return jobs


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    model = enable_card_ids(model, tok)
    cfg = model.config
    forbidden = seed_ranges(a.forbid_seeds)
    val = load_corpus(a.val_pt, tok, cfg, False)
    mw_val = load_corpus(a.mw_val_pt, tok, cfg, True)
    extra = load_corpus(a.mw_val_extra_pt, tok, cfg, True) if a.mw_val_extra_pt else None
    parts = [load_corpus(path, tok, cfg, False, forbidden) for path in a.train_pts]
    mw = load_corpus(a.mw_pt, tok, cfg, True, forbidden)
    seed_audit = check_seeds([*parts, mw], (val, mw_val, extra), forbidden)
    train = dict(steps=[s for part in parts for s in part["steps"]],
                 y=torch.cat([part["y"] for part in parts]))
    del parts
    if not train["steps"]:
        raise ValueError("No global training rows remain after seed filtering")
    progress_meta = {}
    row_weights, mean_weight = progress_weights(train, mw, tok, a.progress_sample_weight, progress_meta)
    original = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(FROZEN)}
    model.to(device).build_card_cache(tok, allow_train=True)
    delta = model.card_id_delta.weight
    backbone = [p for p in model.parameters() if p.requires_grad and p is not delta]
    params = [delta, *backbone]
    opt = torch.optim.AdamW([dict(params=[delta], lr=a.card_id_lr, weight_decay=a.card_id_wd),
                             dict(params=backbone, lr=a.backbone_lr, weight_decay=a.backbone_wd)],
                            fused=device.type == "cuda")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: str(v) if isinstance(v, Path) else list(map(str, v)) if isinstance(v, list) else v
            for k, v in vars(a).items()}
    meta.update(seed_audit, global_train_rows=len(train["steps"]), mw_train_rows=len(mw["steps_a"]), **progress_meta)
    tokenizer_path = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))
    metrics_path = a.out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    best_global, best_mw = math.inf, (math.inf, math.inf)

    def logits(steps):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
            return value_logits(model, tok, steps, device)

    def loss_fn(paired, ix):
        if not paired:
            v = logits([train["steps"][i] for i in ix])
            w = row_weights[ix].to(device) if row_weights is not None else None
            return global_loss(v, train["y"][ix].to(device), w, mean_weight)
        # Both endpoints fit the joint padded-token budget in epoch_jobs.
        steps = [mw[key][i] for key in ("steps_a", "steps_b") for i in ix]
        va, vb = logits(steps).split(len(ix))
        return multiworld_loss(va, vb, *(mw[key][ix].to(device) for key in ("p_a", "p_b", "weights")), a)

    def score_pairs(data):
        va, vb = (predict(model, tok, data[key], device, a.mw_batch_size, a.max_batch_tokens)
                  for key in ("steps_a", "steps_b"))
        return multiworld_metrics(va, vb, data["p_a"], data["p_b"])

    @torch.no_grad()
    def evaluate(epoch, stage, training):
        nonlocal best_global, best_mw
        # Reuse frozen reader cache; dynamic projections reflect current weights.
        model.eval()
        v = predict(model, tok, val["steps"], device, a.batch_size, a.max_batch_tokens)
        norms = delta[1:].float().norm(dim=-1)
        record = dict(epoch=epoch, stage=stage, **training, global_val=global_metrics(v, val["y"]),
                      mw_val=score_pairs(mw_val), card_id_delta_rms_norm=float(norms.square().mean().sqrt()),
                      card_id_delta_max_norm=float(norms.max()),
                      card_id_delta_weight_rms=float(delta[1:].float().square().mean().sqrt()),
                      card_id_lr=opt.param_groups[0]["lr"], backbone_lr=opt.param_groups[1]["lr"])
        if extra is not None:
            record["mw_val_extra"] = score_pairs(extra)
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        print(json.dumps(record, allow_nan=False), flush=True)
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        for k, old in original.items():
            if not torch.equal(weights[k], old):
                raise AssertionError(f"Frozen weight changed: {k}")
        ckpt = dict(version=cfg.version, config=asdict(cfg), model=weights,
                    tokenizer_path=tokenizer_path, vlab_meta=dict(meta, epoch=epoch, metrics=record))
        mw_key = (record["mw_val"]["choice_regret_pp"], record["mw_val"]["pair_mse"])
        if mw_key < best_mw:
            best_mw = mw_key
            torch.save(ckpt, a.out_dir / "best_mw.pt")
        if record["global_val"]["bce"] < best_global:
            best_global = record["global_val"]["bce"]
            torch.save(ckpt, a.out_dir / "best_global.pt")
        torch.save(ckpt, a.out_dir / "last.pt")
        return record

    history = [evaluate(0, 0, {})]
    for epoch in range(1, a.stage1_epochs+a.stage2_epochs+1):
        joint = epoch > a.stage1_epochs
        if epoch == a.stage1_epochs+1:
            for group in opt.param_groups:
                group["lr"] *= a.stage2_lr_mult
        model.train()
        jobs = epoch_jobs(train, mw, a, rng, joint)
        sums = torch.zeros(2, device=device)
        counts = [0, 0]
        start_time = perf_counter()
        for start in range(0, len(jobs), a.grad_accum):
            group = jobs[start:start+a.grad_accum]
            opt.zero_grad(set_to_none=True)
            for paired, ix in group:
                loss = loss_fn(paired, ix)
                (loss/len(group)).backward()
                sums[int(paired)] += loss.detach()
                counts[int(paired)] += 1
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
        losses = sums.tolist()
        history.append(evaluate(epoch, 2 if joint else 1,
                                dict(global_train_loss=losses[0]/counts[0], global_batches=counts[0],
                                     mw_train_loss=losses[1]/counts[1] if counts[1] else None,
                                     mw_batches=counts[1], train_seconds=perf_counter()-start_time)))
    return history


if __name__ == "__main__":
    main()
