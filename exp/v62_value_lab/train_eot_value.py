"""Train a value-only checkpoint while preserving reader and policy weights."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.eot_mask import EOT_MASK_MODES
from .build_eot_corpus import FORBID, load_raw_corpus, seed_ranges
from .common import FROZEN, TOKENIZER, batches, global_metrics, load_pt, predict, restore_oov, value_logits, write_json


def set_scope(model, scope):
    model.requires_grad_(False)
    model.value_head.requires_grad_(True)
    if model.macro_value_head is not None:
        model.macro_value_head.requires_grad_(True)
        model.macro_res_scale.requires_grad_(True)
    if scope != "value_head":
        model.norm.requires_grad_(True)
        blocks = model.game_blocks if scope == "all_game" else model.game_blocks[-int(scope[-1]):]
        blocks.requires_grad_(True)
    if scope == "all_game":
        for name in ("numeric", "src_card_proj", "tgt_card_proj", "card_scale",
                     "ent_proj", "src_ent_proj", "tgt_ent_proj"):
            getattr(model, name).requires_grad_(True)
    assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith(FROZEN))


def paired_losses(va, vb, pa, pb, weights, kind, temp=1.0):
    soft = (F.binary_cross_entropy_with_logits(va, pa, reduction="none") +
            F.binary_cross_entropy_with_logits(vb, pb, reduction="none")) / 2
    diff = va.sigmoid()-vb.sigmoid()
    target = pa-pb
    if kind == "prob_mse":
        pair = (diff-target).square()
    elif kind == "prob_huber":
        pair = F.smooth_l1_loss(diff, target, reduction="none")
    elif kind == "logit_bce":
        pair = F.binary_cross_entropy_with_logits((va-vb)/temp, .5 + .5*target, reduction="none")
    else:
        raise ValueError(f"Unknown pair loss: {kind}")
    return (soft*weights).sum()/weights.sum().clamp_min(1e-12), (pair*weights).sum()/weights.sum().clamp_min(1e-12)


def _load_global(path, tok):
    if path is None:
        return None
    return _validate_global(load_pt(path), tok, path)


def _validate_global(data, tok, path):
    data = restore_oov(data, tok)
    if not data["steps"] or len(data["steps"]) != len(data["y"]):
        raise ValueError(f"Empty or malformed corpus: {path}")
    data["y"] = torch.as_tensor(data["y"], dtype=torch.float32)
    if data["y"].ndim != 1 or not torch.isfinite(data["y"]).all() or (
            (data["y"] < 0) | (data["y"] > 1)).any():
        raise ValueError(f"Invalid labels: {path}")
    return data


def _load_mw(path, tok):
    if path is None:
        return None
    data = restore_oov(load_pt(path), tok)
    n = len(data["steps_a"])
    if not n or any(len(data[k]) != n for k in ("steps_b", "p_a", "p_b", "weights", "seeds", "n_worlds")):
        raise ValueError(f"Malformed multiworld corpus: {path}")
    for k in ("p_a", "p_b", "weights"):
        data[k] = torch.as_tensor(data[k], dtype=torch.float32)
        if data[k].shape != (n,) or not torch.isfinite(data[k]).all():
            raise ValueError(f"Nonfinite multiworld {k}")
    if any(((data[k] < 0) | (data[k] > 1)).any() for k in ("p_a", "p_b")):
        raise ValueError("Invalid multiworld probability")
    if (data["weights"] < 0).any() or not data["weights"].sum() > 0:
        raise ValueError("Invalid multiworld weights")
    return data


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("init-ckpt", "out-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("init-value-from", "train-pt", "val-pt", "mw-pt", "mw-val-pt", "tokenizer"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--raw-inputs", nargs="+")
    p.add_argument("--mask-mode", choices=EOT_MASK_MODES, default="keep_curr_turn")
    p.add_argument("--val-frac", type=float, default=.05)
    p.add_argument("--encode-workers", type=int, default=10)
    p.add_argument("--forbid-seed-ranges", default=FORBID)
    p.add_argument("--forbid-seeds-from", type=Path, nargs="+", default=[])
    p.add_argument("--save-val-pt", type=Path)
    p.add_argument("--save-best-only", action="store_true")
    p.add_argument("--train-scope", choices=("value_head", "last2", "last4", "all_game"), default="all_game")
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--zero-init-res-head", action="store_true")
    p.add_argument("--mw-pair-loss", choices=("prob_mse", "prob_huber", "logit_bce"), default="prob_mse")
    for name, default in (
        ("value-dropout", -1.), ("macro-skip-hidden", 0), ("macro-pretrain-epochs", 0),
        ("macro-pretrain-lr", 1e-3), ("macro-pretrain-min-lr", 1e-4),
        ("macro-res-init", .25), ("macro-patience", 3), ("res-l2", 0.),
        ("epochs", 3), ("lr", 1e-5), ("min-lr", 1e-6), ("warmup-frac", .05),
        ("weight-decay", .02), ("grad-clip", 1.), ("batch-size", 128),
        ("max-batch-tokens", 28000), ("grad-accum", 1), ("seed", 1219),
        ("mw-soft-weight", 1.), ("mw-pair-weight", 2.), ("mw-anchor-batches", 1),
        ("mw-epochs", 0), ("mw-temp", 1.)):
        p.add_argument("--"+name, type=type(default), default=default)
    a = p.parse_args(argv)
    global_data = bool(a.train_pt or a.raw_inputs)
    if (not global_data and not a.mw_pt) or bool(a.train_pt) != bool(a.val_pt) or (a.raw_inputs and a.train_pt):
        p.error("Provide train/val together, --raw-inputs instead, or --mw-pt without global data")
    if a.save_val_pt and not a.raw_inputs:
        p.error("--save-val-pt requires --raw-inputs")
    if a.raw_inputs:
        if not 0 < a.val_frac < 1 or a.encode_workers < 1:
            p.error("Invalid raw corpus split fraction or workers")
        try:
            seed_ranges(a.forbid_seed_ranges)
        except ValueError as exc:
            p.error(str(exc))
        a.tokenizer = a.tokenizer or TOKENIZER
    if a.mw_epochs and not a.mw_pt:
        p.error("--mw-epochs requires --mw-pt")
    if not global_data and not a.mw_epochs:
        p.error("Multiworld-only training requires --mw-epochs > 0")
    if a.macro_pretrain_epochs and (not a.macro_skip_hidden or not global_data):
        p.error("Macro pretraining requires a macro head and global train/val")
    if (min(a.batch_size, a.max_batch_tokens, a.grad_accum, a.macro_patience) < 1 or
            min(a.epochs, a.mw_epochs, a.mw_anchor_batches, a.macro_skip_hidden, a.macro_pretrain_epochs) < 0 or
            not 0 <= a.warmup_frac <= 1 or not 0 < a.min_lr <= a.lr or a.mw_temp <= 0 or
            not 0 < a.macro_pretrain_min_lr <= a.macro_pretrain_lr or
            a.grad_clip <= 0 or min(a.res_l2, a.mw_soft_weight, a.mw_pair_weight, a.weight_decay) < 0 or
            not (a.value_dropout < 0 or 0 <= a.value_dropout < 1)):
        p.error("Invalid training hyperparameters")
    return a


def main(argv=None):
    a = parse_args(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    init, tok = load_v62(a.init_ckpt, a.tokenizer)
    if not isinstance(init, V622Model):
        raise TypeError("Expected V622Model checkpoint")
    original = {k: v.detach().clone() for k, v in init.state_dict().items() if k.startswith(FROZEN)}
    corpus_summary = None
    if a.raw_inputs:
        train, val, corpus_summary = load_raw_corpus(a.raw_inputs, a.tokenizer, a.mask_mode,
            val_frac=a.val_frac, max_events=init.config.max_events, workers=a.encode_workers,
            forbid_seed_ranges=a.forbid_seed_ranges, forbid_seeds_from=a.forbid_seeds_from)
        train = _validate_global(train, tok, "raw train")
        val = _validate_global(val, tok, "raw val")
    else:
        train, val = (_load_global(p, tok) for p in (a.train_pt, a.val_pt))
    mw, mw_val = (_load_mw(p, tok) for p in (a.mw_pt, a.mw_val_pt))
    cfg = replace(init.config, macro_skip_hidden=a.macro_skip_hidden or getattr(init.config, "macro_skip_hidden", 0))
    if a.value_dropout >= 0:
        cfg.value_dropout = a.value_dropout
    if train and "max_events" in train:
        cfg.max_events = train["max_events"]
        if val.get("max_events", cfg.max_events) != cfg.max_events or val.get("mask_mode") != train.get("mask_mode"):
            raise ValueError("Train/val encoding mismatch")
    for data in (train, val, mw, mw_val):
        if data:
            for key, value in data.get("encoding", {}).items():
                if getattr(cfg, key) != value:
                    raise ValueError(f"Checkpoint/corpus encoding mismatch: {key}")
    train_seeds = {int(s) for data in (train, mw) if data for s in data.get("seeds", [])}
    val_seeds = {int(s) for data in (val, mw_val) if data for s in data.get("seeds", [])}
    if train_seeds & val_seeds:
        raise ValueError("Training and validation seed overlap")
    if a.save_val_pt and not a.save_val_pt.exists():
        a.save_val_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(val, a.save_val_pt)
    model = V622Model(cfg)
    state = init.state_dict()
    dest = model.state_dict()
    matching = {k: v for k, v in state.items() if k in dest and v.shape == dest[k].shape}
    missing, unexpected = model.load_state_dict(matching, strict=False)
    if unexpected or any(not k.startswith(("macro_value_head.", "macro_res_scale")) for k in missing):
        raise ValueError(f"Checkpoint architecture mismatch: {missing}, {unexpected}")
    del init, state, matching, dest
    if a.init_value_from:
        donor, _ = load_v62(a.init_value_from, a.tokenizer)
        dest = model.state_dict()
        for k, v in donor.state_dict().items():
            if not k.startswith(FROZEN) and k in dest and dest[k].shape == v.shape:
                dest[k] = v
        model.load_state_dict(dest)
        del donor, dest
    device = torch.device(a.device)
    model.to(device)
    set_scope(model, a.train_scope)
    model.build_card_cache(tok, allow_train=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    meta["forbid_seeds_from"] = list(map(str, a.forbid_seeds_from))
    meta["corpus_summary"] = corpus_summary
    if train:
        meta["train_mask_mode"] = train.get("mask_mode")
        meta["mask_mode"] = train.get("mask_mode")
        meta["train_tokenizer_sha256"] = train.get("tokenizer_sha256")
    elif mw:
        meta["mask_mode"] = mw.get("mask_mode")
    tokenizer_path = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))
    history = []
    best, best_epoch = math.inf, None

    def save(name, epoch):
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        for key, old in original.items():
            if not torch.equal(weights[key], old):
                raise AssertionError(f"Frozen parameter changed: {key}")
        torch.save(dict(version=cfg.version, config=asdict(cfg), model=weights,
                        tokenizer_path=tokenizer_path, vlab_meta=dict(meta, epoch=epoch)),
                   a.out_dir / name)

    def logits(steps):
        residuals = []
        hook = (model.value_head.register_forward_hook(lambda _m, _i, out: residuals.append(out.flatten()))
                if model.macro_value_head is not None and a.res_l2 else None)
        try:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=a.bf16 and device.type == "cuda"):
                v = value_logits(model, tok, steps, device)
        finally:
            if hook is not None:
                hook.remove()
        penalty = ((model.macro_res_scale.float()*residuals[0].float()).square().mean()*a.res_l2
                   if residuals else v.new_zeros(()))
        return v, penalty

    def global_loss(data, ix):
        v, penalty = logits([data["steps"][i] for i in ix])
        return F.binary_cross_entropy_with_logits(v, data["y"][ix].to(device)) + penalty

    def mw_loss(data, ix):
        va, ra = logits([data["steps_a"][i] for i in ix])
        vb, rb = logits([data["steps_b"][i] for i in ix])
        soft, pair = paired_losses(va, vb, *(data[k][ix].to(device) for k in ("p_a", "p_b", "weights")),
                                   a.mw_pair_loss, a.mw_temp)
        return a.mw_soft_weight*soft + a.mw_pair_weight*pair + (ra+rb)/2

    @torch.no_grad()
    def evaluate(epoch, checkpoint=None):
        nonlocal best, best_epoch
        model.eval()
        result = dict(epoch=epoch)
        if val:
            v = predict(model, tok, val["steps"], device, a.batch_size, a.max_batch_tokens)
            result.update(global_metrics(v, val["y"]))
        if mw_val or (not val and mw):
            data = mw_val or mw
            va, vb = (predict(model, tok, data[k], device, a.batch_size, a.max_batch_tokens)
                      for k in ("steps_a", "steps_b"))
            soft, pair = paired_losses(va, vb, data["p_a"], data["p_b"], data["weights"], a.mw_pair_loss, a.mw_temp)
            result["mw_val"] = dict(soft=float(soft), pair=float(pair),
                                    loss=float(a.mw_soft_weight*soft+a.mw_pair_weight*pair))
        criterion = result.get("bce", 0.) + result.get("mw_val", {}).get("loss", 0.)
        history.append(result)
        with (a.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, allow_nan=False)+"\n")
        print(json.dumps(result), flush=True)
        if not a.save_best_only:
            save(checkpoint if checkpoint is not None else f"epoch{epoch}.pt", epoch)
        if criterion < best:
            best, best_epoch = criterion, epoch
            save("best.pt", epoch)

    (a.out_dir / "metrics.jsonl").write_text("", encoding="utf-8")
    evaluate(0)
    if a.macro_pretrain_epochs:
        model.requires_grad_(False)
        head = model.macro_value_head.requires_grad_(True)
        opt = torch.optim.AdamW(head.parameters(), lr=a.macro_pretrain_lr, weight_decay=a.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.macro_pretrain_epochs,
                                                              eta_min=a.macro_pretrain_min_lr)
        macro_best, stale, snapshot = math.inf, 0, None
        for epoch in range(a.macro_pretrain_epochs):
            head.train()
            indices = torch.randperm(len(train["y"]))
            for ix in indices.split(a.batch_size):
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(head(train["dense128"][ix].to(device)).flatten(),
                                                           train["y"][ix].to(device))
                loss.backward()
                opt.step()
            scheduler.step()
            head.eval()
            with torch.no_grad():
                pv = torch.cat([head(d.to(device)).flatten().cpu() for d in val["dense128"].split(a.batch_size)])
                bce = float(F.binary_cross_entropy_with_logits(pv, val["y"]))
            if bce < macro_best:
                macro_best, stale = bce, 0
                snapshot = {k: v.detach().clone() for k, v in head.state_dict().items()}
            else:
                stale += 1
                if stale >= a.macro_patience:
                    break
        head.load_state_dict(snapshot)
        with torch.no_grad():
            model.macro_res_scale.fill_(a.macro_res_init)
            if a.zero_init_res_head:
                model.value_head[-1].weight.zero_()
                model.value_head[-1].bias.zero_()
        set_scope(model, a.train_scope)
        meta["macro_pretrain_best_bce"] = macro_best
        if not a.epochs and not a.mw_epochs:
            evaluate("macro_pretrain", "macro_pretrain.pt")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    def shuffled(data, key):
        order = list(range(len(data[key])))
        rng.shuffle(order)
        return list(batches(data[key], a.batch_size, a.max_batch_tokens, order))

    def epoch_jobs(paired):
        anchors = shuffled(train, "steps") if train else []
        if not paired:
            return [(False, ix) for ix in anchors]
        jobs, anchor_index = [], 0
        # Bound both sides of each pair using the longer endpoint.
        endpoints = [max((s, t), key=lambda x: x.value_pos) for s, t in zip(mw["steps_a"], mw["steps_b"])]
        order = list(range(len(endpoints)))
        rng.shuffle(order)
        for ix in batches(endpoints, a.batch_size, max(1, a.max_batch_tokens//2), order):
            jobs.append((True, ix))
            for _ in range(a.mw_anchor_batches if anchors else 0):
                jobs.append((False, anchors[anchor_index % len(anchors)]))
                anchor_index += 1
        return jobs

    plans = [epoch_jobs(False) for _ in range(a.epochs) if train]
    plans.extend(epoch_jobs(True) for _ in range(a.mw_epochs))
    updates = sum(math.ceil(len(plan)/a.grad_accum) for plan in plans)
    warmup = int(updates*a.warmup_frac)
    def lr_scale(step):
        if warmup and step < warmup:
            return (step+1)/warmup
        progress = min(1., max(0., (step-warmup)/max(1, updates-warmup)))
        return a.min_lr/a.lr + (1-a.min_lr/a.lr)*(1+math.cos(math.pi*progress))/2
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    for epoch, plan in enumerate(plans, 1):
        model.train()
        for start in range(0, len(plan), a.grad_accum):
            group = plan[start:start+a.grad_accum]
            opt.zero_grad(set_to_none=True)
            for paired, ix in group:
                loss = mw_loss(mw, ix) if paired else global_loss(train, ix)
                (loss/len(group)).backward()
            torch.nn.utils.clip_grad_norm_(params, a.grad_clip, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
        evaluate(epoch)
    if not a.save_best_only:
        save("final.pt", len(plans))
    summary = dict(config=meta, best_loss=best, best_epoch=best_epoch, epochs=history,
                   mask_mode=meta["mask_mode"], corpus_summary=corpus_summary)
    write_json(a.out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
