"""Train a decoupled policy transformer on paired continuation outcomes."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from exp.v62.encoder_v2 import collate_steps_v2
from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.train_pol_kl import paths
from .common import batches, load_pt, restore_oov, write_json

POLICY_FROZEN = ("reader.", "value_head.", "q_head.", "macro_value_head.", "macro_res_scale")


def set_scope(model, scope):
    model.requires_grad_(False)
    model.policy_head.requires_grad_(True)
    if scope != "policy_head":
        model.norm.requires_grad_(True)
        blocks = model.game_blocks if scope == "all_game" else model.game_blocks[-int(scope[-1]):]
        blocks.requires_grad_(True)
    if scope == "all_game":
        for name in ("numeric", "src_card_proj", "tgt_card_proj", "card_scale", "ent_proj", "src_ent_proj", "tgt_ent_proj"):
            getattr(model, name).requires_grad_(True)
    assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith(POLICY_FROZEN))


def load_pairs(path, tok, cfg):
    data = restore_oov(load_pt(path), tok)
    n = len(data["steps"])
    if not n:
        raise ValueError(f"Empty policy corpus: {path}")
    for key in ("p_a", "p_b", "weights", "seeds", "idx_a", "idx_b"):
        dtype = torch.float32 if key in ("p_a", "p_b", "weights") else torch.long
        data[key] = torch.as_tensor(data[key], dtype=dtype)
        if data[key].shape != (n,) or not torch.isfinite(data[key]).all():
            raise ValueError(f"Malformed policy {key}: {path}")
    if any(((data[k] < 0) | (data[k] > 1)).any() for k in ("p_a", "p_b")):
        raise ValueError(f"Invalid pair probabilities: {path}")
    if (data["weights"] < 0).any() or not data["weights"].sum() > 0:
        raise ValueError(f"Invalid pair weights: {path}")
    for step, ia, ib in zip(data["steps"], data["idx_a"], data["idx_b"]):
        if not 0 <= ia < len(step.action_pos) or not 0 <= ib < len(step.action_pos) or ia == ib:
            raise ValueError(f"Invalid pair action indices: {path}")
    for key, value in data.get("encoding", {}).items():
        if getattr(cfg, key) != value:
            raise ValueError(f"Checkpoint/corpus encoding mismatch: {key}")
    return data


def load_anchor(files, tok, max_rows, rng):
    steps = []
    for path in sorted(paths(files)):
        buf = load_pt(path)
        data = restore_oov(dict(steps=[r[0] for r in buf["rows"]], oov=buf.get("oov", {})), tok)
        steps.extend(s for s in data["steps"] if len(s.action_pos) > 0)
    if not steps:
        raise ValueError("No usable anchor steps")
    if len(steps) > max_rows:
        steps = rng.sample(steps, max_rows)
    return dict(steps=steps)


def rank_terms(logits, data, ix, a):
    pa, pb, row_w, ia, ib = (data[k][ix].to(logits.device) for k in ("p_a", "p_b", "weights", "idx_a", "idx_b"))
    row = torch.arange(len(ix), device=logits.device)
    diff = logits[row, ia] - logits[row, ib]
    delta = pa - pb
    if a.loss_type == "weighted_bce":
        w = delta.abs().pow(a.weight_power) * row_w * (delta.abs() >= a.min_delta)
        loss = F.softplus(-torch.sign(delta) * diff)
    else:
        w = row_w
        loss = F.binary_cross_entropy_with_logits(diff, .5 + .5*delta, reduction="none")
    return (w*loss).sum(), w.sum(), diff, delta, pa, pb


def ref_kl(ref_lp, cur_lp):
    return (ref_lp.exp() * (ref_lp - cur_lp).masked_fill(ref_lp.isneginf(), 0)).sum(-1)


def eligible(metrics, a):
    return metrics["val_kl_init"] <= a.max_kl_to_init


def rail_tripped(metrics, a):
    return a.max_kl_to_init > 0 and metrics["val_kl_init"] > 2*a.max_kl_to_init


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("init-ckpt", "train-pt", "val-pt", "out-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--anchor-buf", type=Path, nargs="+")
    p.add_argument("--train-scope", choices=("policy_head", "last2", "last4", "all_game"), default="last4")
    p.add_argument("--loss-type", choices=("weighted_bce", "soft_bt"), default="weighted_bce")
    p.add_argument("--select-by", choices=("rank_loss", "eu_pp"), default="rank_loss")
    p.add_argument("--save-best-only", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    for key, default in dict(anchor_max_rows=4096, anchor_kl_weight=.5, anchor_batches=1,
                             epochs=12, lr=1e-5, min_lr=1e-6, warmup_frac=.05, weight_decay=.02,
                             grad_clip=1., batch_size=64, max_batch_tokens=28000, grad_accum=1,
                             logit_scale=0., min_delta=0., weight_power=1., ref_kl_weight=.5,
                             val_preserve_weight=0., max_kl_to_init=.05, seed=1222).items():
        p.add_argument("--"+key.replace("_", "-"), type=type(default), default=default)
    a = p.parse_args(argv)
    numeric = (a.lr, a.min_lr, a.warmup_frac, a.weight_decay, a.grad_clip, a.logit_scale,
               a.min_delta, a.weight_power, a.ref_kl_weight, a.val_preserve_weight, a.anchor_kl_weight, a.max_kl_to_init)
    if (not all(math.isfinite(v) for v in numeric) or min(numeric) < 0 or
            min(a.batch_size, a.max_batch_tokens, a.grad_accum, a.anchor_max_rows) < 1 or
            min(a.epochs, a.anchor_batches) < 0 or not 0 < a.min_lr <= a.lr or a.grad_clip <= 0 or
            not 0 <= a.warmup_frac <= 1 or a.min_delta > 1):
        p.error("Invalid training hyperparameters")
    return a


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    if not isinstance(model, V622Model):
        raise TypeError("Expected V622Model checkpoint")
    cfg = model.config
    train, val = (load_pairs(p, tok, cfg) for p in (a.train_pt, a.val_pt))
    if set(train["seeds"].tolist()) & set(val["seeds"].tolist()):
        raise ValueError("Training and validation seed overlap")
    anchor = load_anchor(a.anchor_buf, tok, a.anchor_max_rows, rng) if a.anchor_buf else None
    set_scope(model, a.train_scope)
    original = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if n.startswith(POLICY_FROZEN)}
    device = torch.device(a.device)
    model.to(device)
    model.build_card_cache(tok, allow_train=True)
    scale = a.logit_scale or (30. if cfg.dueling_advantage else 1.)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    meta.update(logit_scale=scale, anchor_buf=list(map(str, a.anchor_buf or [])))
    tokenizer_path = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))

    def forward(data, ix):
        batch = collate_steps_v2([data["steps"][i] for i in ix], tok, device=device, use_cache=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
            raw, value = model(batch)
        return raw.float()*scale, value.float()

    def indices(data, order=None):
        return batches(data["steps"], a.batch_size, a.max_batch_tokens, order)

    @torch.no_grad()
    def reference(data):
        model.eval()
        lp, values = [], []
        for ix in indices(data):
            logits, value = forward(data, ix)
            logs = F.log_softmax(logits, -1).cpu()
            lp.extend(logs[j, :len(data["steps"][i].action_pos)].clone() for j, i in enumerate(ix))
            values.append(value.cpu())
        data["ref_lp"], data["ref_val"] = lp, torch.cat(values)

    def ref_batch(data, ix, logits, value):
        ref = pad_sequence([data["ref_lp"][i] for i in ix], batch_first=True, padding_value=-torch.inf).to(device)
        ref_val = data["ref_val"][ix].to(device)
        kl = ref_kl(ref, F.log_softmax(logits, -1))
        return kl, ref, ref_val

    for data in (train, val, anchor):
        if data is not None:
            reference(data)

    def loss(data, ix, paired):
        logits, value = forward(data, ix)
        kl, _, ref_val = ref_batch(data, ix, logits, value)
        total = (a.ref_kl_weight if paired else a.anchor_kl_weight)*kl.mean()
        if a.val_preserve_weight:
            total = total + a.val_preserve_weight*F.mse_loss(value, ref_val)
        if paired:
            numerator, denominator, *_ = rank_terms(logits, data, ix, a)
            total = total + numerator/denominator.clamp_min(1e-12)
        return total

    @torch.no_grad()
    def metrics(epoch):
        model.eval()
        rank_sum = rank_weight = acc_sum = acc_weight = sig_sum = sig_count = 0.
        rows = []
        for ix in indices(val):
            logits, value = forward(val, ix)
            kl, ref, ref_val = ref_batch(val, ix, logits, value)
            num, den, diff, delta, pa, pb = rank_terms(logits, val, ix, a)
            pick_a = diff >= 0
            correct = pick_a == (delta > 0)
            sig = delta.abs() >= .125
            rank_sum += float(num)
            rank_weight += float(den)
            acc_sum += float((correct*delta.abs()).sum())
            acc_weight += float(delta.abs().sum())
            sig_sum += float((correct & sig).sum())
            sig_count += float(sig.sum())
            rows.append(torch.stack((100*(torch.where(pick_a, pa, pb)-(pa+pb)/2), kl,
                                     (logits.argmax(-1) == ref.argmax(-1)).float(), (value-ref_val).abs()), 1).cpu())
        eu, kl, agree, mae = torch.cat(rows).mean(0).tolist()
        result = dict(epoch=epoch, val_rank_loss=rank_sum/max(rank_weight, 1e-12),
                      val_pair_acc_w=acc_sum/acc_weight if acc_weight else None,
                      val_pair_acc_sig=sig_sum/sig_count if sig_count else None, val_eu_pp=eu,
                      val_kl_init=max(kl, 0.), val_top1_agree=agree, val_v_mae=mae)
        if anchor is not None:
            drifts = []
            for ix in indices(anchor):
                logits, value = forward(anchor, ix)
                drifts.append(ref_batch(anchor, ix, logits, value)[0].cpu())
            result["anchor_kl_init"] = max(float(torch.cat(drifts).mean()), 0.)
        return result

    def save(name, epoch):
        for n, p in model.named_parameters():
            if n in original and not torch.equal(p.detach().cpu(), original[n]):
                raise AssertionError(f"Frozen parameter changed: {n}")
        torch.save(dict(version=cfg.version, config=asdict(cfg), model=model.state_dict(),
                        tokenizer_path=tokenizer_path, pol_meta=dict(meta, epoch=epoch)), a.out_dir / name)

    history = []
    best, best_epoch = math.inf, None
    (a.out_dir / "metrics.jsonl").write_text("", encoding="utf-8")

    def evaluate(epoch):
        nonlocal best, best_epoch
        record = metrics(epoch)
        record["val_eu_gain_vs_init_pp"] = record["val_eu_pp"] - (history[0]["val_eu_pp"] if history else record["val_eu_pp"])
        history.append(record)
        with (a.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        print(json.dumps(record), flush=True)
        criterion = record["val_rank_loss"] if a.select_by == "rank_loss" else -record["val_eu_pp"]
        if eligible(record, a) and criterion < best:
            best, best_epoch = criterion, epoch
            save("best.pt", epoch)
        if not a.save_best_only:
            save(f"epoch{epoch}.pt", epoch)
        return rail_tripped(record, a)

    def shuffled(data):
        order = list(range(len(data["steps"])))
        rng.shuffle(order)
        return list(indices(data, order))

    plans = []
    for _ in range(a.epochs):
        plan = []
        anchors = shuffled(anchor) if anchor is not None else []
        pos = 0
        for ix in shuffled(train):
            plan.append((True, ix))
            for _ in range(a.anchor_batches if anchors else 0):
                plan.append((False, anchors[pos % len(anchors)]))
                pos += 1
        plans.append(plan)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    updates = sum(math.ceil(len(plan)/a.grad_accum) for plan in plans)
    warmup = int(updates*a.warmup_frac)

    def lr_scale(step):
        if warmup and step < warmup:
            return (step+1)/warmup
        progress = min(1., max(0., (step-warmup)/max(1, updates-warmup)))
        return a.min_lr/a.lr + (1-a.min_lr/a.lr)*(1+math.cos(math.pi*progress))/2

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    stopped = evaluate(0)
    for epoch, plan in enumerate(plans, 1):
        if stopped:
            break
        # Keep pointer IDs and frozen value dropout identical to the cached reference.
        # Eval mode does not disable gradients.
        model.eval()
        for start in range(0, len(plan), a.grad_accum):
            group = plan[start:start+a.grad_accum]
            opt.zero_grad(set_to_none=True)
            for paired, ix in group:
                (loss(train if paired else anchor, ix, paired)/len(group)).backward()
            torch.nn.utils.clip_grad_norm_(params, a.grad_clip, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
        stopped = evaluate(epoch)
    if not a.save_best_only:
        save("final.pt", history[-1]["epoch"])
    summary = dict(config=meta, best_epoch=best_epoch, best_metric=(best if a.select_by == "rank_loss" else -best)
                   if best_epoch is not None else None, stopped_early=stopped, epochs=history)
    write_json(a.out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
