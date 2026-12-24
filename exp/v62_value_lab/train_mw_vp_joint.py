"""Train shared-backbone value and policy heads on multiworld and EOT data."""

import argparse
from dataclasses import asdict
from itertools import cycle
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from exp.v62.encoder_v2 import CompactStep, collate_steps_v2
from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.train_pol_kl import paths, visited_kl
from exp.v62.train_selfsearch_offline import kl_rows, masked_logp
from .common import batches, global_metrics, load_pt, predict, restore_oov, value_logits, write_json
from .train_eot_value import _load_global, _load_mw, paired_losses
from .train_mw_policy import load_pairs, rank_terms, ref_kl

JOINT_FROZEN = ("reader.", "q_head.")


def set_scope(model, scope):
    model.requires_grad_(False)
    model.policy_head.requires_grad_(True)
    model.value_head.requires_grad_(True)
    if model.macro_value_head is not None:
        model.macro_value_head.requires_grad_(True)
        model.macro_res_scale.requires_grad_(True)
    if scope != "heads":
        model.norm.requires_grad_(True)
        blocks = model.game_blocks if scope == "all_game" else model.game_blocks[-int(scope[-1]):]
        blocks.requires_grad_(True)
    if scope == "all_game":
        for name in ("numeric", "src_card_proj", "tgt_card_proj", "card_scale",
                     "ent_proj", "src_ent_proj", "tgt_ent_proj"):
            getattr(model, name).requires_grad_(True)
    assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith(JOINT_FROZEN))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("init-ckpt", "out-dir", "mw-value-val-pt", "mw-pol-val-pt"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("mw-value-pt", "mw-pol-pt"):
        p.add_argument("--"+name, type=Path, nargs="+", required=True)
    for name in ("ref-policy-ckpt", "tokenizer", "train-pt", "val-pt"):
        p.add_argument("--"+name, type=Path)
    for name in ("anchor-buf", "search-pol-buf", "search-pol-val-buf", "turn0-val-buf", "turn0-val-eval-buf"):
        p.add_argument("--"+name, type=Path, nargs="+")
    for name in ("mw-value-shard-weights", "mw-pol-shard-weights"):
        p.add_argument("--"+name, type=float, nargs="+")
    p.add_argument("--search-pol-mode", choices=("visited_kl", "completed_q"), default="visited_kl")
    p.add_argument("--cq-use-v-mix", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cq-norm", choices=("none", "minmax"), default="none")
    p.add_argument("--kl-guard-metric", choices=("pol", "anchor"), default="pol")
    p.add_argument("--train-scope", choices=("heads", "last2", "last4", "all_game"), default="all_game")
    p.add_argument("--mw-pair-loss", choices=("prob_mse", "prob_huber", "logit_bce"), default="prob_mse")
    p.add_argument("--loss-type", choices=("weighted_bce", "soft_bt"), default="weighted_bce")
    p.add_argument("--save-best-only", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    for key, default in dict(
            global_epochs=0, joint_epochs=10, global_anchor_every=2, mw_anchor_batches=2,
            pol_batches_per_mw=1, anchor_kl_batches=1, anchor_max_rows=4096,
            global_val_weight=1., mw_soft_weight=.25, mw_pair_weight=6., mw_temp=1.,
            pol_rank_weight=.5, pol_kl_weight=.5, anchor_kl_weight=.5, pol_select_weight=.1,
            search_pol_weight=0., search_pol_tau=.04, search_pol_batches=1, search_pol_max_rows=0,
            cq_c_visit=10., cq_c_scale=1., cq_norm_eps=.01, search_ref_kl_weight=0.,
            turn0_val_weight=0., turn0_batches=0,
            logit_scale=0., min_delta=0., weight_power=1.,
            lr=8e-6, min_lr=1e-6, warmup_frac=.05, weight_decay=.02, grad_clip=1.,
            batch_size=64, val_batch_size=128, max_batch_tokens=28000, grad_accum=1,
            max_kl_to_init=.05, seed=1222).items():
        p.add_argument("--"+key.replace("_", "-"), type=type(default), default=default)
    a = p.parse_args(argv)
    if bool(a.train_pt) != bool(a.val_pt) or (a.global_epochs and not a.train_pt):
        p.error("Provide --train-pt and --val-pt together; both are required for global epochs")
    if a.kl_guard_metric == "anchor" and not a.anchor_buf:
        p.error("--kl-guard-metric anchor requires --anchor-buf")
    numeric = (v for v in vars(a).values() if isinstance(v, float))
    if (not all(math.isfinite(v) and v >= 0 for v in numeric) or
            min(a.batch_size, a.val_batch_size, a.max_batch_tokens, a.grad_accum,
                a.anchor_max_rows, a.global_anchor_every) < 1 or
            min(a.global_epochs, a.joint_epochs, a.mw_anchor_batches,
                a.pol_batches_per_mw, a.anchor_kl_batches, a.search_pol_batches,
                a.search_pol_max_rows, a.turn0_batches) < 0 or
            not 0 < a.min_lr <= a.lr or a.grad_clip <= 0 or a.mw_temp <= 0 or
            min(a.search_pol_tau, a.cq_c_scale, a.cq_norm_eps) <= 0 or a.warmup_frac > 1 or a.min_delta > 1):
        p.error("Invalid training hyperparameters")
    for files, weights in ((a.mw_value_pt, a.mw_value_shard_weights), (a.mw_pol_pt, a.mw_pol_shard_weights)):
        try:
            validate_shard_weights(files, weights)
        except ValueError as exc:
            p.error(str(exc))
    return a


def verify_encoding(data, cfg):
    for key, value in data.get("encoding", {}).items():
        if getattr(cfg, key, None) != value:
            raise ValueError(f"Checkpoint/corpus encoding mismatch: {key}")


def seed_set(datasets):
    result = set()
    for data in datasets:
        if data is not None:
            n = len(data["steps"] if "steps" in data else data["steps_a"])
            if "seeds" not in data or len(data["seeds"]) != n:
                raise ValueError("Missing or malformed corpus seeds")
            result.update(int(s) for s in data["seeds"])
    return result


def validate_shard_weights(files, weights):
    if weights is not None and (len(weights) != len(files) or
            not all(math.isfinite(w) and w >= 0 for w in weights) or not any(w > 0 for w in weights)):
        raise ValueError("Shard weights must match shard count, be finite and nonnegative, and sum to > 0")


def load_multiworld(files, tok, cfg, policy=False, shard_weights=None):
    validate_shard_weights(files, shard_weights)
    step_keys = ("steps",) if policy else ("steps_a", "steps_b")
    tensor_keys = ("p_a", "p_b", "weights") + (("seeds", "idx_a", "idx_b") if policy else ())
    parts = []
    for i, path in enumerate(files):
        part = load_pairs(path, tok, cfg) if policy else _load_mw(path, tok)
        verify_encoding(part, cfg)
        if shard_weights is not None:
            part["weights"] = part["weights"] * shard_weights[i]
        parts.append(part)
    if len(parts) == 1:
        return parts[0]
    result = {k: [item for part in parts for item in part[k]] for k in step_keys}
    result.update({k: torch.cat([part[k] for part in parts]) for k in tensor_keys})
    if not policy:
        for k in ("seeds", "n_worlds"):
            columns = [part[k] for part in parts]
            result[k] = (torch.cat([torch.as_tensor(column) for column in columns])
                         if any(torch.is_tensor(column) for column in columns)
                         else [item for column in columns for item in column])
    # Keep all encoding declarations, including those only present in later shards.
    result["encoding"] = {k: v for part in parts for k, v in part.get("encoding", {}).items()}
    return result


def buffer_seeds(buf):
    seeds = set()

    def add_seed(seed):
        if seed is not None:
            seeds.add(int(seed))

    def add_seeds(values):
        if values is not None:
            for seed in values:
                add_seed(seed)

    def add_meta(meta):
        if isinstance(meta, dict):
            add_seed(meta.get("seed"))
            add_seeds(meta.get("seeds"))
            for key in ("turn0", "eot", "step"):
                add_meta(meta.get(key))
        elif isinstance(meta, (list, tuple)):
            for item in meta:
                add_meta(item)

    add_seeds(buf.get("seeds"))
    meta = buf.get("meta")
    if isinstance(meta, dict):
        add_meta(meta)
    elif meta is not None:
        for item in meta:
            add_meta(item)
    for key in ("rows", "turn0"):
        for row in buf.get(key, ()):
            add_seed(getattr(row[0], "seed", None))
            if len(row) > 1 and isinstance(row[-1], dict):
                add_meta(row[-1])
    return seeds


def load_anchors(files, tok, cfg, max_rows, rng, seeds=None):
    steps = []
    for path in sorted(paths(files)):
        buf = load_pt(path)
        verify_encoding(buf, cfg)
        if seeds is not None:
            seeds.update(buffer_seeds(buf))
        data = restore_oov(dict(steps=[r[0] for r in buf["rows"]], oov=buf.get("oov", {})), tok)
        steps.extend(s for s in data["steps"] if len(s.action_pos) > 0)
    if not steps:
        raise ValueError("No usable anchor steps")
    return dict(steps=rng.sample(steps, max_rows) if len(steps) > max_rows else steps)


def turn0_paths(files):
    # Value buffers use a different filename from search buffers in run directories.
    return paths([p / "**" / "val_buf.pt" if p.is_dir() else p for p in files])


def load_turn0_rows(files, tok, cfg):
    steps, labels, seeds = [], [], set()
    for path in sorted(files):
        buf = load_pt(path)
        verify_encoding(buf, cfg)
        rows = buf.get("turn0", [])
        if any(len(r) not in (2, 3) or not isinstance(r[0], CompactStep) or
               (len(r) == 3 and not isinstance(r[2], dict)) for r in rows):
            raise ValueError(f"Malformed turn0 rows: {path}")
        seeds.update(buffer_seeds(buf))
        data = restore_oov(dict(steps=[r[0] for r in rows], oov=buf.get("oov", {})), tok)
        y = torch.as_tensor([r[1] for r in rows], dtype=torch.float64)
        if y.ndim != 1 or not torch.isfinite(y).all() or ((y < 0) | (y > 1)).any():
            raise ValueError(f"Invalid turn0 labels: {path}")
        steps.extend(data["steps"])
        labels.append(y.float())
    if not steps:
        raise ValueError("No usable turn0 rows")
    return dict(steps=steps, y=torch.cat(labels)), seeds


def load_search_rows(files, tok, cfg, return_visits=False, min_visited=2):
    rows, seeds = [], set()
    for path in sorted(files):
        buf = load_pt(path)
        verify_encoding(buf, cfg)
        seeds.update(buffer_seeds(buf))
        restore_oov(dict(steps=[r[0] for r in buf["rows"]], oov=buf.get("oov", {})), tok)
        meta = buf.get("meta")
        matched = isinstance(meta, list) and len(meta) == len(buf["rows"])
        for i, r in enumerate(buf["rows"]):
            step, q, vis = r[0], torch.as_tensor(r[6], dtype=torch.float32), torch.as_tensor(r[7], dtype=torch.bool)
            if q.shape != vis.shape or vis.shape != (len(step.action_pos),):
                raise ValueError(f"Action count mismatch in {path}")
            valid = torch.as_tensor(step.action_pos) >= 0
            visited = vis & valid
            finite_mask = visited if min_visited == 1 else vis
            if valid.sum() >= 2 and visited.sum() >= min_visited and torch.isfinite(q[finite_mask]).all():
                row = (step, q, vis)
                if return_visits:
                    counts = meta[i].get("visits") if matched and isinstance(meta[i], dict) else None
                    max_n = sum_n = int(visited.sum())
                    if isinstance(counts, (list, np.ndarray)):
                        max_n, sum_n = int(max(counts, default=0)), int(sum(counts))
                    row += (max_n, sum_n)
                rows.append(row)
    return rows, seeds


def search_dataset(rows, max_rows, rng):
    if not rows:
        raise ValueError("No usable search rows")
    if max_rows > 0 and len(rows) > max_rows:
        rows = rng.sample(rows, max_rows)
    steps, q, vis, *counts = zip(*rows)
    data = dict(steps=steps, q=q, vis=vis)
    if counts:
        data.update(max_n=torch.tensor(counts[0]), sum_n=torch.tensor(counts[1]))
    return data


def policy_logits(model, tok, data, ix, device, a, scale, return_action_pos=False):
    batch = collate_steps_v2([data["steps"][i] for i in ix], tok, device=device, use_cache=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
        raw, _ = model(batch)
    logits = raw.float()*scale
    return (logits, batch["action_pos"]) if return_action_pos else logits


def completed_q_loss(logits, ref_lp, q, valid, vis, max_n, sum_n, a):
    if ref_lp is None:
        raise ValueError("completed_q requires ref_lp")
    # Both current logits and cached reference log probabilities are already scaled.
    visited = valid & vis
    if max_n is None or sum_n is None:
        max_n = sum_n = visited.sum(-1)
    weights = masked_logp(ref_lp, valid).exp().masked_fill(~visited, 0.)
    mass = weights.sum(-1, keepdim=True)
    q = q.float().masked_fill(~visited, 0.)
    if a.cq_use_v_mix:
        mean = (weights*q).sum(-1, keepdim=True)/mass.clamp_min(1e-6)
        n = sum_n.float().reshape(-1, 1)
        mix = (mean*n/(1+n)).masked_fill(mass <= 1e-5, 0.)
        q = torch.where(visited, q, mix)
    if a.cq_norm == "minmax" and q.size(-1):
        empty = ~valid.any(-1, keepdim=True)
        lo = q.masked_fill(~valid, torch.inf).amin(-1, keepdim=True).masked_fill(empty, 0.)
        hi = q.masked_fill(~valid, -torch.inf).amax(-1, keepdim=True).masked_fill(empty, 0.)
        q = (q-lo)/(hi-lo).clamp_min(a.cq_norm_eps)
    sigma = (a.cq_c_visit + max_n.float().reshape(-1, 1))*a.cq_c_scale*q.masked_fill(~valid, 0.)
    loss = kl_rows(ref_lp.masked_fill(~valid, 0.) + sigma, logits, valid)
    return loss.masked_fill(~visited.any(-1) | (valid.sum(-1) < 2), 0.)


def search_visited_kl(logits, q, vis, tau):
    # Avoid all -inf softmax rows, including gradients through padding.
    enough = vis.sum(-1) >= 2
    result = logits.masked_fill(~vis, 0.).sum(-1)*0.
    result[enough] = visited_kl(logits[enough], q[enough], vis[enough], tau)
    return result


def search_reference(data, ix, logits):
    return pad_sequence([data["ref_lp"][i] for i in ix], batch_first=True,
                        padding_value=-torch.inf).to(logits.device)


def search_forward(model, tok, data, ix, device, a, scale, return_valid=False):
    model.eval()
    logits, action_pos = policy_logits(model, tok, data, ix, device, a, scale, return_action_pos=True)
    q = pad_sequence([data["q"][i] for i in ix], batch_first=True).to(device)
    valid = action_pos >= 0
    vis = pad_sequence([data["vis"][i] for i in ix], batch_first=True).to(device) & valid
    q = q.masked_fill(~vis, -torch.inf)
    if a.search_pol_mode == "completed_q":
        counts = [data[k][ix].to(device) if k in data else None for k in ("max_n", "sum_n")]
        loss = completed_q_loss(logits, search_reference(data, ix, logits), q, valid, vis, *counts, a)
    else:
        loss = search_visited_kl(logits, q, vis, a.search_pol_tau)
    result = (loss, logits, q, vis)
    return result + (valid,) if return_valid else result


def search_loss(model, tok, data, ix, device, a, scale):
    distill, logits, _, _ = search_forward(model, tok, data, ix, device, a, scale)
    loss = a.search_pol_weight*distill.mean()
    if a.search_ref_kl_weight > 0:
        kl, _ = reference_batch(data, ix, logits)
        loss = loss + a.search_ref_kl_weight*kl.mean()
    return loss


def search_good_mass(logits, q, valid, vis):
    visited = valid & vis
    best = q.masked_fill(~visited, -torch.inf).amax(-1, keepdim=True)
    good = visited & (q >= best - .01)
    return masked_logp(logits, valid).exp().masked_fill(~good, 0.).sum(-1)


def kl_guard(record, a):
    kl = record[a.kl_guard_metric+"_kl_ref"]
    return kl <= a.max_kl_to_init, a.max_kl_to_init > 0 and kl > 2.5*a.max_kl_to_init


@torch.no_grad()
def cache_reference(model, tok, data, device, a, scale, batch_size):
    model.eval()
    lp = []
    for ix in batches(data["steps"], batch_size, a.max_batch_tokens):
        logits, action_pos = policy_logits(model, tok, data, ix, device, a, scale, return_action_pos=True)
        valid = action_pos >= 0
        logs = F.log_softmax(logits.masked_fill(~valid.any(-1, keepdim=True), 0.), -1)
        if not torch.isfinite(logs[valid]).all():
            raise ValueError("Nonfinite reference policy")
        logs = logs.masked_fill(~valid, -torch.inf).cpu()
        lp.extend(logs[j, :len(data["steps"][i].action_pos)].clone() for j, i in enumerate(ix))
    data["ref_lp"] = lp


def reference_batch(data, ix, logits):
    ref = pad_sequence([data["ref_lp"][i] for i in ix], batch_first=True, padding_value=-torch.inf).to(logits.device)
    return ref_kl(ref, F.log_softmax(logits, -1)), ref


def epoch_plans(a, train, mw, pol, anchor, rng, search_pol=None, turn0_train=None):
    endpoints = [max((s, t), key=lambda x: x.value_pos) for s, t in zip(mw["steps_a"], mw["steps_b"])]

    def shuffled(steps, paired=False):
        order = list(range(len(steps)))
        rng.shuffle(order)
        limit = max(1, a.max_batch_tokens//2) if paired else a.max_batch_tokens
        return list(batches(steps, a.batch_size, limit, order))

    def side_jobs(data, kind):
        return cycle((kind, ix) for ix in shuffled(data["steps"])) if data is not None else iter(())

    plans = []
    for _ in range(a.global_epochs):
        jobs, anchors = [], side_jobs(anchor, "anchor")
        for i, ix in enumerate(shuffled(train["steps"]), 1):
            jobs.append(("global", ix))
            if anchor is not None and i % a.global_anchor_every == 0:
                jobs.append(next(anchors))
        plans.append(("global", jobs))
    for _ in range(a.joint_epochs):
        jobs = []
        side = [(train, "global", a.mw_anchor_batches), (pol, "policy", a.pol_batches_per_mw),
                (anchor, "anchor", a.anchor_kl_batches)]
        if search_pol is not None and (a.search_pol_weight > 0 or a.search_ref_kl_weight > 0) and a.search_pol_batches > 0:
            side.append((search_pol, "search_pol", a.search_pol_batches))
        if turn0_train is not None and a.turn0_val_weight > 0 and a.turn0_batches > 0:
            side.append((turn0_train, "turn0", a.turn0_batches))
        streams = [(side_jobs(data, kind), count) for data, kind, count in side if data is not None]
        for ix in shuffled(endpoints, paired=True):
            jobs.append(("mw", ix))
            for stream, count in streams:
                jobs.extend(next(stream) for _ in range(count))
        plans.append(("joint", jobs))
    return plans


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    if not isinstance(model, V622Model):
        raise TypeError("Expected V622Model checkpoint")
    cfg = model.config
    train, val = (_load_global(p, tok) for p in (a.train_pt, a.val_pt))
    mw = load_multiworld(a.mw_value_pt, tok, cfg, shard_weights=a.mw_value_shard_weights)
    mw_val = _load_mw(a.mw_value_val_pt, tok)
    pol_train = load_multiworld(a.mw_pol_pt, tok, cfg, policy=True, shard_weights=a.mw_pol_shard_weights)
    pol_val = load_pairs(a.mw_pol_val_pt, tok, cfg)
    for data in (train, val, mw, mw_val, pol_train, pol_val):
        if data is not None:
            verify_encoding(data, cfg)
    train_seeds, val_seeds = seed_set((train, mw, pol_train)), seed_set((val, mw_val, pol_val))
    if train_seeds & val_seeds:
        raise ValueError("Training and validation seed overlap")
    search_active = (a.search_pol_buf and (a.search_pol_weight > 0 or a.search_ref_kl_weight > 0)
                     and a.search_pol_batches > 0 and a.joint_epochs > 0)
    turn0_files = turn0_paths(a.turn0_val_buf) if a.turn0_val_buf else set()
    turn0_eval_files = turn0_paths(a.turn0_val_eval_buf) if a.turn0_val_eval_buf else set()
    search_files = paths(a.search_pol_buf) if a.search_pol_buf and (search_active or turn0_eval_files) else set()
    search_val_files = paths(a.search_pol_val_buf) if a.search_pol_val_buf else set()
    check_anchor = bool(search_val_files or turn0_files or turn0_eval_files)
    anchor_files = paths(a.anchor_buf) if a.anchor_buf and check_anchor else set()
    if search_files or search_val_files or turn0_files or turn0_eval_files:
        train_files = {p.resolve() for p in (a.train_pt, *a.mw_value_pt, *a.mw_pol_pt) if p is not None}
        val_files = {p.resolve() for p in (a.val_pt, a.mw_value_val_pt, a.mw_pol_val_pt) if p is not None}
        if ((search_files | turn0_files) & (val_files | search_val_files | turn0_eval_files) or
                (search_val_files | turn0_eval_files) & (train_files | anchor_files)):
            raise ValueError("Training and validation path overlap")
    anchor_seeds = set()
    anchor = (load_anchors(anchor_files if check_anchor else a.anchor_buf, tok, cfg, a.anchor_max_rows, rng,
                           anchor_seeds if check_anchor else None) if a.anchor_buf else None)
    search_pol = search_val = None
    search_seeds, held_seeds = set(), set()
    if search_active or a.search_pol_val_buf:
        cq = a.search_pol_mode == "completed_q"
        search_rows, search_seeds = load_search_rows(search_files if search_active else set(), tok, cfg,
                                                    return_visits=cq, min_visited=1 if cq else 2)
        held_rows, held_seeds = load_search_rows(search_val_files, tok, cfg, return_visits=cq, min_visited=1 if cq else 2)
        if search_active:
            search_pol = search_dataset(search_rows, a.search_pol_max_rows, rng)
        if a.search_pol_val_buf:
            # Held-out subsampling must not advance the training schedule RNG.
            search_val = search_dataset(held_rows, a.search_pol_max_rows, random.Random(a.seed))
        del search_rows, held_rows
    if not search_active:
        for path in search_files:
            search_seeds.update(buffer_seeds(load_pt(path)))
    turn0_train = turn0_eval = None
    turn0_seeds, turn0_held_seeds = set(), set()
    if turn0_files:
        turn0_train, turn0_seeds = load_turn0_rows(turn0_files, tok, cfg)
    if turn0_eval_files:
        turn0_eval, turn0_held_seeds = load_turn0_rows(turn0_eval_files, tok, cfg)
    if ((train_seeds | search_seeds | turn0_seeds) & (val_seeds | held_seeds | turn0_held_seeds) or
            anchor_seeds & (held_seeds | turn0_held_seeds) or
            (turn0_files or turn0_eval_files) and anchor_seeds & val_seeds):
        raise ValueError("Training and validation seed overlap")

    set_scope(model, a.train_scope)
    original = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if not p.requires_grad}
    device = torch.device(a.device)
    scale = a.logit_scale or (30. if cfg.dueling_advantage else 1.)
    ref_path = a.ref_policy_ckpt or a.init_ckpt
    ref, ref_tok = load_v62(ref_path, a.tokenizer)
    if not isinstance(ref, V622Model):
        raise TypeError("Expected V622Model reference checkpoint")
    if ref_tok.ranks != tok.ranks or ref_tok.card_tokens != tok.card_tokens:
        raise ValueError("Reference and initial checkpoint tokenizers differ")
    for data in (pol_train, pol_val):
        verify_encoding(data, ref.config)
    if ref.config.dueling_advantage != cfg.dueling_advantage:
        raise ValueError("Reference and initial policy output types differ")
    # Use the same dynamic projections and precision for both policy forwards.
    ref.requires_grad_(False).to(device)
    ref.build_card_cache(tok, allow_train=True)
    for data, size in ((pol_train, a.batch_size), (pol_val, a.val_batch_size), (anchor, a.val_batch_size)):
        if data is not None:
            cache_reference(ref, tok, data, device, a, scale, size)
    if a.search_pol_mode == "completed_q" or a.search_ref_kl_weight > 0:
        for data, size in ((search_pol, a.val_batch_size), (search_val, a.val_batch_size)):
            if data is not None:
                cache_reference(ref, tok, data, device, a, scale, size)
    del ref, ref_tok
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.to(device)
    model.build_card_cache(tok, allow_train=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: str(v) if isinstance(v, Path) else [str(p) if isinstance(p, Path) else p for p in v] if isinstance(v, list) else v
            for k, v in vars(a).items()}
    for key in ("mw_value_pt", "mw_pol_pt"):
        if len(meta[key]) == 1:
            meta[key] = meta[key][0]
    meta.update(logit_scale=scale, ref_policy_ckpt=str(ref_path), anchor_buf=list(map(str, a.anchor_buf or [])))
    tokenizer_path = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))

    def values(data, key, ix):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
            return value_logits(model, tok, [data[key][i] for i in ix], device)

    def value_pair(va, vb, data, ix):
        return paired_losses(va, vb, *(data[k][ix].to(va.device) for k in ("p_a", "p_b", "weights")),
                             a.mw_pair_loss, a.mw_temp)

    def loss(kind, ix):
        if kind in ("global", "mw", "turn0"):
            model.train()
            model.reader.eval()
            if kind == "global":
                v = values(train, "steps", ix)
                return a.global_val_weight*F.binary_cross_entropy_with_logits(v, train["y"][ix].to(device))
            if kind == "turn0":
                v = values(turn0_train, "steps", ix)
                return a.turn0_val_weight*F.binary_cross_entropy_with_logits(v, turn0_train["y"][ix].to(device))
            soft, pair = value_pair(values(mw, "steps_a", ix), values(mw, "steps_b", ix), mw, ix)
            return a.mw_soft_weight*soft + a.mw_pair_weight*pair
        # Eval mode switches off pointer permutation but leaves autograd enabled.
        model.eval()
        if kind == "search_pol":
            return search_loss(model, tok, search_pol, ix, device, a, scale)
        data = pol_train if kind == "policy" else anchor
        logits = policy_logits(model, tok, data, ix, device, a, scale)
        kl, _ = reference_batch(data, ix, logits)
        if kind == "anchor":
            return a.anchor_kl_weight*kl.mean()
        num, den, *_ = rank_terms(logits, data, ix, a)
        return a.pol_rank_weight*num/den.clamp_min(1e-12) + a.pol_kl_weight*kl.mean()

    @torch.no_grad()
    def metrics(epoch, phase):
        model.eval()
        result = dict(epoch=epoch, phase=phase)
        if val is not None:
            v = predict(model, tok, val["steps"], device, a.val_batch_size, a.max_batch_tokens)
            result.update({"val_"+k: value for k, value in global_metrics(v, val["y"]).items()})
        if turn0_eval is not None:
            v = predict(model, tok, turn0_eval["steps"], device, a.val_batch_size, a.max_batch_tokens)
            result.update({"turn0_val_"+k: value for k, value in global_metrics(v, turn0_eval["y"]).items()})
        va, vb = (predict(model, tok, mw_val[key], device, a.val_batch_size, a.max_batch_tokens)
                  for key in ("steps_a", "steps_b"))
        soft, pair = value_pair(va, vb, mw_val, slice(None))
        pa, pb = mw_val["p_a"], mw_val["p_b"]
        delta = pa-pb
        pick = va >= vb
        weight = delta.abs()
        result.update(mw_val_soft=float(soft), mw_val_pair=float(pair),
                      mw_val_loss=float(a.mw_soft_weight*soft+a.mw_pair_weight*pair),
                      mw_val_acc_w=float(((pick == (delta > 0))*weight).sum()/weight.sum()) if weight.sum() else None,
                      mw_val_eu_pp=float((100*(torch.where(pick, pa, pb)-(pa+pb)/2)).mean()))

        rank_sum = rank_weight = acc_sum = acc_weight = sig_sum = sig_count = 0.
        rows = []
        for ix in batches(pol_val["steps"], a.val_batch_size, a.max_batch_tokens):
            logits = policy_logits(model, tok, pol_val, ix, device, a, scale)
            kl, ref = reference_batch(pol_val, ix, logits)
            num, den, diff, delta, pa, pb = rank_terms(logits, pol_val, ix, a)
            pick = diff >= 0
            row = torch.arange(len(ix), device=device)
            ra, rb = (pol_val[k][ix].to(device) for k in ("idx_a", "idx_b"))
            ref_pick = ref[row, ra] >= ref[row, rb]
            correct = pick == (delta > 0)
            sig = delta.abs() >= .125
            rank_sum += float(num)
            rank_weight += float(den)
            acc_sum += float((correct*delta.abs()).sum())
            acc_weight += float(delta.abs().sum())
            sig_sum += float((correct & sig).sum())
            sig_count += float(sig.sum())
            chosen = torch.where(pick, pa, pb)
            rows.append(torch.stack((100*(chosen-(pa+pb)/2),
                                     100*(chosen-torch.where(ref_pick, pa, pb)), kl,
                                     (logits.argmax(-1) == ref.argmax(-1)).float()), 1).cpu())
        eu, gain, kl, agree = torch.cat(rows).mean(0).tolist()
        result.update(pol_rank_loss=rank_sum/max(rank_weight, 1e-12),
                      pol_pair_acc_w=acc_sum/acc_weight if acc_weight else None,
                      pol_pair_acc_sig=sig_sum/sig_count if sig_count else None,
                      pol_eu_pp=eu, pol_eu_gain_vs_ref_pp=gain, pol_kl_ref=max(kl, 0.),
                      pol_top1_agree=agree)
        if anchor is not None:
            drifts = []
            for ix in batches(anchor["steps"], a.val_batch_size, a.max_batch_tokens):
                logits = policy_logits(model, tok, anchor, ix, device, a, scale)
                drifts.append(reference_batch(anchor, ix, logits)[0].cpu())
            result["anchor_kl_ref"] = max(float(torch.cat(drifts).mean()), 0.)
        if search_val is not None:
            search_metrics = []
            keys = ["search_val_kl", "search_top1_acc", "search_q_regret_pp", "search_good_mass"]
            if a.search_pol_mode == "completed_q":
                keys.append("search_val_cq_loss")
            for ix in batches(search_val["steps"], a.val_batch_size, a.max_batch_tokens):
                distill, logits, q, vis, valid = search_forward(model, tok, search_val, ix, device, a, scale, return_valid=True)
                kl = search_visited_kl(logits, q, vis, a.search_pol_tau) if a.search_pol_mode == "completed_q" else distill
                pick = logits.masked_fill(~vis, -torch.inf).argmax(-1)
                regret = 100*(q.max(-1).values-q.gather(1, pick[:, None]).flatten())
                cols = [kl, pick == q.argmax(-1), regret, search_good_mass(logits, q, valid, vis)]
                if a.search_pol_mode == "completed_q":
                    cols.append(distill)
                search_metrics.append(torch.stack(cols, 1).cpu())
            result.update(zip(keys, torch.cat(search_metrics).mean(0).tolist()))
        result["criterion"] = result.get("val_bce", 0.) + result["mw_val_loss"] + a.pol_select_weight*result["pol_rank_loss"]
        return result

    def save(name, epoch):
        for n, p in model.named_parameters():
            if n in original and not torch.equal(p.detach().cpu(), original[n]):
                raise AssertionError(f"Frozen parameter changed: {n}")
        torch.save(dict(version=cfg.version, config=asdict(cfg), model=model.state_dict(),
                        tokenizer_path=tokenizer_path, vp_meta=dict(meta, epoch=epoch)), a.out_dir / name)

    history = []
    best, best_epoch = math.inf, None
    (a.out_dir / "metrics.jsonl").write_text("", encoding="utf-8")

    def evaluate(epoch, phase):
        nonlocal best, best_epoch
        record = metrics(epoch, phase)
        history.append(record)
        with (a.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False)+"\n")
        print(json.dumps(record), flush=True)
        eligible, stopped = kl_guard(record, a)
        if eligible and record["criterion"] < best:
            best, best_epoch = record["criterion"], epoch
            save("best.pt", epoch)
        if not a.save_best_only:
            save(f"epoch{epoch}.pt", epoch)
        return stopped

    plans = epoch_plans(a, train, mw, pol_train, anchor, rng, search_pol, turn0_train)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    updates = sum(math.ceil(len(plan)/a.grad_accum) for _, plan in plans)
    warmup = int(updates*a.warmup_frac)

    def lr_scale(step):
        if warmup and step < warmup:
            return (step+1)/warmup
        progress = min(1., max(0., (step-warmup)/max(1, updates-warmup)))
        return a.min_lr/a.lr + (1-a.min_lr/a.lr)*(1+math.cos(math.pi*progress))/2

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    stopped = evaluate(0, "init")
    for epoch, (phase, plan) in enumerate(plans, 1):
        if stopped:
            break
        for start in range(0, len(plan), a.grad_accum):
            group = plan[start:start+a.grad_accum]
            opt.zero_grad(set_to_none=True)
            for kind, ix in group:
                (loss(kind, ix)/len(group)).backward()
            torch.nn.utils.clip_grad_norm_(params, a.grad_clip, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
        stopped = evaluate(epoch, phase)
    if not a.save_best_only:
        save("final.pt", history[-1]["epoch"])
    summary = dict(config=meta, best_epoch=best_epoch, best_loss=best if best_epoch is not None else None,
                   stopped_early=stopped, epochs=history)
    write_json(a.out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
