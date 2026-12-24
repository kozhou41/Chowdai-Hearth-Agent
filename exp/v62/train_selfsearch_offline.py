"""Offline v6.2.2/3 distillation. Only load trusted torch snapshots.

Search weights multiply post-split row counts (e.g. .35 .65 keeps 35% and
65% respectively; integer parts repeat the whole buffer). Step fraction is
the retained fraction of val_buf.step. Search rows also carry step targets.
Top-k and regret compare the student with search on visited actions only;
KL and saturation use all legal actions. With no search data KL is unavailable.
For dual_kl_mse set --adv-mse-weight explicitly (default zero). Gated
ce_qargmax and ce_chosen agree by construction. For pure Arm A/B objectives
use --policy-mode ce_chosen --ce-unconditional --no-gap-weighting
--step-value-weight 0 --ce-weight .35 --ref-kl-weight .70 (or .25).
"""
import argparse
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import random
import sys
import zlib

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp.v62 import train_rl as rl


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    for key in ("init-ckpt", "out-dir", "ref-ckpt", "champ-ckpt", "ext-val-search-buf", "ext-val-val-buf",
                "omni-eot-buf", "omni-oof-preds"):
        p.add_argument("--" + key, type=Path, required=key in ("init-ckpt", "out-dir"))
    for key in ("search-bufs", "val-bufs"):
        p.add_argument("--" + key, type=Path, nargs="+", default=[])
    p.add_argument("--search-weights", type=float, nargs="+", help="per-file row multipliers")
    p.add_argument("--policy-mode", default="visited_kl",
                   choices=("visited_kl", "ce_chosen", "ce_qargmax", "dual_kl_mse", "set_margin",
                            "completed_q", "none"))
    p.add_argument("--cq-norm", choices=("none", "minmax"), default="none")
    p.add_argument("--save-best-metric", choices=("none", "eot_bce", "q_regret"), default="none")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--set-max-events", type=int, default=0)
    for key, default in dict(gap_weighting=True, freeze_reader=True, ce_unconditional=False,
                             value_only_params=False, adaptive_kl=False, cq_use_v_mix=True).items():
        p.add_argument("--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction, default=default)
    p.add_argument("--value-dropout", type=float, default=-1.)
    p.add_argument("--visit-weight-mode", choices=("none", "log1p_chosen", "min_v2"), default="none")
    defaults = dict(turn_start_weight=1., non_turn_start_weight=1., omni_blend=0.,
                    val_step_frac=.25, eot_limit=0, val_only_holdout_frac=.05, soft_kl_weight=.30,
                    teacher_tau=.0333, student_scale=0., ce_weight=.05, ce_min_gap=.02,
                    set_tie_gap=.01, margin_weight=.10, margin_target=1.,
                    cq_c_visit=10., cq_c_scale=.5, cq_norm_eps=.01, cq_weight=1.,
                    adv_mse_weight=0., ref_kl_weight=.25, step_value_weight=.25,
                    eot_value_weight=1., turn0_value_weight=.8, epochs=1, lr=6e-6, min_lr=2e-6,
                    warmup_steps=30, weight_decay=.01, grad_clip=1., max_batch_tokens=30000,
                    micro_batch=256, effective_batch=512, seed=1219, max_steps=0, probe_size=4096,
                    kl_check_every=100, hard_kl_limit=.05)
    for key, default in defaults.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    p.add_argument("--value-z-blend", type=float, default=0., help="reserved; always use stored target_v")
    a = p.parse_args(argv)
    if a.policy_mode == "set_margin" and a.set_tie_gap > a.ce_min_gap:
        p.error("--set-tie-gap must not exceed --ce-min-gap for set_margin")
    if not math.isfinite(a.value_dropout) or a.value_dropout >= 1:
        p.error("--value-dropout must be finite and below 1")
    if not 0 <= a.omni_blend <= 1:
        p.error("--omni-blend must be in [0, 1]")
    if a.omni_blend and not (a.omni_eot_buf and a.omni_oof_preds):
        p.error("positive --omni-blend requires --omni-eot-buf and --omni-oof-preds")
    a.ref_ckpt = a.ref_ckpt or a.init_ckpt
    if a.value_only_params:
        a.freeze_reader = True
        a.policy_mode = "none"
    if a.search_weights is None:
        a.search_weights = [1.] * len(a.search_bufs)
    if len(a.search_weights) != len(a.search_bufs) or any(
            not math.isfinite(w) or w < 0 for w in a.search_weights):
        p.error("provide one finite nonnegative search weight per buffer")
    if not 0 <= a.val_only_holdout_frac < 1 or not 0 <= a.val_step_frac <= 1:
        p.error("invalid holdout or step fraction")
    if any(not math.isfinite(getattr(a, k)) or getattr(a, k) < 0 for k in defaults) or min(
            a.epochs, a.micro_batch, a.effective_batch, a.kl_check_every, a.probe_size,
            a.teacher_tau, a.lr, a.cq_c_scale, a.cq_norm_eps) <= 0 or a.min_lr > a.lr:
        p.error("invalid loss, optimizer, or batching parameters")
    if "rl-selfsearch-v3" in (s.lower() for s in a.out_dir.resolve().parts):
        p.error("rl-selfsearch-v3 is read-only")
    a.grad_accum = math.ceil(a.effective_batch / a.micro_batch)
    a.rl_algo, a.kl_coef, a.search_ref_kl_weight = "self_search", 0., 0.
    return a


class SearchRow(rl.Row):
    __slots__ = ("_pol_w", "_cq_max_n", "_cq_sum_n")


def seed_held(a, seed):
    return zlib.crc32(f"{a.seed}:{seed}".encode()) / 2**32 < a.val_only_holdout_frac


def visit_weight(meta, chosen, mode):
    if mode == "none":
        return 1.
    visits = meta["visits"]
    if not 0 <= chosen < len(visits):
        return 0.
    n = max(0, int(visits[chosen]))
    return math.log1p(n) if mode == "log1p_chosen" else (.25 if n < 2 else 1.)


def read_buffer(path, search, external, weight, tok, a):
    raw = torch.load(path, map_location="cpu", weights_only=False)
    train, held, counts = [], [], {}
    # Assign shared step objects once, even if replay duplicated a row.
    split = {}
    for kind, key in ([(0, "rows")] if search else enumerate(("turn0", "eot", "step"), 1)):
        rows = raw.pop(key, [])
        meta = raw.get("meta") if search else None
        if meta is not None and len(meta) != len(rows):
            raise ValueError(f"{path}: search metadata length mismatch")
        rng = random.Random(a.seed + kind)
        keep, test = [], []
        for i, item in enumerate(rows):
            if meta is not None:
                hold = external or seed_held(a, meta[i]["seed"])
            else:
                hold = split.setdefault(id(item[0]), external or rng.random() < a.val_only_holdout_frac)
            (test if hold else keep).append(i)
        factor = a.val_step_frac if kind == 3 else weight
        count = round(len(keep) * factor)
        if kind == 2 and a.eot_limit:
            count = min(count, a.eot_limit)
        copies, extra = divmod(count, len(keep) or 1)
        indices = keep * copies + rng.sample(keep, extra)
        norm = 1.
        visit_weight_mode = getattr(a, "visit_weight_mode", "none")
        turn_start_weight = getattr(a, "turn_start_weight", 1.)
        non_turn_start_weight = getattr(a, "non_turn_start_weight", 1.)
        if meta is not None and visit_weight_mode == "log1p_chosen":
            weights = [visit_weight(meta[i], rows[i][2], visit_weight_mode) for i in indices
                       if 0 <= rows[i][2] < len(meta[i]["visits"])]
            mean = math.fsum(weights) / len(weights) if weights else 0.
            if mean > 0:
                norm = mean
        if kind == 3:
            test = []  # no step validation metric
        counts[key] = dict(train=count, holdout=len(test))
        for dest, selection in ((train, indices), (held, test)):
            for i in selection:
                if search:
                    step, v, chosen, old, adv, _, targets, vis = rows[i]
                    row = SearchRow(step, v, 0, chosen, old, adv, adv_target=targets, adv_vis=vis)
                    row._pol_w = 1.
                    if meta is not None:
                        visits = meta[i]["visits"]
                        row._cq_max_n = max(visits, default=0)
                        row._cq_sum_n = sum(visits)
                        turn = turn_start_weight if meta[i]["is_turn_start"] else non_turn_start_weight
                        row._pol_w = turn * visit_weight(meta[i], chosen, visit_weight_mode) / norm
                    dest.append(row)
                else:
                    dest.append(rl.Row(*rows[i], row_kind=kind))
        del rows, keep, test, indices
    if raw.get("oov"):
        rl._merge_oov(train + held, raw["oov"], tok)
    del raw, split
    print(path, counts, flush=True)
    return train, held, counts


def read_omni(a, tok):
    raw = torch.load(a.omni_eot_buf, map_location="cpu", weights_only=False)
    if a.omni_blend:
        oof = torch.load(a.omni_oof_preds, map_location="cpu", weights_only=False)
    train, held = [], []
    for item in raw["rows"]:
        key, target = item["key"], float(item["z"])
        hold = seed_held(a, key[0])
        if not hold and a.omni_blend:
            if key not in oof or "p_omni" not in oof[key]:
                raise ValueError(f"missing OOF prediction for {key}")
            target = (1 - a.omni_blend) * target + a.omni_blend * float(oof[key]["p_omni"])
        (held if hold else train).append(rl.Row(item["step"], target, row_kind=2))
    if raw.get("oov"):
        rl._merge_oov(train + held, raw["oov"], tok)
    return train, held, dict(eot=dict(train=len(train), holdout=len(held)))


def datasets(a, tok):
    train, search, values, counts = [], [], [], []
    files = [(p, True, False, w) for p, w in zip(a.search_bufs, a.search_weights)]
    files.extend((p, False, False, 1.) for p in a.val_bufs)
    files.extend([(a.ext_val_search_buf, True, True, 1.), (a.ext_val_val_buf, False, True, 1.)])
    files.append((a.omni_eot_buf, False, False, 1.))
    seen = {a.omni_oof_preds.resolve()} if a.omni_oof_preds else set()
    for path, is_search, external, weight in files:
        if not path:
            continue
        if path.resolve() in seen:
            raise ValueError(f"duplicate buffer: {path}; use --search-weights for repeats")
        seen.add(path.resolve())
    for path, is_search, external, weight in files:
        if not path:
            continue
        if path == a.omni_eot_buf:
            rows, held, info = read_omni(a, tok)
        else:
            rows, held, info = read_buffer(path, is_search, external, weight, tok, a)
        counts.append(dict(path=str(path), **info))
        train.extend(rows)
        (search if is_search else values).extend(held)
        del rows, held
        gc.collect()
    if not train:
        raise ValueError("no training rows after sampling")
    rng = random.Random(a.seed)
    probe = rng.sample(search, min(a.probe_size, len(search)))
    if len(probe) < a.probe_size:
        pool = [r for r in train if r.row_kind == 0]
        probe.extend(rng.sample(pool, min(len(pool), a.probe_size - len(probe))))
    if not probe:
        print("No search rows: policy KL guard and search metrics unavailable.", flush=True)
    return train, sorted(probe, key=rl.length), sorted(values, key=rl.length), counts


def masked_logp(logits, mask):
    # Finite padding also handles empty visited sets, without 0 * -inf.
    x = logits.float().masked_fill(~mask, torch.finfo(torch.float32).min)
    return x.log_softmax(-1).masked_fill(~mask, 0.)


def kl_rows(ref, cur, mask):
    logq, logp = masked_logp(ref, mask), masked_logp(cur, mask)
    return (logq.exp() * (logq - logp)).sum(-1).clamp_min(0.)


def visited_kl(scores, target, valid, vis, tau=.0333, scale=30.):
    mask = valid & vis
    return kl_rows(target / tau, scores * scale, mask).masked_fill(mask.sum(-1) < 2, 0.)


def ref_kl(scores, ref, valid, scale=30.):
    return kl_rows(ref * scale, scores * scale, valid)


def gap_weighting(target, mask, chosen, min_gap=.02, enabled=True):
    # Pad for batches where even the widest row has just one action.
    q = F.pad(target.masked_fill(~mask, -torch.inf), (0, 1), value=-torch.inf)
    top = q.topk(2).values
    best = q.argmax(-1)
    enough = mask.sum(-1) >= 2
    gap = top[:, 0] - top[:, 1]
    lag = top[:, 0] - q.gather(1, chosen[:, None]).flatten()
    weight = torch.ones_like(gap)
    if enabled:
        weight = torch.where(gap < .01, .4, torch.where(gap < .05, 1., 1.3))
        weight = torch.where(lag > .01, weight * .25, weight)
    return weight * enough, enough & (chosen == best) & (gap >= min_gap), best


def set_margin_loss(scores, target, valid, vis, chosen, a):
    mask = valid & vis
    enough = mask.sum(-1) >= 2
    floor = torch.finfo(torch.float32).min
    q = target.float().masked_fill(~mask, -torch.inf)
    top = F.pad(q, (0, 1), value=-torch.inf).topk(2).values
    best = top[:, :1]
    gap = top[:, 0] - top[:, 1]
    good = mask & (q >= best - a.set_tie_gap)
    logits = scores.float() * a.student_scale
    logp = masked_logp(logits, valid)
    # Avoid an all -inf reduction even on rows discarded below.
    good_lp = logp.masked_fill(~good, -torch.inf).masked_fill(~good.any(-1, keepdim=True), 0.)
    set_ce = -good_lp.logsumexp(-1)
    ambiguous = a.ce_weight * torch.where(gap < a.set_tie_gap, set_ce, .5 * set_ce)

    idx = chosen[:, None]
    agrees = mask.gather(1, idx) & (q.gather(1, idx) >= best - 1e-6)
    others = mask.scatter(1, idx, False)
    runner = logits.masked_fill(~others, floor).amax(-1).masked_fill(~enough, 0.)
    margin = logits.gather(1, idx).flatten() - runner
    clear = (-a.ce_weight * logp.gather(1, idx).flatten()
             + a.margin_weight * F.softplus(a.margin_target - margin))
    task = torch.where(gap >= a.ce_min_gap, clear.masked_fill(~agrees.flatten(), 0.), ambiguous)
    return task.masked_fill(~enough, 0.)


def weighted_policy_loss(scores, target, valid, vis, chosen, a):
    mask = valid & vis
    weight, gate, best = gap_weighting(target, mask, chosen, a.ce_min_gap, a.gap_weighting)
    loss = torch.zeros_like(weight)
    if a.policy_mode in ("visited_kl", "dual_kl_mse"):
        loss += a.soft_kl_weight * visited_kl(scores, target, valid, vis, a.teacher_tau, a.student_scale)
    if a.adv_mse_weight:
        mse = (scores - target).masked_fill(~mask, 0.).square().sum(-1) / mask.sum(-1).clamp_min(1)
        loss += a.adv_mse_weight * mse
    if a.ce_weight:
        labels = best if a.policy_mode == "ce_qargmax" else chosen
        ce = -masked_logp(scores * a.student_scale, valid).gather(1, labels[:, None]).flatten()
        if a.policy_mode == "ce_chosen" and a.ce_unconditional:
            gate = mask.sum(-1) >= 2
        loss += a.ce_weight * ce * gate
    return weight * loss


def completed_q_loss(scores, ref_lp, target, valid, vis, max_n, sum_n, a):
    if ref_lp is None:
        raise ValueError("completed_q requires ref_lp")
    prior = ref_lp.float() * a.student_scale
    visited = valid & vis
    if max_n is None or sum_n is None:
        max_n = sum_n = visited.sum(-1)
    weights = masked_logp(prior, valid).exp().masked_fill(~visited, 0.)
    mass = weights.sum(-1, keepdim=True)
    # adv_target has already had the root baseline subtracted, so v_root is zero.
    q = target.float().masked_fill(~visited, 0.)
    if a.cq_use_v_mix:
        mean = (weights * q).sum(-1, keepdim=True) / mass.clamp_min(1e-6)
        n = sum_n.float().reshape(-1, 1)
        mix = (mean * n / (1 + n)).masked_fill(mass <= 1e-5, 0.)
        q = torch.where(visited, q, mix)
    if a.cq_norm == "minmax" and q.size(-1):
        lo = q.masked_fill(~valid, torch.inf).amin(-1, keepdim=True)
        hi = q.masked_fill(~valid, -torch.inf).amax(-1, keepdim=True)
        q = (q - lo) / (hi - lo).clamp_min(a.cq_norm_eps)
    sigma = (a.cq_c_visit + max_n.float().reshape(-1, 1)) * a.cq_c_scale * q.masked_fill(~valid, 0.)
    loss = a.cq_weight * kl_rows(prior + sigma, scores.float() * a.student_scale, valid)
    return loss.masked_fill(~visited.any(-1) | (valid.sum(-1) < 2), 0.)


def policy_loss(scores, b, a, beta):
    valid = b["action_pos"] >= 0
    if a.policy_mode == "completed_q":
        loss = completed_q_loss(scores, b.get("ref_lp"), b["adv_target"], valid, b["adv_vis"],
                                b.get("cq_max_n"), b.get("cq_sum_n"), a)
    else:
        task = set_margin_loss if a.policy_mode == "set_margin" else weighted_policy_loss
        loss = task(scores, b["adv_target"], valid, b["adv_vis"], b["chosen"], a)
    loss = loss * b.get("pol_w", 1.)
    if beta:
        loss += beta * ref_kl(scores, b["ref_lp"], valid, a.student_scale)
    return loss.sum()


def batches(rows, a):
    group = []
    for row in rows:  # sorted by sequence length
        if group and (len(group) >= a.micro_batch or
                      (a.max_batch_tokens and (len(group) + 1) * rl.length(row) > a.max_batch_tokens)):
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def forward(model, rows, tok, a, value_only=False):
    b = rl._pack(rows, tok, a)
    has_policy = bool(b["policy_idx"].numel()) and not value_only
    if has_policy:
        idx = b["policy_idx"]
        policy = [rows[i] for i in idx.tolist()]
        b["pol_w"] = torch.tensor([getattr(r, "_pol_w", 1.) for r in policy], dtype=torch.float32)
        if getattr(a, "policy_mode", None) == "completed_q":
            counts = ((b["action_pos"][idx] >= 0) & b["adv_vis"][idx]).sum(-1).tolist()
            for key in ("cq_max_n", "cq_sum_n"):
                b[key] = torch.tensor([getattr(r, "_" + key, n) for r, n in zip(policy, counts)],
                                      dtype=torch.float32)
    b = {k: v.to(a.device) for k, v in b.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device == "cuda"):
        scores, value = model(b, value_only=not has_policy)
    return b, scores.float() if has_policy else None, value.float()


@torch.no_grad()
def predict(path, rows, tok, a):
    model, _ = rl.load_v62(path, None)
    model.to(a.device).eval().requires_grad_(False)
    if a.freeze_reader:
        model.build_card_cache(tok, allow_train=True)
    for group in batches(rows, a):
        _, scores, _ = forward(model, group, tok, a)
        yield scores.cpu()


@torch.no_grad()
def evaluate(model, probe, values, refs, champs, tok, a):
    model.eval()
    metrics = dict(eval_ref_kl=None, eval_champ_kl=None, top1=None, top3=None,
                   q_regret=None, saturation=None, good_mass=None)
    totals = torch.zeros(9, device=a.device, dtype=torch.float64)
    for i, rows in enumerate(batches(probe, a)):
        b, scores, _ = forward(model, rows, tok, a)
        valid = b["action_pos"] >= 0
        vis = valid & b["adv_vis"]
        eligible = vis.sum(-1) >= 2
        target = b["adv_target"].masked_fill(~vis, -torch.inf)
        best = target.argmax(-1)
        good = vis & (target >= target.amax(-1, keepdim=True) - a.set_tie_gap)
        prob = masked_logp(scores.float() * a.student_scale, valid).exp()
        mass = prob.masked_fill(~good, 0.).sum(-1)
        ranked = scores.masked_fill(~vis, -torch.inf).topk(min(3, scores.size(1))).indices
        hit = ranked == best[:, None]
        regret = target.amax(-1) - target.gather(1, ranked[:, :1]).flatten()
        def drift(reference):
            ref = reference[i][:, :scores.size(1)].to(a.device)
            return ref_kl(scores, ref, valid, a.student_scale).sum()
        totals += torch.stack([drift(refs), drift(champs) if champs else scores.new_zeros(()),
                               (eligible & hit[:, 0]).sum(), (eligible & hit.any(-1)).sum(),
                               regret.masked_fill(~eligible, 0.).sum(), eligible.sum(),
                               ((scores.abs() > .9) & valid).sum(), valid.sum(),
                               mass.masked_fill(~eligible, 0.).sum()])
    if probe:
        kl, champ, one, three, regret, n, saturated, legal, mass = totals.tolist()
        metrics.update(eval_ref_kl=kl / len(probe), eval_champ_kl=champ / len(probe) if champs else None,
                       saturation=saturated / legal)
        if n:
            metrics.update(top1=one / n, top3=three / n, q_regret=100 * regret / n, good_mass=mass / n)
    logits = [forward(model, group, tok, a, True)[2] for group in batches(values, a)]
    if logits:
        logits = torch.cat(logits).cpu()
    for kind, name in ((1, "turn0"), (2, "eot")):
        idx = [i for i, r in enumerate(values) if r.row_kind == kind]
        bce = auc = None
        if idx:
            y = torch.tensor([values[i].target_v for i in idx], dtype=torch.float32)
            x = logits[idx]
            bce = F.binary_cross_entropy_with_logits(x, y).item()
            decisive = (y == 0) | (y == 1)
            auc = rl.auc(x[decisive].numpy(), y[decisive].numpy())
        metrics[name + "_bce"], metrics[name + "_auc"] = bce, auc
    model.train()
    return metrics


def train_step(model, groups, tok, a, optimizer, beta, value_weights):
    optimizer.zero_grad(set_to_none=True)
    size = sum(map(len, groups))
    sums = torch.zeros(2, device=a.device)
    for rows in groups:
        b, scores, value = forward(model, rows, tok, a, a.policy_mode == "none")
        bce = F.binary_cross_entropy_with_logits(value, b["target_v"], reduction="none")
        value_loss = (bce * value_weights[b["row_kind"]]).sum()
        pol = value.new_zeros(())
        if scores is not None:
            idx = b["policy_idx"]
            keys = ["adv_target", "adv_vis", "chosen", "action_pos"]
            if beta or a.policy_mode == "completed_q":
                keys.append("ref_lp")
            policy = {k: b[k][idx] for k in keys}
            policy["pol_w"] = b["pol_w"]
            if a.policy_mode == "completed_q":
                policy.update(cq_max_n=b["cq_max_n"], cq_sum_n=b["cq_sum_n"])
            pol = policy_loss(scores[idx], policy, a, beta)
        ((pol + value_loss) / size).backward()
        sums += torch.stack([pol.detach(), value_loss.detach()])
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip or math.inf,
                                         error_if_nonfinite=True)
    optimizer.step()
    policy, value = (sums / size).tolist()
    return dict(rows=size, policy_loss=policy, value_loss=value, grad_norm=float(norm))


def metadata(path, tok):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    source = ckpt.get("tokenizer_path")
    if isinstance(source, (str, Path)) and source and not str(source).lstrip().startswith("{"):
        source = Path(source)
        source = str((source if source.is_file() else path.parent / source).resolve())
    else:
        source = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))
    return dict(tokenizer_path=source, rl_iter=int(ckpt.get("rl_iter", 0)) + 1)


def run(a):
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("steps.jsonl", "checks.jsonl", "summary.json",
                                              "safe.pt", "final.pt", "best.pt")):
        raise FileExistsError(f"Use a fresh output directory: {out}")
    model, tok = rl.load_v62(a.init_ckpt, None)
    if a.value_dropout >= 0:
        model.value_head[0].p = a.value_dropout
    if a.set_max_events > 0:
        model.config = rl.V622Config(**{**asdict(model.config), "max_events": a.set_max_events})
    meta = metadata(a.init_ckpt, tok)
    a.student_scale = rl.effective_policy_logit_scale(model.config, a.student_scale)
    train, probe, values, counts = datasets(a, tok)
    beta = a.ref_kl_weight if a.policy_mode != "none" else 0.
    # Replay ref_lp may be stale. Store raw FP32 scores, not scaled log-probs.
    if beta or a.policy_mode == "completed_q":
        policy = sorted((r for r in train if r.row_kind == 0), key=rl.length)
        if policy:
            for group, scores in zip(batches(policy, a), predict(a.ref_ckpt, policy, tok, a)):
                for row, s in zip(group, scores.numpy()):
                    row.ref_lp = s[:len(row.step.action_pos)].copy()
        del policy
    refs = list(predict(a.ref_ckpt, probe, tok, a)) if probe else []
    champs = list(predict(a.champ_ckpt, probe, tok, a)) if probe and a.champ_ckpt else []
    pack_args = argparse.Namespace(**vars(a))
    # _pack uses this as a reference inclusion flag; only beta weights the KL.
    pack_args.search_ref_kl_weight = beta or float(a.policy_mode == "completed_q")
    model.to(a.device)
    if a.value_only_params:
        model.requires_grad_(False)
        model.value_head.requires_grad_(True)
    if a.freeze_reader:
        model.reader.requires_grad_(False)
        model.build_card_cache(tok, allow_train=True)
    decay = {m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)
             and m.weight.dim() >= 2}
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in trainable if p in decay], weight_decay=a.weight_decay),
        dict(params=[p for p in trainable if p not in decay], weight_decay=0.),
    ], lr=a.lr)
    weights = torch.tensor([a.step_value_weight, a.turn0_value_weight, a.eot_value_weight,
                            a.step_value_weight], device=a.device)
    step, lr_factor, best = 0, 1., math.inf
    summary = dict(args=vars(a), buffers=counts, probe_size=len(probe), halted_by_kl=False,
                   safe_step=None, best_step=None)

    def save(name):
        rl.save(out / name, dict(**meta, version=model.config.version, config=asdict(model.config),
                                 model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                 rl_metrics=summary["last_check"]))

    def check():
        nonlocal beta, lr_factor, best
        stats = evaluate(model, probe, values, refs, champs, tok, a)
        kl = stats["eval_ref_kl"]
        halt = kl is not None and (not math.isfinite(kl) or kl > a.hard_kl_limit)
        stats.update(step=step, beta=beta, lr_factor=lr_factor, halted_by_kl=halt)
        for k, v in stats.items():
            if isinstance(v, float) and not math.isfinite(v):
                if not halt:
                    raise FloatingPointError(k)
                stats[k] = None
        line = json.dumps(stats, allow_nan=False)
        print(line, file=checks, flush=True)
        print(line, flush=True)
        summary.update(last_check=stats, halted_by_kl=halt)
        if halt:
            return False
        save("safe.pt")
        summary["safe_step"] = step
        metric = stats.get(a.save_best_metric)
        if metric is not None and metric < best:
            best = metric
            save("best.pt")
            summary["best_step"] = step
        if step and a.adaptive_kl and kl is not None:
            if kl < .010:
                beta = max(.001, beta * .7) if beta else 0.
            elif kl > .035:
                beta = min(10., beta * 1.5)
                lr_factor = max(.1, lr_factor * .7)
        return True

    with (out / "steps.jsonl").open("x") as steps, (out / "checks.jsonl").open("x") as checks:
        if check():
            for epoch in range(a.epochs):
                groups = rl._epoch_groups(train, a)
                total = step + len(groups) * (a.epochs - epoch)
                if a.max_steps:
                    total = min(total, a.max_steps)
                for group in groups:
                    step += 1
                    if step <= a.warmup_steps:
                        lr = a.lr * step / a.warmup_steps
                    else:
                        progress = (step - a.warmup_steps - 1) / max(1, total - a.warmup_steps - 1)
                        lr = a.min_lr + (a.lr - a.min_lr) * .5 * (1 + math.cos(math.pi * progress))
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = lr * lr_factor
                    stats = train_step(model, group, tok, pack_args, optimizer, beta, weights)
                    stats.update(step=step, epoch=epoch + 1, lr=lr * lr_factor, beta=beta)
                    print(json.dumps(stats, allow_nan=False), file=steps, flush=True)
                    if step % a.kl_check_every == 0 and not check():
                        break
                    if step == a.max_steps:
                        break
                if summary["halted_by_kl"] or step == a.max_steps:
                    break
            if not summary["halted_by_kl"] and (summary["safe_step"] == step or check()):
                save("final.pt")
    summary["steps"] = step
    (out / "summary.json").write_text(json.dumps(summary, default=str, indent=2, allow_nan=False),
                                      encoding="utf8")
    return summary


if __name__ == "__main__":
    run(arguments())
