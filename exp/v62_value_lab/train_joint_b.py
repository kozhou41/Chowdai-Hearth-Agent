"""Experiment B: jointly rank divergence actions and calibrate paired EOT values."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from exp.v62.encoder_v2 import collate_steps_v2
from exp.v62.gpu_server import V622Model, load_v62
from .common import BASE, TOKENIZER, batches, sha256, value_logits, write_json
from .train_eot_value import _load_mw
from .train_mw_policy import load_pairs


SMOKE = BASE / "value-lab/joint-b-smoke"
R1 = BASE / "ss4-r1-train/r1_ev128_pure/final.pt"
SEED = 1219
BATCH_SIZE = 8
EPOCHS = 3
LR = 1e-5
CLIP = 1.0
LOGIT_SCALE = 30.0
WEIGHT_DECAY = .02
FROZEN = ("reader.", "q_head.")


def pair_index(data, count, name):
    ids = data.get("pair_ids", ())
    if len(ids) != count or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError(f"Missing or malformed {name} pair_ids")
    index = {key: i for i, key in enumerate(ids)}
    if len(index) != count:
        raise ValueError(f"Duplicate {name} pair_ids")
    return index


def integer_column(data, key, count):
    col = torch.as_tensor(data[key])
    if col.shape != (count,) or not torch.isfinite(col).all() or not (col == col.long()).all():
        raise ValueError(f"Malformed {key}")
    return col.long()


def align_pairs(policy, value):
    """A pack-dual value artifact may contain rows without a valid divergence."""
    np, nv = len(policy["steps"]), len(value["steps_a"])
    pi, vi = pair_index(policy, np, "policy"), pair_index(value, nv, "value")
    if not pi or not pi.keys() <= vi.keys():
        raise ValueError("Missing value pair_ids for policy rows")
    ids = sorted(pi)
    ip, iv = [pi[key] for key in ids], [vi[key] for key in ids]
    data = dict(pair_ids=ids, steps=[policy["steps"][i] for i in ip],
                steps_a=[value["steps_a"][i] for i in iv],
                steps_b=[value["steps_b"][i] for i in iv])
    for key in ("seeds", "n_worlds", "p_a", "p_b", "weights"):
        if key in ("seeds", "n_worlds"):
            p, v = integer_column(policy, key, np), integer_column(value, key, nv)
        else:
            p, v = (torch.as_tensor(d[key]) for d in (policy, value))
        if p.shape != (np,) or v.shape != (nv,) or not torch.equal(p[ip], v[iv]):
            raise ValueError(f"Policy/value {key} mismatch after pair_id alignment")
        data[key] = p[ip]
    if ((data["n_worlds"] < 1) | (data["n_worlds"] > 16)).any():
        raise ValueError("Expected at most 16 valid worlds per pair")
    for key in ("idx_a", "idx_b"):
        data[key] = policy[key][ip]
    if any(len(s.action_pos) for key in ("steps_a", "steps_b") for s in data[key]):
        raise ValueError("Expected EOT endpoints without actions")
    # The raw world columns, when present, independently verify the soft labels.
    if "world_wins_a" in policy or "world_wins_b" in policy:
        wa, wb = (torch.as_tensor(policy[key])[ip] for key in ("world_wins_a", "world_wins_b"))
        if wa.shape != (len(ids), 16) or wb.shape != wa.shape:
            raise ValueError("Expected 16-world outcome columns")
        valid = ~wa.isnan()
        if not torch.equal(valid, ~wb.isnan()) or not torch.equal(valid.sum(1), data["n_worlds"]):
            raise ValueError("Unpaired world outcomes or incorrect n_worlds")
        for w, key in ((wa, "p_a"), (wb, "p_b")):
            if not ((w[valid] == 0) | (w[valid] == .5) | (w[valid] == 1)).all():
                raise ValueError("Invalid world outcome")
            mean = w.nan_to_num(0).sum(1) / data["n_worlds"]
            if not torch.equal(mean, data[key]):
                raise ValueError(f"World outcomes do not match {key}")
    return data, nv - np


def seed_split(seeds, seed=SEED):
    groups = sorted(set(seeds.tolist()))
    if len(groups) < 2:
        raise ValueError("Need at least two distinct seeds for a disjoint holdout")
    random.Random(seed).shuffle(groups)
    n_val = min(len(groups) - 1, max(1, round(.2 * len(groups))))
    holdout = set(groups[:n_val])
    train = [i for i, s in enumerate(seeds.tolist()) if s not in holdout]
    val = [i for i, s in enumerate(seeds.tolist()) if s in holdout]
    return train, val


def set_scope(model):
    model.requires_grad_(True)
    model.reader.requires_grad_(False)
    if model.q_head is not None:
        model.q_head.requires_grad_(False)


def rank_terms(diff, pa, pb):
    delta = pa - pb
    weight = delta.abs()
    return weight * F.softplus(-delta.sign() * diff), weight


def parameter_changes(model, original):
    groups = {key: dict(l2=0., max_abs=0., changed=0, numel=0) for key in
              ("backbone", "policy_head", "value_head", "reader", "q_head",
               *(f"game_blocks.{i}" for i in range(len(model.game_blocks))))}
    for name, p in model.named_parameters():
        delta = p.detach().cpu() - original[name]
        group = name.split(".")[0]
        if group.startswith("macro_"):
            group = "value_head"
        group = group if group in groups else "backbone"
        keys = [group]
        if name.startswith("game_blocks."):
            keys.append(".".join(name.split(".")[:2]))
        changed = int(torch.count_nonzero(delta))
        if name.startswith(FROZEN) and changed:
            raise AssertionError(f"Frozen parameter changed: {name}")
        square = float(delta.square().sum(dtype=torch.float64))
        mx = float(delta.abs().max())
        for key in keys:
            g = groups[key]
            g["l2"] += square
            g["max_abs"] = max(g["max_abs"], mx)
            g["changed"] += changed
            g["numel"] += p.numel()
    for g in groups.values():
        g["l2"] **= .5
    return groups


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (("init-ckpt", R1), ("policy-pt", SMOKE / "policy.pt"),
                          ("value-pt", SMOKE / "value.pt"), ("out-dir", SMOKE / "run"),
                          ("tokenizer", TOKENIZER)):
        p.add_argument("--" + name, type=Path, default=default)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--val-policy-pt", type=Path)
    p.add_argument("--val-value-pt", type=Path)
    a = p.parse_args(argv)
    if bool(a.val_policy_pt) != bool(a.val_value_pt):
        p.error("Provide --val-policy-pt and --val-value-pt together")
    if a.bf16 and a.device != "cuda":
        p.error("--bf16 requires CUDA")
    return a


def main(argv=None, *, value_only=False):
    a = parse_args(argv)
    if value_only and not a.val_policy_pt:
        raise ValueError("Experiment A requires the same external validation as B")
    if a.out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {a.out_dir}")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    cfg = model.config
    if not isinstance(model, V622Model) or not cfg.dueling_advantage or len(model.game_blocks) != 10:
        raise ValueError("Expected R1-compatible 10-layer V622 advantage model")
    def load_aligned(policy_path, value_path):
        if policy_path.resolve() == value_path.resolve():
            raise ValueError("Policy and value corpora must be distinct")
        policy = load_pairs(policy_path, tok, cfg)
        value = _load_mw(value_path, tok)
        for key in ("encoding", "max_events", "tokenizer_sha256"):
            if policy.get(key) != value.get(key):
                raise ValueError(f"Policy/value {key} mismatch")
        if value.get("max_events", cfg.max_events) != cfg.max_events:
            raise ValueError("Checkpoint/corpus max_events mismatch")
        if value.get("tokenizer_sha256") and value["tokenizer_sha256"] != sha256(a.tokenizer):
            raise ValueError("Checkpoint/corpus tokenizer mismatch")
        aligned, excluded = align_pairs(policy, value)
        seeds = set(integer_column(value, "seeds", len(value["steps_a"])).tolist())
        seeds.update(aligned["seeds"].tolist())
        return aligned, excluded, seeds, value.get("mask_mode")

    data, value_only_pairs, train_seeds, mask_mode = load_aligned(a.policy_pt, a.value_pt)
    if a.val_policy_pt:
        val_data, val_excluded, val_seeds, val_mask = load_aligned(a.val_policy_pt, a.val_value_pt)
        overlap = train_seeds & val_seeds
        if overlap:
            raise ValueError(f"Train/validation seed overlap: {sorted(overlap)[:10]}")
        if set(data["pair_ids"]) & set(val_data["pair_ids"]):
            raise ValueError("Train/validation pair_id overlap")
        if mask_mode != val_mask:
            raise ValueError("Train/validation mask_mode mismatch")
        train = list(range(len(data["pair_ids"])))
        val = list(range(len(train), len(train) + len(val_data["pair_ids"])))
        data = {k: torch.cat((v, val_data[k])) if torch.is_tensor(v) else v + val_data[k]
                for k, v in data.items()}
        value_only_pairs += val_excluded
    else:
        train, val = seed_split(data["seeds"])
    split = {key: dict(seeds=sorted(set(data["seeds"][ix].tolist())),
                       pair_ids=[data["pair_ids"][i] for i in ix], pairs=len(ix))
             for key, ix in (("train", train), ("holdout", val))}
    assert not set(split["train"]["seeds"]) & set(split["holdout"]["seeds"])
    set_scope(model)
    if value_only:
        model.policy_head.requires_grad_(False)
    original = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    device = torch.device(a.device)
    model.to(device)
    model.build_card_cache(tok, allow_train=True)
    # Fixed pointer IDs and disabled value dropout; eval mode still permits gradients.
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY)
    rng = random.Random(SEED)

    def policy_diff(ix):
        batch = collate_steps_v2([data["steps"][i] for i in ix], tok, device=device, use_cache=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16):
            raw, _ = model(batch)
        row = torch.arange(len(ix), device=device)
        logits = LOGIT_SCALE * raw.float()
        return logits[row, data["idx_a"][ix].to(device)] - logits[row, data["idx_b"][ix].to(device)]

    def endpoint(key, ix):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16):
            return value_logits(model, tok, [data[key][i] for i in ix], device)

    def targets(ix):
        return tuple(data[key][ix].to(device) for key in ("p_a", "p_b"))

    @torch.no_grad()
    def evaluate(order):
        diffs, values_a, values_b = [], [], []
        for ix in batches(data["steps"], BATCH_SIZE, order=order):
            diffs.append(policy_diff(ix).cpu())
            values_a.append(endpoint("steps_a", ix).cpu())
            values_b.append(endpoint("steps_b", ix).cpu())
        diff, va, vb = map(torch.cat, (diffs, values_a, values_b))
        if not all(torch.isfinite(t).all() for t in (diff, va, vb)):
            raise ValueError("Nonfinite predictions")
        pa, pb = data["p_a"][order], data["p_b"][order]
        delta = pa - pb
        terms, weights = rank_terms(diff, pa, pb)
        decisive = delta != 0
        chosen = torch.where(diff >= 0, pa, pb)
        return dict(policy_loss=float(terms.sum() / weights.sum().clamp_min(1e-12)),
                    non_tie_count=int(decisive.sum()),
                    policy_accuracy=float((diff[decisive] * delta[decisive] > 0).float().mean())
                    if decisive.any() else None,
                    eu_pp=float(100 * (chosen - (pa + pb) / 2).mean()),
                    chosen_winrate=float(chosen.mean()),
                    value_bce=float((F.binary_cross_entropy_with_logits(va, pa) +
                                     F.binary_cross_entropy_with_logits(vb, pb)) / 2),
                    value_delta_mae=float((va.sigmoid() - vb.sigmoid() - delta).abs().mean()))

    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    meta.update(seed=SEED, batch_size=BATCH_SIZE, epochs=EPOCHS, lr=LR, grad_clip=CLIP,
                weight_decay=WEIGHT_DECAY, logit_scale=LOGIT_SCALE,
                holdout_fraction=None if a.val_policy_pt else .2,
                split_mode="external" if a.val_policy_pt else "seed_split",
                policy_weight=1., value_weight=1., mask_mode=mask_mode,
                model_mode="eval_with_gradients", deterministic=True, torch_version=str(torch.__version__),
                policy_loss="abs(delta)-normalized logistic", value_loss="unweighted mean endpoint soft BCE",
                eu_definition="greedy pair vs uniform choice, percentage points; score ties pick A")
    if value_only:
        meta.update(policy_weight=0., policy_loss="disabled", experiment="A",
                    frozen_prefixes=[*FROZEN, "policy_head."], deployment_policy_ckpt=str(a.init_ckpt),
                    policy_metrics="diagnostic only; not the deployed R1 policy")
    a.out_dir.mkdir(parents=True, exist_ok=False)
    history = []

    def record(epoch):
        changes = parameter_changes(model, original)
        if value_only and changes["policy_head"]["changed"]:
            raise AssertionError("Frozen policy head changed")
        row = dict(epoch=epoch, train=evaluate(train), holdout=evaluate(val), parameter_changes=changes)
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        with (a.out_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    record(0)
    updates = 0
    for epoch in range(1, EPOCHS + 1):
        order = train.copy()
        rng.shuffle(order)
        for ix in batches(data["steps"], BATCH_SIZE, order=order):
            opt.zero_grad(set_to_none=True)
            pa, pb = targets(ix)
            if not value_only:
                # Accumulate the exact 1:1 joint gradient without retaining three backbones.
                terms, weights = rank_terms(policy_diff(ix), pa, pb)
                (terms.sum() / weights.sum().clamp_min(1e-12)).backward()
            for key, target in (("steps_a", pa), ("steps_b", pb)):
                (F.binary_cross_entropy_with_logits(endpoint(key, ix), target) / 2).backward()
            torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
            opt.step()
            updates += 1
        record(epoch)

    summary = dict(config=meta, split=split, matched_pairs=len(data["pair_ids"]),
                   excluded_value_only_pairs=value_only_pairs, optimizer_updates=updates,
                   min_valid_worlds=int(data["n_worlds"].min()), max_valid_worlds=int(data["n_worlds"].max()),
                   epochs=history)
    tokenizer_path = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))
    meta_key = "value_a_meta" if value_only else "joint_b_meta"
    torch.save(dict(version=cfg.version, config=asdict(cfg), model=model.state_dict(),
                    tokenizer_path=tokenizer_path, **{meta_key: dict(meta, epoch=EPOCHS)}), a.out_dir / "final.pt")
    write_json(a.out_dir / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
