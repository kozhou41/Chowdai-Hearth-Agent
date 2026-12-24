"""Train V622 value on Turn0 (post-mulligan) samples only."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
import torch.nn.functional as F

from exp.v62.encoder_v2 import CompactStep, catalog
from exp.v62.gpu_server import V622Model, load_v62
from exp.v62.train_bc import auc
from .common import FROZEN, batches, load_pt, predict, restore_oov, value_logits
from .train_cardid_value import enable_card_ids


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-bufs", nargs="+", type=Path, required=True)
    for name in ("val-buf", "init-ckpt", "out-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--enable-card-ids", action="store_true",
                   help="Add a zero-initialized card-ID residual if absent from the checkpoint.")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--card-id-lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-batch-tokens", type=int, default=28000)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args(argv)
    if min(a.epochs, a.batch_size, a.max_batch_tokens) < 1 or not all(
            math.isfinite(x) and x > 0 for x in (a.lr, a.card_id_lr)):
        p.error("Epochs, batch sizes and learning rates must be positive")
    train = {path.resolve() for path in a.train_bufs}
    if len(train) != len(a.train_bufs) or a.val_buf.resolve() in train:
        p.error("Training buffers must be distinct and exclude the validation buffer")
    if a.init_ckpt.resolve() in {(a.out_dir / name).resolve() for name in ("best.pt", "last.pt")}:
        p.error("Output checkpoints must not overwrite --init-ckpt")
    return a


def load_turn0(paths, tok, cfg, *, require_each=False):
    steps, labels = [], []
    for path in paths:
        buf = load_pt(path)
        if not isinstance(buf, dict):
            raise ValueError(f"Expected a buffer dictionary: {path}")
        for key, val in buf.get("encoding", {}).items():
            if getattr(cfg, key, None) != val:
                raise ValueError(f"Checkpoint/buffer encoding mismatch ({path}): {key}")
        rows = buf.get("turn0", [])
        if not isinstance(rows, (list, tuple)):
            raise ValueError(f"Malformed turn0 list: {path}")
        if not rows:
            if require_each:
                raise ValueError(f"No turn0 rows in {path}; use the corresponding val_buf.pt")
            print(f"Skipping {path}: no turn0 rows (normally in val_buf.pt)", flush=True)
            del buf
            continue
        if any(not isinstance(row, (list, tuple)) or len(row) != 2 or
               not isinstance(row[0], CompactStep) for row in rows):
            raise ValueError(f"Expected (CompactStep, float_y) turn0 rows: {path}")
        y = torch.as_tensor([row[1] for row in rows], dtype=torch.float32)
        if y.ndim != 1 or not torch.isfinite(y).all() or ((y < 0) | (y > 1)).any():
            raise ValueError(f"Invalid turn0 labels: {path}")
        data = restore_oov(dict(steps=[row[0] for row in rows], oov=buf.get("oov", {})), tok)
        if cfg.card_id_vocab:
            # The residual uses checkpoint-stable global IDs; OOV fallback uses local IDs.
            size = catalog(tok).size
            for step in data["steps"]:
                if any(ids.min(initial=0) < 0 or ids.max(initial=0) > size
                       for ids in (step.card_gid, step.src_gid, step.tgt_gid)):
                    raise ValueError(f"Turn0 contains OOV card IDs in {path}; use a matching tokenizer "
                                     "or a checkpoint without card-ID residuals")
        steps.extend(data["steps"])
        labels.append(y)
        print(f"{path}: {len(rows)} turn0 rows", flush=True)
        # Step and EOT rows may be much larger than the retained Turn0 list.
        del buf, rows, data
    if not steps:
        raise ValueError("No usable turn0 rows; supply val_buf.pt files")
    return steps, torch.cat(labels)


def main(argv=None):
    a = parse_args(argv)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model, tok = load_v62(a.init_ckpt, a.tokenizer)
    if not isinstance(model, V622Model):
        raise TypeError("Expected a v6.2.2/3 initial checkpoint")
    if a.enable_card_ids:
        model = enable_card_ids(model, tok)
    cfg = model.config
    for name, param in model.named_parameters():
        param.requires_grad_(not name.startswith(FROZEN))

    train, train_y = load_turn0(a.train_bufs, tok, cfg)
    val, val_y = load_turn0([a.val_buf], tok, cfg, require_each=True)
    original = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(FROZEN)}
    model.to(device).build_card_cache(tok, allow_train=True)
    delta = model.card_id_delta.weight if model.card_id_delta is not None else None
    backbone = [p for p in model.parameters() if p.requires_grad and p is not delta]
    groups = [dict(params=backbone, lr=a.lr)]
    if delta is not None:
        groups.append(dict(params=[delta], lr=a.card_id_lr))
    params = [p for group in groups for p in group["params"]]
    opt = torch.optim.AdamW(groups, fused=device.type == "cuda")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: str(v) if isinstance(v, Path) else list(map(str, v)) if isinstance(v, list) else v
            for k, v in vars(a).items()}
    meta.update(train_rows=len(train), val_rows=len(val), card_ids_active=delta is not None)
    tokenizer_path = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))
    metrics_path = a.out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    best_bce = math.inf

    @torch.no_grad()
    def evaluate(epoch, **training):
        nonlocal best_bce
        logits = predict(model, tok, val, device, a.batch_size, a.max_batch_tokens)
        bce = float(F.binary_cross_entropy_with_logits(logits, val_y))
        # Draws and any soft labels contribute to BCE, not binary-outcome AUC.
        record = dict(epoch=epoch, turn0_bce=bce, turn0_auc=auc(logits.numpy(), val_y.numpy()),
                      turn0_steps=len(val), **training)
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        for k, old in original.items():
            if not torch.equal(weights[k], old):
                raise AssertionError(f"Frozen weight changed: {k}")
        ckpt = dict(version=cfg.version, config=asdict(cfg), model=weights,
                    tokenizer_path=tokenizer_path, vlab_meta=dict(meta, epoch=epoch, metrics=record))
        if bce < best_bce:
            best_bce = bce
            torch.save(ckpt, a.out_dir / "best.pt")
        torch.save(ckpt, a.out_dir / "last.pt")
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
        return record

    history = [evaluate(0)]
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        start = perf_counter()
        loss_sum = torch.zeros((), device=device)
        for ix in batches(train, a.batch_size, a.max_batch_tokens, order):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
                logits = value_logits(model, tok, [train[i] for i in ix], device)
                loss = F.binary_cross_entropy_with_logits(logits, train_y[ix].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.detach() * len(ix)
        history.append(evaluate(epoch, train_bce=float(loss_sum / len(train)),
                                train_seconds=perf_counter() - start))
    return history


if __name__ == "__main__":
    main()
