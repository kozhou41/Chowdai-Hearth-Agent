"""Shared checkpoint, batching and corpus utilities."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from exp.v62.encoder import V62Encoder, collate_steps
from exp.v62.encoder_v2 import V622Encoder, collate_steps_v2
from exp.v62.eval_live import ROOT
from exp.v62.train_bc import auc
from exp.v62.train_rl import _merge_oov

BASE = ROOT / "v6.2/v6.2.3"
TOKENIZER = BASE / "tokenizer_statefix_1218.json"
FROZEN = ("reader.", "policy_head.", "q_head.")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def encoder_for(model, tok):
    c = model.config
    if not hasattr(model, "build_card_cache"):
        return V62Encoder(tok, getattr(c, "max_events", 64), c.max_refs, c.max_entities, c.max_seq_len)
    return V622Encoder(tok, c.n_card_tokens, c.max_events, c.max_refs, c.max_entities,
                       c.max_seq_len, c.categorical, c.canonical_hand_slot, comp_role_vocab=c.comp_role_vocab)


def restore_oov(data, tok):
    steps = []
    for key in ("steps", "steps_a", "steps_b"):
        steps.extend(data.get(key, []))
    _merge_oov((SimpleNamespace(step=s) for s in steps), data.get("oov", {}), tok)
    return data


def batches(steps, batch_size, max_tokens=None, order=None):
    """Bound padded tokens, retaining original order unless explicitly shuffled."""
    indices, length = [], 0
    for i in range(len(steps)) if order is None else order:
        n = steps[i].value_pos + 1
        if indices and (len(indices) >= batch_size or
                        (max_tokens and max(length, n) * (len(indices) + 1) > max_tokens)):
            yield indices
            indices, length = [], 0
        indices.append(i)
        length = max(length, n)
    if indices:
        yield indices


def value_logits(model, tok, steps, device):
    modern = hasattr(model, "build_card_cache")
    batch = (collate_steps_v2(steps, tok, device=device, use_cache=True) if modern
             else collate_steps(steps, device=device))
    dtype = model.tok_emb.weight.dtype
    if dtype != torch.float32:
        batch = {k: v.to(dtype) if v.is_floating_point() else v for k, v in batch.items()}
    return (model(batch, value_only=True) if modern else model(batch))[1].float()


@torch.no_grad()
def predict(model, tok, steps, device, batch_size, max_tokens=None):
    model.eval()
    result = torch.cat([value_logits(model, tok, [steps[i] for i in ix], device).cpu()
                        for ix in batches(steps, batch_size, max_tokens)])
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite value prediction")
    return result


def global_metrics(logits, y):
    y = torch.as_tensor(y).float().cpu()
    logits = logits.float().cpu()
    # Draws contribute to BCE and Brier; AUC compares decisive outcomes.
    decisive = y != .5
    a = auc(logits[decisive].numpy(), y[decisive].numpy()) if y[decisive].unique().numel() == 2 else None
    return dict(bce=float(F.binary_cross_entropy_with_logits(logits, y)),
                brier=float((logits.sigmoid() - y).square().mean()),
                auc=float(a) if a is not None else None)
