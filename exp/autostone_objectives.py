"""Offline objectives. Paired matrices always have worlds on the first axis."""

import numpy as np
import torch
from torch.nn import functional as F


def crn_loss(scores, matrices, lambda_diff=0.5):
    """Use every paired world for training. Normalize precision weights over the batch."""
    targets, better, worse, weights = [], [], [], []
    for mat in matrices:
        y = mat.mean(axis=0)
        i, j = np.where(y[:, None] > y)
        d = mat[:, i] - mat[:, j]
        se = np.sqrt(d.var(axis=0) / len(mat) + 1e-4)
        weights.extend(np.clip((y[i] - y[j]) / se, 0.25, 3.0))
        better.extend(i + len(targets))
        worse.extend(j + len(targets))
        targets.extend(y)
    absolute = F.binary_cross_entropy_with_logits(scores, scores.new_tensor(targets))
    diff = scores.new_zeros(())
    accuracy = None
    if weights:
        gaps = scores[better] - scores[worse]
        w = scores.new_tensor(weights)
        diff = (w * F.softplus(-gaps)).sum() / w.sum()
        accuracy = (gaps > 0).float().mean().item()
    return absolute + lambda_diff * diff, dict(abs_loss=absolute.item(), diff_loss=diff.item(),
                                               pairs=len(weights), pair_acc=accuracy)


def action_q_loss(logits, search_q, mask, temperature, row_weights=None):
    """KL(Q || policy) and strict sibling comparisons on searched legal actions.

    Inputs contain only decisions with at least two searched actions. Keep Q in
    float64 through both target construction and pair selection, including ties.
    """
    q = search_q.masked_fill(~mask, -torch.inf)
    target = ((q - q.amax(-1, keepdim=True)) / temperature).softmax(-1)
    logp = logits.double().masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0)
    if row_weights is None:
        policy = F.kl_div(logp, target, reduction="batchmean").float()
    else:
        w = row_weights / row_weights.mean()
        per_row = F.kl_div(logp, target, reduction="none").sum(-1)
        policy = (per_row * w.double()).mean().float()
    row, i, j = ((q[:, :, None] > q[:, None, :]) & mask[:, None, :]).nonzero(as_tuple=True)
    gaps = logits[row, i] - logits[row, j]
    if not len(gaps):
        rank = policy.new_zeros(())
    elif row_weights is None:
        rank = F.softplus(-gaps).mean()
    else:
        pair_weights = w[row]
        rank = (F.softplus(-gaps) * pair_weights).sum() / pair_weights.sum()
    accuracy = (gaps > 0).float().mean().item() if len(gaps) else None
    return policy, rank, len(gaps), accuracy


def fair_metrics(predictions, matrices):
    """D2/D3 split. Candidate zero is the incumbent. Ties select the first index.

    Report raw candidate metrics and root-weighted win rates on assessment
    worlds. Fit one inverse temperature on selection worlds only. Small roots
    with fewer than four worlds contribute no data to the temperature fit.
    """
    scores, targets, calibration = [], [], []
    results = []
    pairs = hits = 0
    for pred, mat in zip(predictions, matrices, strict=True):
        split = len(mat) // 2 if len(mat) >= 4 else 0
        y = mat[split:].mean(axis=0)
        selection = mat[:split].mean(axis=0) if split else y
        if split:
            calibration.extend(zip(pred, selection))
        i, j = np.where(y[:, None] > y)
        hits += int((pred[i] > pred[j]).sum())
        pairs += len(i)
        scores.extend(pred)
        targets.extend(y)
        results.append((y[pred.argmax()], y[0], y[selection.argmax()]))
    if not results:
        raise ValueError("Fair evaluation needs at least one sibling root")
    x, y = np.asarray(scores, dtype=np.float64), np.asarray(targets)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite fair prediction")

    def sigmoid(z):
        return np.exp(-np.logaddexp(0, -z))

    def bce(z):
        return float((np.logaddexp(0, z) - y * z).mean())

    scale = 1.0
    if calibration:
        z, train_y = np.asarray(calibration, dtype=np.float64).T
        lo, hi = 0., 10.
        for _ in range(40):
            scale = (lo + hi) / 2
            if np.dot(z, sigmoid(scale * z) - train_y) > 0:
                hi = scale
            else:
                lo = scale
    wr, inc, oracle = np.mean(results, axis=0)
    return dict(val_bce=bce(x), val_brier=float(np.square(sigmoid(x) - y).mean()),
                val_pair_acc=hits / pairs if pairs else None, val_assess_wr=float(wr),
                val_delta_vs_inc_pp=float(100 * (wr - inc)), val_oracle_pp=float(100 * (oracle - inc)),
                val_calib_bce=bce(scale * x), roots=len(results), pairs=pairs)
