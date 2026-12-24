import argparse
import dataclasses
import hashlib
import heapq
import json
import math
import multiprocessing as mp
import random
import re
import sys
import threading
from collections import deque
import time
from contextlib import closing
from itertools import islice
import os
from pathlib import Path
from queue import Empty, Full, Queue

import numpy as np
import torch
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp.v62.encoder import V62Encoder, collate_steps
from exp.v62.model import V62Config, V62RawPolicyModel
from exp.v62.tokenizer import V62Tokenizer

ROOT = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve()
BASE = ROOT / "v6.2" / "v6.2.0"
from exp.v62.encoder_v2 import V622Encoder, collate_steps_v2
from exp.v62.model_v2 import V622Config, V622Model


def make_encoder(a):
    tok = V62Tokenizer.load(a.tokenizer)
    if a.arch in ("v6.2.2", "v6.2.3"):
        return V622Encoder(tok, a.n_card_tokens, categorical=(a.arch == "v6.2.3"),
                           canonical_hand_slot=a.canonical_hand_slot)
    return V62Encoder(tok)


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=Path, default=BASE / "tokenizer.json")
    p.add_argument("--data-dirs", type=Path, nargs="+", default=[
        ROOT / name for name in ("r11-m12-cthun-live", "r12-eotv3-cthun-live",
                                 "r13-p0-mull-cthun-live")])
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--arch", choices=["v6.2.1", "v6.2.2", "v6.2.3"], default="v6.2.3")
    p.add_argument("--n-card-tokens", type=int, default=1)
    p.add_argument("--canonical-hand-slot", action=argparse.BooleanOptionalAction, default=False)
    checkpoint = p.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", type=Path)
    checkpoint.add_argument("--init-ckpt", type=Path)
    p.add_argument("--policy-target", choices=["chosen", "search_q"], default="chosen")
    p.add_argument("--search-q-tau", type=float, default=0.015)
    p.add_argument("--search-q-blend", type=float, default=0.0)
    p.add_argument("--dueling-advantage", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--freeze-reader", action=argparse.BooleanOptionalAction, default=False)
    defaults = dict(epochs=1, micro_batch=8, grad_accum=8, lr=3e-4, min_lr=3e-5,
                    adv_loss_weight=100.0, adv_unvis_margin=0.05, adv_unvis_weight=50.0,
                    warmup_steps=500, weight_decay=0.05, value_weight=0.25,
                    turn0_weight=1.0, turn0_repeat=2, eot_weight=0.0,
                    grad_clip=1.0, workers=4, bucket_size=4096, val_mod=30,
                    val_max_steps=12000, eval_every=2500, log_every=100,
                    max_opt_steps=0, seed=1215)
    for key, default in defaults.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    a = p.parse_args()
    if (a.dueling_advantage or a.freeze_reader) and a.arch not in ("v6.2.2", "v6.2.3"):
        p.error("Dueling and reader freezing require v6.2.2 or v6.2.3")
    if not 0 < a.search_q_tau < math.inf:
        p.error("--search-q-tau must be finite and positive")
    if not 0 <= a.search_q_blend <= 1:
        p.error("--search-q-blend must be in [0, 1]")
    if a.n_card_tokens < 1:
        p.error("--n-card-tokens must be positive")
    if a.out_dir is None:
        suffix = f"-k{a.n_card_tokens}" if a.arch in ("v6.2.2", "v6.2.3") and a.n_card_tokens != 1 else ""
        a.out_dir = ROOT / "v6.2" / a.arch / ("bc-18k" + suffix)
    for key in defaults:
        x = getattr(a, key)
        if key != "seed" and (x < 0 or not math.isfinite(x)):
            p.error(f"Invalid {key}")
    if min(a.epochs, a.micro_batch, a.grad_accum, a.workers, a.bucket_size,
           a.log_every, a.eval_every, a.grad_clip, a.lr) <= 0 or a.val_mod < 2 or a.min_lr > a.lr:
        p.error("Check positive sizes, intervals, learning rates and val_mod >= 2")
    return a


def decisions(paths, mod, validation, turn0_repeat=2, include_eot=False):
    for path in paths:
        with path.open("rb") as f:
            for line in f:
                # Avoid decoding large game states belonging to the other split.
                match = re.match(rb'^\{"Seed":(-?\d+),', line)
                if match and (int(match[1]) % mod == 0) != validation:
                    continue
                if not match and not line.strip():
                    continue
                game = json.loads(line)
                winner = game.get("Winner")
                if winner not in (0, 1, 2) or (int(game["Seed"]) % mod == 0) != validation:
                    continue
                repeats = 1 if validation else turn0_repeat
                for ts in game.get("Turn0Samples", ()) if repeats else ():
                    fake = dict(Seat=ts["Seat"], EventCursor=0, State=ts["State"], Actions=[])
                    for _ in range(repeats):
                        yield game, fake, 1
                if include_eot:
                    for es in game.get("EotSamples", ()):
                        yield game, dict(Seat=es["Seat"], EventCursor=es["EventCursor"],
                                         State=es["State"], Actions=[]), 2
                for s in game["Steps"]:
                    n = len(s["Actions"])
                    if n > 1 and 0 <= s["ChosenIdx"] < n:
                        yield game, s, 0


def search_q_target(step, tau, blend, *, use_soft=True, dueling_advantage=False):
    n, chosen = len(step["Actions"]), int(step["ChosenIdx"])
    q, v = step.get("SearchQ"), step.get("SearchVisits")
    if q is not None and v is not None and len(q) == n and len(v) == n:
        vis = np.asarray(v, dtype=np.int32) > 0
        if vis.any():
            q_arr = np.clip(np.asarray(q, dtype=np.float32), -20.0, 20.0)
            q_prob = 1.0 / (1.0 + np.exp(-q_arr))
            q_argmax = int(np.argmax(np.where(vis, q_prob, -1.0)))
            if dueling_advantage:
                baseline = np.average(q_prob[vis], weights=np.asarray(v, dtype=np.float64)[vis])
                return (np.where(vis, q_prob - baseline, 0.0).astype(np.float32), vis), q_argmax
            if not use_soft:
                return None, q_argmax
            scaled = (q_prob - q_prob[vis].max()) / tau
            p = np.where(vis, np.exp(np.clip(scaled, -60.0, 0.0)), 0.0).astype(np.float32)
            p /= p.sum()
            if blend > 0:
                p *= 1.0 - blend
                p[chosen] += blend
            return p, q_argmax
    if dueling_advantage:
        return None, chosen
    if not use_soft:
        return None, chosen
    p = np.zeros(n, dtype=np.float32)
    p[chosen] = 1.0
    return p, chosen


def encoded(rows, enc, policy_target="chosen", search_q_tau=0.015, search_q_blend=0.0, dueling_advantage=False):
    for game, s, kind in rows:
        winner = game["Winner"]
        z = 1.0 if winner == s["Seat"] else (0.5 if winner == 0 else 0.0)
        chosen = -100 if kind else int(s["ChosenIdx"])
        probs, q_argmax = (None, -100) if kind else search_q_target(
            s, search_q_tau, search_q_blend, use_soft=policy_target == "search_q",
            dueling_advantage=dueling_advantage)
        yield enc.encode_jsonl_step(game, s), chosen, z, kind, probs, q_argmax


def chunks(items, size):
    items.sort(key=lambda row: len(row[0].token_ids))
    return [items[i:i + size] for i in range(0, len(items), size)]


def collate(rows, enc, use_soft=False, dueling_advantage=False, use_cache=False):
    steps, chosen, z, kind, probs, q_argmax = zip(*rows)
    batch = (collate_steps_v2(steps, enc.tokenizer, use_cache=use_cache) if isinstance(enc, V622Encoder)
             else collate_steps(steps))
    batch["chosen"] = torch.tensor(chosen, dtype=torch.long)
    batch["q_argmax"] = torch.tensor(q_argmax, dtype=torch.long)
    if dueling_advantage:
        targets = torch.zeros_like(batch["action_pos"], dtype=torch.float32)
        visited = torch.zeros_like(targets, dtype=torch.bool)
        for i, pair in enumerate(probs):
            if pair is not None:
                target, vis = pair
                targets[i, :len(vis)] = torch.from_numpy(target)
                visited[i, :len(vis)] = torch.from_numpy(vis)
        batch.update(adv_target=targets, adv_vis=visited)
    elif use_soft:
        tp = np.zeros((len(rows), batch["action_pos"].shape[1]), dtype=np.float32)
        for i, p in enumerate(probs):
            if p is not None:
                tp[i, :len(p)] = p
        batch["target_probs"] = torch.from_numpy(tp)
    batch["z"] = torch.tensor(z, dtype=torch.float32)
    batch["row_kind"] = torch.tensor(kind, dtype=torch.int8)
    batch["is_turn0"] = batch["row_kind"] == 1
    return batch


def validation_cache(a, paths, limit):
    enc = make_encoder(a)
    target = (a.policy_target, a.search_q_tau, a.search_q_blend, a.dueling_advantage)
    groups = {d.resolve(): [] for d in a.data_dirs}
    for path in paths:
        root = next(d for d in groups if path.is_relative_to(d))
        groups[root].append(path)
    rng = random.Random(a.seed)
    turn0 = []

    eot_heap = []

    def steps(shards, directory):
        # Keep the earliest 6000 round-robin ranks even when streams drain unevenly.
        rank = directory
        for row in decisions(shards, a.val_mod, True, include_eot=a.eot_weight > 0):
            if row[2] == 2:
                if len(eot_heap) < 6000 or rank < -eot_heap[0][0]:
                    entry = (-rank, next(encoded([row], enc, *target)))
                    if len(eot_heap) < 6000:
                        heapq.heappush(eot_heap, entry)
                    else:
                        heapq.heapreplace(eot_heap, entry)
                rank += len(groups)
            elif row[2] == 1:
                turn0.extend(encoded([row], enc, *target))
            else:
                yield row

    # Round-robin by decision so shard sizes cannot skew the capped sample.
    streams = []
    for directory, shards in enumerate(groups.values()):
        rng.shuffle(shards)
        streams.append(steps(shards, directory))
    items = []
    while streams and (not limit or len(items) < limit):
        for stream in streams.copy():
            row = next(stream, None)
            if row is None:
                streams.remove(stream)
            else:
                items.extend(encoded([row], enc, *target))
                if len(items) == limit:
                    break
    # Finish collecting Mulligans even after the policy cache is full.
    for stream in streams:
        for _ in stream:
            pass
    if not items:
        raise ValueError("No validation decisions")
    eot_rows = [row for _, row in sorted(eot_heap, reverse=True)]
    return tuple([collate(c, enc, a.policy_target == "search_q", a.dueling_advantage, a.freeze_reader) for c in chunks(rows, a.micro_batch)]
                 for rows in (items, turn0, eot_rows))


def produce(a, paths, epoch, worker, skip, queue):
    torch.set_num_threads(1)
    enc = make_encoder(a)
    rng = random.Random(f"{a.seed}:{epoch}:{worker}")
    rng.shuffle(paths)
    rows = decisions(paths, a.val_mod, False, a.turn0_repeat, include_eot=a.eot_weight > 0)
    # Replay bucket permutations without encoding already consumed buckets.
    per_bucket = math.ceil(a.bucket_size / a.micro_batch)
    while skip >= per_bucket:
        for _ in islice(rows, a.bucket_size):
            pass
        rng.shuffle(list(range(per_bucket)))
        skip -= per_bucket
    target = (a.policy_target, a.search_q_tau, a.search_q_blend, a.dueling_advantage)
    while items := list(encoded(islice(rows, a.bucket_size), enc, *target)):
        batches = chunks(items, a.micro_batch)
        rng.shuffle(batches)
        for chunk in batches[skip:]:
            # NumPy payloads avoid Windows tensor sharing handles outliving workers.
            batch = collate(chunk, enc, a.policy_target == "search_q", a.dueling_advantage, a.freeze_reader)
            queue.put({k: t.numpy() for k, t in batch.items()})
        skip = 0
    queue.put(None)


def stream(a, paths, epoch, cursor, pending=None):
    ctx = mp.get_context("spawn")
    queues, processes = [], []
    count = len(cursor["counts"])
    active = set(range(count))
    try:
        for i in range(count):
            q = ctx.Queue(maxsize=32)
            queues.append(q)
            proc = ctx.Process(target=produce, args=(
                a, paths[i::count], epoch, i, cursor["counts"][i], q))
            proc.start()
            processes.append(proc)
        while active:
            i = cursor["next"]
            cursor["next"] = (i + 1) % count
            if i not in active:
                continue
            while True:
                try:
                    data = queues[i].get(timeout=1)
                    break
                except Empty:
                    if processes[i].exitcode is not None:
                        raise RuntimeError(f"Producer {i} exited without sentinel ({processes[i].exitcode})")
            if data is None:
                active.remove(i)
                continue
            cursor["counts"][i] += 1
            if pending is not None:
                pending.append(i)
            yield {k: torch.from_numpy(v) for k, v in data.items()}
    finally:
        for i, proc in enumerate(processes):
            if i in active and proc.is_alive():
                proc.terminate()
            proc.join()
            proc.close()
        for q in queues:
            q.close()
            q.join_thread()


def prefetch_cuda(iterable, device):
    queue = Queue(maxsize=2)
    stop = threading.Event()

    def send(item):
        while not stop.is_set():
            try:
                queue.put(item, timeout=0.1)
                return True
            except Full:
                pass
        return False

    def run():
        try:
            copy = torch.cuda.Stream(device=device)
            with torch.cuda.stream(copy):
                for cpu in iterable:
                    pol_n = int((cpu["chosen"] >= 0).sum())
                    gpu = {k: t.pin_memory().to(device, non_blocking=True)
                           for k, t in cpu.items()}
                    if not send((gpu, pol_n, len(cpu["z"]), copy.record_event())):
                        return
            send(None)
        except BaseException as exc:
            send(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        while (item := queue.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


def estimate(a, paths):
    sample = paths[::max(1, len(paths) // 12)][:12]
    n = sum(1 for _ in decisions(sample, a.val_mod, False, a.turn0_repeat, include_eot=a.eot_weight > 0))
    if not n:
        n = sum(1 for _ in decisions(paths, a.val_mod, False, a.turn0_repeat, include_eot=a.eot_weight > 0))
        sample = paths
    if not n:
        raise ValueError("No training decisions")
    total_bytes = sum(p.stat().st_size for p in paths)
    sample_bytes = sum(p.stat().st_size for p in sample)
    return a.epochs * math.ceil(n * (total_bytes / sample_bytes) / a.micro_batch / a.grad_accum)


def learning_rate(a, step, total):
    if step <= a.warmup_steps:
        return a.lr * step / a.warmup_steps
    fraction = min(1., (step - a.warmup_steps) / max(1, total - a.warmup_steps))
    return a.min_lr + (a.lr - a.min_lr) * (1 + math.cos(math.pi * fraction)) / 2


def optimizer(model, a):
    decay = {m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)
             and m.weight.dim() >= 2}
    return torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if p in decay], weight_decay=a.weight_decay),
        dict(params=[p for p in model.parameters() if p not in decay], weight_decay=0.)
    ], lr=a.lr, fused=True)


def advantage_loss(logits, chosen, z, value, target, vis, legal,
                   adv_loss_weight=100.0, adv_unvis_margin=0.05, adv_unvis_weight=50.0):
    safe = logits.masked_fill(~legal, 0.0)
    diff = (safe - target).masked_fill(~vis, 0.0)
    visited = diff.square().sum(-1) / vis.sum(-1).clamp_min(1)
    has_vis = vis.any(-1)
    floor = target.masked_fill(~vis, 1.0).amin(-1, keepdim=True) - adv_unvis_margin
    unvis = legal & ~vis & has_vis[:, None]
    excess = F.relu(safe - floor).masked_fill(~unvis, 0.0)
    hinge = excess.square().sum(-1) / unvis.sum(-1).clamp_min(1)
    residual = z - value.detach().sigmoid()
    fallback = (safe.gather(1, chosen[:, None]).squeeze(1) - residual).square()
    loss = adv_loss_weight * torch.where(has_vis, visited, fallback) + adv_unvis_weight * hinge
    with torch.no_grad():
        top = F.pad(logits, (0, 1), value=-torch.inf).topk(2).values
        spread = (top[:, 0] - top[:, 1]).masked_fill(~top[:, 1].isfinite(), 0.0)
        extra = torch.stack([diff.abs().sum(), vis.sum(), spread.sum(), top[:, 1].isfinite().sum()])
    return loss, extra


def forward(model, cpu, value_weight, turn0_weight, eot_weight=0.0, **adv_options):
    dev = next(model.parameters()).device
    if isinstance(cpu, tuple):
        batch, pol_n = cpu
        batch = batch.copy()
    else:
        pol_n = int((cpu["chosen"] >= 0).sum())
        batch = {k: t.to(dev, non_blocking=True) for k, t in cpu.items()}
    chosen, z = batch.pop("chosen"), batch.pop("z")
    row_kind = batch.pop("row_kind", batch.pop("is_turn0", None))
    is_step, is_turn0, is_eot = row_kind == 0, row_kind == 1, row_kind == 2
    q_argmax = batch.pop("q_argmax")
    target_probs = batch.pop("target_probs", None)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        logits, value = model(batch)
    logits, value = logits.float(), value.float()
    ce_sum = entropy_sum = top1_sum = value.new_zeros(())
    q_top1_sum = tgt_ent_sum = value.new_zeros(())
    dueling = getattr(getattr(model, "config", None), "dueling_advantage", False)
    if dueling:
        extra = value.new_zeros(4)
    if logits.size(1) and pol_n:
        if pol_n != len(z):
            has_pol = chosen >= 0
            logits, chosen = logits[has_pol], chosen[has_pol]
            q_argmax = q_argmax[has_pol]
            if target_probs is not None:
                target_probs = target_probs[has_pol]
        lp = logits.log_softmax(-1)
        if dueling:
            rows = has_pol if pol_n != len(z) else slice(None)
            ce_vec, extra = advantage_loss(
                logits, chosen, z[rows], value[rows], batch["adv_target"][rows],
                batch["adv_vis"][rows], batch["action_pos"][rows] >= 0, **adv_options)
        elif target_probs is not None:
            # Padded actions have log probability -inf and zero target mass.
            positive = target_probs > 0
            ce_vec = -torch.where(positive, target_probs * lp, torch.zeros_like(lp)).sum(-1)
            tgt_ent_sum = -torch.where(positive, target_probs * target_probs.clamp_min(1e-12).log(),
                                       torch.zeros_like(target_probs)).sum()
        else:
            ce_vec = F.cross_entropy(logits, chosen, reduction="none")
        ce_sum = ce_vec.sum()
        with torch.no_grad():
            entropy_sum = -(lp.exp() * lp.nan_to_num()).sum()
            pred = logits.argmax(-1)
            top1_sum = pred.eq(chosen).sum()
            q_top1_sum = pred.eq(q_argmax).sum()
    bce = F.binary_cross_entropy_with_logits(value, z, reduction="none")
    w = torch.where(is_turn0, turn0_weight, torch.where(is_eot, eot_weight, value_weight))
    loss = (ce_sum + (bce * w).sum()) / len(z)
    with torch.no_grad():
        stats = torch.stack([loss * len(z), ce_sum, top1_sum, entropy_sum,
                             (bce * is_step).sum(), (bce * is_turn0).sum(),
                             is_step.sum(), is_turn0.sum(), q_top1_sum, tgt_ent_sum,
                             (bce * is_eot).sum(), is_eot.sum()])
        if dueling:
            stats = torch.cat((stats, extra))
    return loss, stats.detach(), value.detach(), z


def auc(scores, labels):
    pos = scores[labels == 1]
    neg = np.sort(scores[labels == 0])
    if not len(pos) or not len(neg):
        return None
    ranks = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(ranks.mean() / (2 * len(neg)))


def summarize(sums):
    loss, ce, top1, entropy, bce, mull, steps, turn0, q_top1, tgt_ent, eot, eot_n, *extra = sums.tolist()
    n = max(1, steps)
    metrics = dict(loss=loss / (steps + turn0 + eot_n), ce=ce / n, top1=top1 / n,
                q_top1=q_top1 / n, kl=(ce - tgt_ent) / n,
                entropy=entropy / n, bce=bce / n, pol_steps=int(steps),
                turn0_bce=mull / max(1, turn0), turn0_steps=int(turn0),
                eot_bce=eot / max(1, eot_n), eot_steps=int(eot_n))
    if extra:
        mae, visited, spread, pairs = extra
        metrics.update(adv_mae_pp=100 * mae / max(1, visited),
                       adv_spread_pp=100 * spread / max(1, pairs))
    return metrics


@torch.inference_mode()
def evaluate(model, cache, weight, turn0_weight, eot_weight=0.0, **adv_options):
    model.eval()
    sums = torch.zeros(16 if getattr(model.config, "dueling_advantage", False) else 12, device=next(model.parameters()).device, dtype=torch.float64)

    def predict(batches):
        predictions = []
        for cpu in batches:
            _, stats, value, z = forward(model, cpu, weight, turn0_weight, eot_weight, **adv_options)
            sums.add_(stats)
            predictions.append(torch.stack([value, z]))
        return torch.cat(predictions, dim=1).cpu() if predictions else torch.empty(2, 0)

    scores, z = predict(cache[0])
    mull, labels = predict(cache[1])
    eot_scores, eot_labels = predict(cache[2] if len(cache) > 2 else ())
    m = summarize(sums)
    metrics = {"val_" + k: v for k, v in m.items() if k != "pol_steps"}
    metrics["val_loss"] = m["ce"] + weight * m["bce"] + 0.5 * m["turn0_bce"]
    metrics["val_turn0_auc"] = auc(mull.numpy(), labels.numpy())
    metrics["val_eot_auc"] = auc(eot_scores.numpy(), eot_labels.numpy())
    if eot_weight > 0 and m["eot_steps"] > 0:
        metrics["val_loss"] += 0.25 * m["eot_bce"]
    metrics.update(val_steps=len(z), val_brier=(scores.sigmoid() - z).square().mean().item(),
                   val_auc=auc(scores.numpy(), z.numpy()))
    model.train()
    return metrics


def save(path, state):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def log(a, record):
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with (a.out_dir / "metrics.jsonl").open("a", encoding="utf8") as f:
        print(line, file=f)


def check_hand_slot(checkpoint, a):
    saved = checkpoint.get("config", {}).get("canonical_hand_slot", False)
    if saved != a.canonical_hand_slot:
        flag = "--canonical-hand-slot" if saved else "--no-canonical-hand-slot"
        raise ValueError(f"Checkpoint has canonical_hand_slot={saved}, use {flag}")


def load_init_weights(model, path, a):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check_hand_slot(state, a)
    convert = getattr(model.config, "dueling_advantage", False) and not state.get("config", {}).get("dueling_advantage", False)
    if "model" in state:
        if state.get("version", a.arch) != a.arch:
            raise ValueError("Warm-start checkpoint version mismatch")
        config = state.get("config", {})
        expected = dict(arch=a.arch, version=a.arch, n_card_tokens=a.n_card_tokens,
                        categorical=a.arch == "v6.2.3")
        for key, value in expected.items():
            if key in config and config[key] != value:
                raise ValueError(f"Warm-start checkpoint config mismatch: {key}")
        state = state["model"]
    model.load_state_dict(state)
    if convert:
        torch.nn.init.normal_(model.policy_head[-1].weight, std=0.01)
        torch.nn.init.zeros_(model.policy_head[-1].bias)


def main():
    started = time.monotonic()
    a = arguments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bf16 support required")
    torch.cuda.set_per_process_memory_fraction(0.65)
    paths = sorted({p.resolve() for d in a.data_dirs for p in d.glob("*.jsonl")})
    if not paths:
        raise ValueError("No JSONL shards")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    model = (V622Model(V622Config(version=a.arch, n_card_tokens=a.n_card_tokens,
                                  categorical=(a.arch == "v6.2.3"),
                                  dueling_advantage=a.dueling_advantage,
                                  canonical_hand_slot=a.canonical_hand_slot))
             if a.arch in ("v6.2.2", "v6.2.3")
             else V62RawPolicyModel(V62Config()))
    if a.init_ckpt:
        load_init_weights(model, a.init_ckpt, a)
    model.cuda()
    opt = optimizer(model, a)
    signature = hashlib.sha256(a.tokenizer.read_bytes())
    for path in paths:
        st = path.stat()
        signature.update(f"{path}:{st.st_size}:{st.st_mtime_ns}".encode())
    layout = (signature.hexdigest(), a.seed, a.workers, a.val_mod, a.micro_batch,
              a.bucket_size, a.grad_accum, a.turn0_repeat,
              a.policy_target, a.search_q_tau, a.search_q_blend, a.eot_weight > 0)
    if a.dueling_advantage or a.freeze_reader:
        layout += (a.dueling_advantage, a.freeze_reader)
    adv_options = dict(adv_loss_weight=a.adv_loss_weight, adv_unvis_margin=a.adv_unvis_margin,
                       adv_unvis_weight=a.adv_unvis_weight)
    step = seen = 0
    epoch = 1
    elapsed = 0.
    cursor = best = None
    if a.resume:
        cp = torch.load(a.resume, map_location="cpu", weights_only=True)
        check_hand_slot(cp, a)
        saved_layout = cp["layout"]
        if len(saved_layout) == 8:  # Legacy checkpoints used hard labels only.
            saved_layout += ("chosen", 0.015, 0.0)
        if len(saved_layout) == 11:
            saved_layout += (False,)
        if cp["version"] != a.arch or saved_layout != layout:
            raise ValueError("Resume requires matching version, data, seed, batching and policy settings")
        model.load_state_dict(cp["model"])
        opt.load_state_dict(cp["optimizer"])
        torch.set_rng_state(cp["rng"])
        torch.cuda.set_rng_state(cp["cuda_rng"])
        step, seen, epoch = cp["opt_step"], cp["seen_steps"], cp["epoch"]
        cursor, best, elapsed = cp["cursor"], cp["best_metrics"], cp["elapsed_s"]
        del cp
    if a.freeze_reader:
        model.reader.requires_grad_(False)
        model.build_card_cache(V62Tokenizer.load(a.tokenizer), allow_train=True)
    total = estimate(a, paths)
    print(f"{torch.cuda.get_device_name()} | {len(paths)} shards | estimated {total} updates",
          flush=True)
    cache = validation_cache(a, paths, a.val_max_steps)
    sums = torch.zeros(16 if getattr(model.config, "dueling_advantage", False) else 12, device=next(model.parameters()).device, dtype=torch.float64)
    window = 0
    tick = time.monotonic()

    def runtime():
        return elapsed + time.monotonic() - started

    def report():
        nonlocal window, tick
        if window:
            now = time.monotonic()
            log(a, dict(step=step, epoch=epoch, seen_steps=seen, lr=opt.param_groups[0]["lr"],
                        **summarize(sums), dec_per_sec=window / (now - tick),
                        elapsed_s=runtime(), vram_gib=torch.cuda.max_memory_allocated() / 2**30))
            sums.zero_()
            window = 0
            tick = now

    def checkpoint():
        nonlocal best, tick
        before = time.monotonic()
        metrics = dict(step=step, epoch=epoch,
                       **evaluate(model, cache, a.value_weight, a.turn0_weight, a.eot_weight, **adv_options))
        log(a, metrics)
        improved = best is None or metrics["val_loss"] < best["val_loss"]
        if improved:
            best = metrics
        state = dict(version=a.arch, config=dataclasses.asdict(model.config),
                     model=model.state_dict(), optimizer=opt.state_dict(), opt_step=step,
                     epoch=epoch, val_metrics=metrics, tokenizer_path=str(a.tokenizer),
                     best_metrics=best, seen_steps=seen, cursor=cursor, layout=layout,
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                     elapsed_s=runtime())
        if improved:
            save(a.out_dir / "best.pt", state)
        save(a.out_dir / "latest.pt", state)
        tick += time.monotonic() - before
        return metrics

    def capped():
        return 0 < a.max_opt_steps <= step

    while epoch <= a.epochs and not capped():
        if cursor is None:
            cursor = dict(counts=[0] * min(a.workers, len(paths)), next=0)
        # Checkpoints must count only consumed batches, excluding read-ahead.
        pending = deque()
        ahead = dict(counts=cursor["counts"].copy(), next=cursor["next"])
        device = next(model.parameters()).device
        current = torch.cuda.current_stream(device)
        with closing(stream(a, paths, epoch, ahead, pending)) as source, \
                closing(prefetch_cuda(source, device)) as batches:
            while not capped():
                group = list(islice(batches, a.grad_accum))
                if not group:
                    break
                n = sum(size for _, _, size, _ in group)
                opt.zero_grad(set_to_none=True)
                for gpu, pol_n, size, ready in group:
                    worker = pending.popleft()
                    cursor["counts"][worker] += 1
                    cursor["next"] = (worker + 1) % len(cursor["counts"])
                    current.wait_event(ready)
                    for tensor in gpu.values():
                        tensor.record_stream(current)
                    loss, stats, _, _ = forward(model, (gpu, pol_n), a.value_weight,
                                                a.turn0_weight, a.eot_weight, **adv_options)
                    # Equivalent to 1 / grad_accum for full micro-batches.
                    (loss * (size / n)).backward()
                    sums += stats
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip,
                                               error_if_nonfinite=True)
                step += 1
                for params in opt.param_groups:
                    params["lr"] = learning_rate(a, step, total)
                opt.step()
                seen += n
                window += n
                if step % a.log_every == 0:
                    report()
                if step % a.eval_every == 0 and not capped():
                    checkpoint()
        report()
        if capped() or epoch == a.epochs:
            break
        epoch += 1
        cursor = None

    if not capped() and a.val_max_steps:
        del cache
        cache = validation_cache(a, paths, 0)
    final = checkpoint()
    summary = dict(final_metrics=final, best_metrics=best, elapsed_s=runtime(),
                   opt_step=step, seen_steps=seen)
    tmp = a.out_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(a.out_dir / "summary.json")


if __name__ == "__main__":
    main()
