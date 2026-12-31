"""Packed-token v6.2.3 inference using PyTorch's variable-length CUDA attention.

All real sequences retain their own position indices and attention boundaries.
Only padding is removed; the weights and per-token operations are unchanged.
"""
from collections import Counter
import json
import os
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from v62.model import rotate
from .eval2x_lock import GRAPH_LOCK
from .graph_r1 import ACTIONS, CAP, Runner as DenseRunner


RUNNERS = {}
PACK_CAP = dict(CAP, component=48, entity=64, action=64)
ROW_BUCKETS = (1, 4, 8, 16, 32, 64, 128, 256)


def next_size(n, choices):
    return next((v for v in choices if n <= v), None)


def policy(model, batch, value_only=False):
    key = model, value_only
    if key not in RUNNERS:
        RUNNERS[key] = Runner(model, value_only)
    return RUNNERS[key](batch)


def forward(model, batch, max_len, value_only):
    x = model.tok_emb(batch["token_ids"])
    x = x + model._card_scaled[batch["card_gid"]]
    x = x + model._src_scaled[batch["src_gid"]]
    x = x + model._tgt_scaled[batch["tgt_gid"]]
    for kind in model.kinds:
        for prefix in ("", "src_", "tgt_"):
            x = x + model._ptr_cache[kind, prefix][batch[prefix + kind + "_id"].long()]
    for k, proj in model.numeric.items():
        x.index_add_(0, batch[k + "_idx"], proj(batch[k].to(x.dtype)).to(x.dtype))
    cos = model.cos[batch["seq_pos"]].unsqueeze(1)
    sin = model.sin[batch["seq_pos"]].unsqueeze(1)
    for block in model.game_blocks:
        q, k, v = block.qkv(block.norm1(x)).view(len(x), 3, block.heads, -1).unbind(1)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        y = torch.ops.aten._efficient_attention_forward(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), None,
            batch["cu"], batch["cu"], max_len, max_len, 0., 0)[0]
        x = x + block.out(y.reshape(len(x), -1))
        gate, h = block.up(block.norm2(x)).chunk(2, -1)
        x = x + block.down(F.silu(gate) * h)
    h = model.norm(x)
    values = model.value_head(h[batch["value_pos"]]).flatten()
    if value_only:
        return None, values
    features = torch.cat([h[batch[k].long().clamp_min(0)] * (batch[k] >= 0).unsqueeze(-1)
                          for k in ACTIONS], -1)
    logits = model.policy_head(features).squeeze(-1)
    if model.config.dueling_advantage:
        logits = torch.tanh(logits)
    return logits.masked_fill(batch["action_pos"] < 0, -torch.inf), values


class Bucket:
    def __init__(self, model, example, b, total, max_len, a, value_only):
        self.b, self.total, self.max_len, self.a = b, total, max_len, a
        self.value_only = value_only
        # Extra sequences contain only the unused tail of the flat token buffer.
        self.extra = (b*32 + max_len - 1) // max_len + 1
        schema = {}
        for k, t in example.items():
            if k in ("record_type", "mask", "card_slot") or k.endswith("ref_id"):
                continue
            name = k.removesuffix("_idx")
            if name in PACK_CAP:
                shape = (b * PACK_CAP[name], *t.shape[1:])
            elif k == "value_pos":
                shape = (b,)
            elif k in ACTIONS:
                shape = (b, a)
            else:
                shape = (total,)
            schema[k] = t.dtype, shape
        schema["seq_pos"] = torch.int32, (total,)
        schema["cu"] = torch.int32, (b + self.extra + 1,)
        layout = {}
        size = 0
        for k, (dtype, shape) in schema.items():
            start = (size + 127) // 128 * 128
            size = start + int(np.prod(shape)) * torch.empty((), dtype=dtype).element_size()
            layout[k] = (start, size, dtype, shape)
        self.host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.dev = torch.empty_like(self.host, device=model.tok_emb.weight.device)
        self.raw = self.host.numpy()

        def views(buf):
            return {k: buf[i:j].view(dt).view(shape) for k, (i,j,dt,shape) in layout.items()}
        self.cpu = {k: v.numpy() for k, v in views(self.host).items()}
        self.inputs = views(self.dev)
        self.host_output = torch.empty((b, 1+a), dtype=torch.float32, pin_memory=True)
        self.output = torch.empty_like(self.host_output, device=self.dev.device)
        self.graph = None

    def fill(self, batch, valid, lengths):
        n, width = valid.shape
        offsets = np.cumsum(lengths, dtype=np.int32) - lengths
        real = int(lengths.sum())
        self.raw.fill(0)
        cu = self.cpu["cu"]
        cu[1:n+1] = offsets + lengths
        cu[n+1:self.b+1] = np.arange(real+1, real+self.b-n+1, dtype=np.int32)
        start = int(cu[self.b])
        cu[self.b+1:] = np.minimum(start + np.arange(1, self.extra+1, dtype=np.int32)*self.max_len,
                                   self.total)
        self.cpu["seq_pos"][:real] = (np.arange(width, dtype=np.int32)[None, :] + np.zeros((n,1), np.int32))[valid]
        # Dummy tokens are independent sequences; their position values are irrelevant.
        for k, dst in self.cpu.items():
            if k in ("seq_pos", "cu"):
                continue
            src = batch[k].numpy()
            if k.endswith("_idx"):
                dst[:len(src)] = offsets[src // width] + src % width
                dst[len(src):] = self.total-1
            elif k == "value_pos":
                dst[:n] = offsets + src
            elif k in ACTIONS:
                dst.fill(-1)
                dst[:n, :src.shape[1]] = np.where(src >= 0, src + offsets[:, None], -1)
            elif k in PACK_CAP:
                dst[:len(src)] = src
            else:
                dst[:real] = src[valid]

    def compute(self, model):
        logits, values = forward(model, self.inputs, self.max_len, self.value_only)
        self.output[:, 0].copy_(values)
        if not self.value_only:
            self.output[:, 1:].copy_(logits)

    def capture(self, model, stream, pool):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.dev.copy_(self.host, non_blocking=True)
            self.compute(model)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                self.compute(model)
            finally:
                graph.capture_end()
            self.graph = graph
        torch.cuda.current_stream().wait_stream(stream)


class Runner:
    def __init__(self, model, value_only):
        self.model, self.value_only = model, value_only
        self.device = model.tok_emb.weight.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs, self.failed = {}, set()
        self.fallback = DenseRunner(model, value_only)
        self.stats = Counter()
        self.last = 0
        self.verify = os.getenv("STONE_GRAPH_VERIFY") == "1"

    def report(self, force=False):
        now = perf_counter()
        if force or now-self.last >= 10:
            self.last = now
            print("EVAL2X_PACKED " + json.dumps(dict(value_only=self.value_only, **self.stats)), flush=True)

    def __call__(self, batch):
        n, width = batch["token_ids"].shape
        actions = batch["action_pos"].shape[1]
        self.stats["calls"] += 1
        self.stats["rows"] += n
        valid = batch["mask"].numpy() if "mask" in batch else np.ones((n,width), np.bool_)
        lengths = valid.sum(1, dtype=np.int32)
        b = next_size(n, ROW_BUCKETS)
        a = 0 if self.value_only else next_size(actions, (32,64,128,256))
        max_len = next_size(width, (256,512,1024))
        total = int(lengths.sum()) + (b-n if b else 0) + 1
        # Small buckets are rounded less aggressively to avoid padding tiny calls.
        quantum = max(32, (b or 1)*32)
        total = ((total+quantum-1)//quantum)*quantum
        key = (b,total,max_len,a)

        def fallback(reason):
            self.stats["fallback_"+reason] += 1
            self.report()
            return self.fallback(batch)

        if (None in key or total > 32768 or key in self.failed or
                any(len(batch[k]) > b*cap for k,cap in PACK_CAP.items())):
            return fallback("shape")
        fresh = key not in self.graphs
        if fresh and (len(self.graphs) >= 240 or torch.cuda.mem_get_info(self.device)[0] < 4 << 30):
            return fallback("budget")
        start = perf_counter()
        try:
            slot = self.graphs.get(key)
            if fresh:
                slot = Bucket(self.model, batch, b, total, max_len, a, self.value_only)
            slot.fill(batch, valid, lengths)
            with GRAPH_LOCK:
                if fresh:
                    slot.capture(self.model, self.stream, self.pool)
                    self.graphs[key] = slot
                    self.stats["captures"] += 1
                    self.stats["capture_ms"] += (perf_counter()-start)*1000
                slot.dev.copy_(slot.host, non_blocking=True)
                slot.graph.replay()
                slot.host_output.copy_(slot.output, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            values = slot.host_output[:n, 0].clone()
            logits = None if self.value_only else slot.host_output[:n, 1:1+actions].clone()
        except RuntimeError as exc:
            if not any(s in str(exc).lower() for s in ("capture", "out of memory", "not supported", "offset increment")):
                raise
            self.failed.add(key)
            self.graphs.pop(key, None)
            print("EVAL2X_PACKED_ERROR", key, str(exc)[:300], flush=True)
            return fallback("cuda_error")
        self.stats["hits"] += 1
        self.stats["hit_rows"] += n
        self.stats["real_tokens"] += int(lengths.sum())
        self.stats["padded_tokens"] += total
        self.stats["dense_tokens"] += n*width
        self.stats["forward_ms"] += (perf_counter()-start)*1000
        if self.verify:
            ref_logits, ref_values = self.fallback.eager(batch)
            self.stats["verified_rows"] += n
            self.stats["value_max_abs"] = max(self.stats["value_max_abs"],
                float((values-ref_values.float().cpu()).abs().max()))
            if not self.value_only:
                mask = batch["action_pos"] >= 0
                ref = ref_logits.float().cpu()
                self.stats["logits_max_abs"] = max(self.stats["logits_max_abs"],
                    float((logits[mask]-ref[mask]).abs().max()) if mask.any() else 0.)
                self.stats["top1_diff"] += int((logits.argmax(1) != ref.argmax(1)).sum())
                self.stats["invalid_mask_errors"] += int((~torch.isneginf(logits[~mask])).sum())
        self.report()
        return logits, values
