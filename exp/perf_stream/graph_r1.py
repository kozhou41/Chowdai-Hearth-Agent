"""Single-worker R1 policy adapter. Outputs are borrowed until the next replay."""
import json
import os
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch
from .eval2x_lock import GRAPH_LOCK, workspace

ACTIONS = ("action_pos", "action_src_pos", "action_tgt_pos")
CAP = dict(dense=1, entity=48, event=128, component=16, deck=32, played=32, action=48)
RUNNERS = {}


def policy(model, batch, value_only=False):
    key = (model, value_only) if value_only else model
    if key not in RUNNERS:
        RUNNERS[key] = Runner(model, value_only=value_only)
    return RUNNERS[key](batch)


class Bucket:
    def __init__(self, model, batch, b, w, a, value_only=False, pin_output=False, caps=None, arena=None):
        self.w = w
        self.value_only = value_only
        self.pin_output = pin_output
        self.copy_only = arena is not None
        caps = CAP if caps is None else caps
        self.graph = None
        self.done = torch.cuda.Event()
        self.slices = {}
        size = 0
        for k, t in batch.items():
            if k in ("record_type", "mask", "card_slot") or (k.endswith("ref_id") and "ref" not in model.kinds):
                continue
            name = k.removesuffix("_idx")
            if name in caps:
                shape = (b * caps[name], *t.shape[1:])
            elif k == "value_pos":
                shape = (b,)
            else:
                shape = (b, a if k in ACTIONS else w)
            dtype = t.dtype
            start = (size + 127) // 128 * 128
            size = start + int(np.prod(shape)) * t.element_size()
            self.slices[k] = (start, size, dtype, shape)
        self.slices["mask"] = (size, size+b*w, torch.bool, (b,w))
        if arena is None:
            self.host = torch.empty(size+b*w, dtype=torch.uint8, pin_memory=True)
            self.dev = torch.empty_like(self.host, device=model.tok_emb.weight.device)
        else:
            self.host, self.dev = arena.buffers(size+b*w)

        def views(buf):
            return {k: buf[i:j].view(dt).view(shape)
                    for k, (i,j,dt,shape) in self.slices.items()}
        self.cpu = {k: v.numpy() for k,v in views(self.host).items()}
        self.inputs = views(self.dev)
        self.raw = self.host.numpy()
        self.sinks = np.arange(b*128, dtype=np.int32) % b * w + w-1
        if pin_output:
            self.host_out = torch.empty((b, 1+a), dtype=torch.float32, pin_memory=True)
            self.dev_out = torch.empty_like(self.host_out, device=self.dev.device)

    def fill(self, batch):
        n, width = batch["token_ids"].shape
        self.done.synchronize()
        self.raw.fill(0)
        for k, dst in self.cpu.items():
            if k == "mask":
                dst[:n, :width] = batch["mask"].numpy() if "mask" in batch else True
                dst[n:, 0] = True
                continue
            src = batch[k].numpy()
            if k.endswith("_idx"):
                # Numeric projections have biases. Send every unused add to a masked column.
                dst[:len(src)] = src + (src // width) * (self.w-width)
                dst[len(src):] = self.sinks[:len(dst)-len(src)]
            elif dst.ndim == 1:
                dst[:n] = src
            else:
                if k in ACTIONS:
                    dst.fill(-1)
                dst[:len(src), :src.shape[1]] = src
        self.dev.copy_(self.host, non_blocking=True)
        self.done.record()

    def forward(self, model):
        return model({k: v.bfloat16() if v.is_floating_point() else v
                      for k,v in self.inputs.items()}, value_only=self.value_only)

    def compute(self, model):
        output = self.forward(model)
        if not self.copy_only:
            self.output = output
        if self.pin_output:
            self.dev_out[:, 0].copy_(output[1])
            if not self.value_only:
                self.dev_out[:, 1:].copy_(output[0])

    def capture(self, model, stream, pool=None):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.compute(model)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                self.compute(model)
            finally:
                graph.capture_end()
            self.graph = graph
        torch.cuda.current_stream().wait_stream(stream)


class Runner:
    def __init__(self, model, value_only=False):
        self.model = model
        self.value_only = value_only
        self.eval2x = os.getenv("STONE_EVAL2X_GRAPH") == "1"
        self.tight = self.eval2x and os.getenv("STONE_EVAL2X_TIGHT") == "1"
        self.pin_output = self.eval2x and os.getenv("STONE_EVAL2X_PIN_OUTPUT") == "1"
        self.dynamic_cap = self.eval2x and os.getenv("STONE_EVAL2X_DYNAMIC_CAP") == "1"
        self.device = model.tok_emb.weight.device
        self.verify = os.getenv("STONE_GRAPH_VERIFY") == "1"
        self.workspace = workspace(self.device) if self.pin_output and not self.verify else None
        self.stream = self.workspace.stream if self.workspace else torch.cuda.Stream(device=self.device)
        self.pool = self.workspace.pool if self.workspace else torch.cuda.graph_pool_handle() if self.eval2x else None
        self.cache = {}
        self.seen = Counter()
        self.failed = set()
        self.path = os.getenv("STONE_GRAPH_STATS")
        self.last = 0
        self.stats = dict(calls=0, hits=0, rows=0, hit_rows=0, captures=0, capture_ms=0.,
                          failures=0, fallback=Counter(), buckets=Counter(), verify={})

    def eager(self, batch):
        fn = getattr(self.model, "_eval2x_reference_forward", self.model) if self.verify else self.model
        return fn({k: v.to(self.device, dtype=torch.bfloat16 if v.is_floating_point()
                            else v.dtype, non_blocking=True) for k,v in batch.items()}, value_only=self.value_only)

    def flush(self, force=False):
        now = time.monotonic()
        if not force and now-self.last < 0.5:
            return
        self.last = now
        s = self.stats
        if self.workspace:
            s.update(lane_graphs=self.workspace.budget.count, arena_bytes=self.workspace.capacity,
                     reserved_bytes=torch.cuda.memory_reserved(self.device))
        s.update(hit_rate=s["hits"]/max(1,s["calls"]), row_hit_rate=s["hit_rows"]/max(1,s["rows"]),
                 peak_allocated=torch.cuda.max_memory_allocated(self.device),
                 peak_reserved=torch.cuda.max_memory_reserved(self.device), timestamp=time.time())
        if self.path:
            path = Path(self.path)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_text(json.dumps(s, allow_nan=False), encoding="utf8")
                tmp.replace(path)
            except OSError as exc:
                s["write_error"] = str(exc)
        if self.eval2x and now - getattr(self, "last_print", 0) >= 10:
            self.last_print = now
            print("EVAL2X_V62_GRAPH " + json.dumps(dict(value_only=self.value_only, **s)), flush=True)

    def compare(self, name, actual, ref, valid):
        d = self.stats["verify"].setdefault(name, Counter())
        d["batches"] += 1
        d["rows"] += len(valid)
        x, y = actual
        u, v = ref
        if not self.value_only:
            d["top1_diff"] += (x.argmax(1) != u.argmax(1)).sum().item()
        pairs = [("value", y, v)]
        if not self.value_only:
            pairs.append(("logits", x[valid], u[valid]))
        for key, p, q in pairs:
            err = (p.float()-q.float()).abs()
            d[key+"_nonfinite"] += (~torch.isfinite(err)).sum().item()
            if err.numel():
                d[key+"_max_abs"] = max(d[key+"_max_abs"], err.nan_to_num().max().item())
        if not self.value_only:
            d["invalid_mask_errors"] += (~torch.isneginf(x[~valid])).sum().item()

    @torch.inference_mode()
    def __call__(self, batch):
        n, width = batch["token_ids"].shape
        actions = batch["action_pos"].shape[1]
        s = self.stats
        s["calls"] += 1
        s["rows"] += n

        def fallback(reason):
            s["fallback"][reason] += 1
            self.flush()
            return self.eager(batch)

        buckets = ((1,4,8,16,24,32,48,64,96,128,192,256) if self.tight else
                   (1,4,8,16,32,64,128) if self.eval2x else (1,2,4,8,12,16,24,32,48,64,96,128))
        b = next((i for i in buckets if i >= n), None)
        w = (width//32+1)*32 if self.tight or not self.eval2x else (width//64+1)*64
        a = 0 if self.value_only else max(64, (actions+63)//64*64)
        key = (b,w,a)
        if not b or w > self.model.config.max_seq_len or a > 256 or b*w > 32768:
            return fallback("shape")
        caps = (dict(CAP, event=min(128,w), entity=min(64,w), component=min(64,max(16,w//2)),
                     action=0 if self.value_only else min(128,a)) if self.dynamic_cap else CAP)
        for k, cap in caps.items():
            if len(batch[k]) > b*cap:
                return fallback("capacity_"+k)
        if key in self.failed:
            return fallback("disabled_bucket")
        fresh = key not in self.cache
        capture = fresh
        if fresh and self.workspace:
            self.seen[key] += 1
            capture = self.workspace.budget.admit(self.seen[key], len(self.cache), 40 if self.value_only else 56)
        if capture:
            if len(self.cache) >= (192 if self.tight else 80 if self.eval2x else 36) or torch.cuda.mem_get_info(self.device)[0] < (3<<30) + b*w*65536:
                if not self.workspace:
                    return fallback("memory_or_bucket_limit")
                capture = False
        try:
            if fresh:
                start = time.monotonic()
                slot = Bucket(self.model, batch, b, w, a, self.value_only, self.pin_output, caps, self.workspace)
            else:
                slot = self.cache[key]
            slot.fill(batch)
            with GRAPH_LOCK:
                if capture:
                    slot.capture(self.model, self.stream, self.pool)
                    self.cache[key] = slot
                    if self.workspace:
                        self.workspace.budget.count += 1
                    s["captures"] += 1
                    s["capture_ms"] += (time.monotonic()-start)*1000
                if fresh and not capture:
                    # Same BF16 padded shape and masked sink positions as a replay.
                    slot.compute(self.model)
                else:
                    slot.graph.replay()
                if self.pin_output:
                    slot.host_out.copy_(slot.dev_out, non_blocking=True)
            if self.pin_output and not self.verify:
                torch.cuda.current_stream().synchronize()
                result = (None if self.value_only else slot.host_out[:n,1:1+actions], slot.host_out[:n,0])
            else:
                result = (None if self.value_only else slot.output[0][:n,:actions], slot.output[1][:n])
        except Exception as exc:
            if self.workspace:
                # Do not overwrite the shared host buffer with an outstanding H2D.
                torch.cuda.current_stream(self.device).synchronize()
            self.failed.add(key)
            self.cache.pop(key, None)
            s["failures"] += 1
            s["last_error"] = repr(exc)[:600]
            return fallback(type(exc).__name__)
        if self.verify:
            valid = batch["action_pos"].to(self.device) >= 0
            ref = self.eager(batch)
            padded = slot.forward(self.model)
            padded = (None if self.value_only else padded[0][:n,:actions], padded[1][:n])
            self.compare("graph_vs_eager", result, ref, valid)
            self.compare("graph_vs_padded", result, padded, valid)
            self.compare("padding_vs_eager", padded, ref, valid)
            if original := getattr(self.model, "_eval2x_reference_forward", None):
                original_padded = original({k: v.bfloat16() if v.is_floating_point() else v
                                            for k,v in slot.inputs.items()}, value_only=self.value_only)
                original_padded = (None if self.value_only else original_padded[0][:n,:actions],
                                   original_padded[1][:n])
                self.compare("fused_vs_original_padded", padded, original_padded, valid)
            if self.pin_output:
                torch.cuda.current_stream().synchronize()
                torch.testing.assert_close(slot.host_out[:n,0], result[1].float().cpu(), rtol=0, atol=0)
                if not self.value_only:
                    torch.testing.assert_close(slot.host_out[:n,1:1+actions], result[0].float().cpu(), rtol=0, atol=0)
                s["verify"]["pinned_rows"] = s["verify"].get("pinned_rows",0) + n
        if fresh and not capture:
            s["uncaptured"] = s.get("uncaptured", 0) + 1
            s["uncaptured_rows"] = s.get("uncaptured_rows", 0) + n
        else:
            s["hits"] += 1
            s["hit_rows"] += n
        s["buckets"][str(key)] += 1
        self.flush(capture)
        return result
