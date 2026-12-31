"""CUDA graph coordination for the static evaluation worker."""
import os
from threading import RLock, local

import torch

GRAPH_LOCK = RLock()
_lanes = local()


class GraphBudget:
    """Count graphs across models, not per (model, head). Never evict and recapture."""

    def __init__(self, limit=320, min_uses=3):
        self.limit, self.min_uses = limit, min_uses
        self.count = 0

    def admit(self, uses, resident, limit):
        # Reserve the last half for more frequent shapes instead of the first
        # unusual long games seen during startup.
        threshold = self.min_uses * (4 if resident * 2 >= limit or self.count * 2 >= self.limit else 1)
        return self.count < self.limit and resident < limit and uses >= threshold


class GraphWorkspace:
    """One synchronous lane owns its capture stream, temporary pool and I/O arena.

    Graphs have no dependencies on other graphs' intermediates. Callers copy out
    results and synchronize before another graph can use the same storage.
    The submission lock alone is NOT sufficient to share across worker threads.
    """

    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.pool = torch.cuda.graph_pool_handle()
        self.budget = GraphBudget()
        self.capacity = 0

    def buffers(self, size):
        if size > self.capacity:
            capacity = 1 << (size - 1).bit_length()
            host = torch.empty(capacity, dtype=torch.uint8, pin_memory=True)
            dev = torch.empty_like(host, device=self.device)
            self.host, self.dev, self.capacity = host, dev, capacity
        # Older captured addresses stay alive through their tensor views.
        return self.host[:size], self.dev[:size]


def workspace(device):
    if os.getenv("STONE_EVAL2X_COMPACT") != "1":
        return None
    device = torch.device(device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if not hasattr(_lanes, "devices"):
        _lanes.devices = {}
    if device not in _lanes.devices:
        _lanes.devices[device] = GraphWorkspace(device)
    return _lanes.devices[device]
