"""CUDA graph cache and eager input packing for AutoStone sampling."""

from collections import Counter, defaultdict, namedtuple
from copy import copy
from math import frexp, ldexp, prod
import struct
from threading import Lock
from time import perf_counter
from weakref import WeakKeyDictionary

import numpy as np
import torch

from train_autostone import (EVENT_FIELDS, AutoStoneNet, mask_eot_dead_features_row,
                            normalize_comp_roles_rows, state_fields, strip_global_dead_tags_row)

try:
    from autostone_native_validate import try_gather, try_pack
except ImportError:
    def try_pack(*args):
        return NotImplemented
    try_gather = try_pack


_MIB = 1024 * 1024
_BATCH_BUCKETS = (4, 16, 32, 64, 128, 256, 512)
_PADDED_BATCHES = (*_BATCH_BUCKETS, 1024)
_TOKEN_BUCKETS = (20, 28, 36, 48, 64)
_ACTION_BUCKETS = (8, 16, 32, 64)
_COARSE_WIDTHS = ((36, 16), (48, 32), (64, 64))
# Keep the FP32 retry cache and stable sampling on their original shapes.
_PADDED_WIDTHS = ((24, 16), (32, 16), (44, 32), (64, 64))
_PADDED_TOKENS = tuple(t for t, _ in _PADDED_WIDTHS)
_RESPONSE_COLUMNS = np.arange(66, dtype=np.uint8)
# Measured milliseconds per 512 rows, including copies, on the 4070 Ti SUPER.
_PADDED_MS = (3.46, 4.29, 6.20, 10.77)
# A second staging pass and graph launch must save at least this much
# compute. Small tail batches otherwise spend more on launches than padding.
_SPLIT_MARGIN_MS = 0.375
_TIE_BUCKETS = (4, 16, 32, 64)
_MAX_DECK_CARDS = 32
_WIDTH_BUCKETS = (32, 64)
_FULL_POLICY_BUCKETS = (1, 4, 16)
_FULL_VALUE_BUCKETS = (4, 16, 32, 64)
_HISTORY_BUCKETS = (32, 96, 256)
_MAX_GRAPH_EVENTS = 8192
_MAX_GRAPHS = 64
_MAX_PARENT_GRAPHS = 24
_MAX_GRAPH_BYTES = 1536 * _MIB  # Per model: private pool and persistent CUDA buffers.
# Capturing all padded widths in ascending batch order uses ~2312 MiB
# on r12a. The process-wide reserved and free memory checks still apply.
_LARGE_GRAPH_BYTES = 2560 * _MIB
_MAX_TIE_GRAPH_BYTES = 512 * _MIB  # Shared by the FP32 retry caches of all loaded slots.
_MAX_PROCESS_RESERVED = 6144 * _MIB
_CAPTURE_HEADROOM = 128 * _MIB
_PRESSURE_CHECK_SECONDS = 1
_MAX_GRAPH_STATES = 32768
_MAX_EMBEDDING_ELEMENTS = 8 * 1024 * 1024
_CACHE = WeakKeyDictionary()
_FP16_CACHE = WeakKeyDictionary()
_STABLE_CACHE = WeakKeyDictionary()
_TIE_CACHE = WeakKeyDictionary()
_CUDA_LOCK = Lock()


def pack_eager_batch(rows, histories, device, config):
    """Pack an exact-shape eager batch, with histories already sliced by the caller."""
    groups = ((rows, state_fields(config, False)), (histories, EVENT_FIELDS))
    layout = {}
    size = 0

    def add_field(key, shape, dtype):
        nonlocal size
        dtype = np.dtype(dtype)
        offset = size + (-size % dtype.itemsize)
        size = offset + prod(shape) * dtype.itemsize
        layout[key] = (shape, dtype, offset, size)

    for source, fields in groups:
        for key, (dtype, tail) in fields.items():
            width = max((len(row.get(key, ())) for row in source), default=0)
            add_field(key, (len(source), width, *tail), np.int64 if dtype == np.int32 else np.float32)
    dense = np.stack([row["dense"] for row in rows])
    add_field("dense", dense.shape, dense.dtype)
    masks = {"tok_ids": "tok_mask", "act_info": "act_mask", "ev_src": "ev_mask"}
    for key, mask in masks.items():
        add_field(mask, layout[key][0][:2], np.bool_)
    add_field("ev_lengths", (len(histories),), np.int64 if histories else np.float32)

    storage = np.zeros(size, dtype=np.uint8)
    views = {key: np.ndarray(shape, dtype, buffer=storage, offset=offset)
             for key, (shape, dtype, offset, _) in layout.items()}
    views["dense"][...] = dense
    views["ev_lengths"][:] = [len(row["ev_src"]) for row in histories]
    for source, fields in groups:
        for key, (dtype, _) in fields.items():
            target = views[key]
            mask = views[masks[key]] if key in masks else None
            for i, row in enumerate(source):
                values = row.get(key)
                if values is not None and (length := len(values)):
                    if dtype == np.int32:
                        values = np.asarray(values)
                        if not np.can_cast(values.dtype, np.int32):
                            # Match pad_fields' int32 conversion before widening to long.
                            values = values.astype(np.int32)
                    target[i, :length] = values
                    if mask is not None:
                        mask[i, :length] = True

    # A blocking copy keeps the CPU storage lifetime local to this call.
    packed = torch.from_numpy(storage).to(device)
    return {key: packed[offset:end].view(torch.from_numpy(views[key]).dtype).view(shape)
            for key, (shape, _, offset, end) in layout.items()}


def _validate_slim(rows, cfg, vocab_size, policy, slot_count):
    """Vectorized fallback for history-free frames without the optional C extension."""
    def joined(*keys):
        arrays = [row[key].reshape(-1) for row in rows for key in keys]
        return arrays[0] if len(arrays) == 1 else np.concatenate(arrays)

    def check(values, limit, message):
        if values.min(initial=0) < 0 or values.max(initial=0) >= limit:
            raise ValueError(message)

    cards = ["deck", "played", "tok_ids"]
    floats = ["dense", "deck_counts", "played_counts", "tok_attrs"]
    if cfg.max_comp:
        cards.append("tok_comp_ids")
        check(joined("tok_comp_roles"), cfg.comp_role_vocab, "Invalid token component role")
    if policy:
        cards.append("act_ids")
        floats.append("act_flags")
        info = np.concatenate([row["act_info"] for row in rows])
        check(info[:, 0], 12, "Invalid action type or entity pointer")
        lengths = np.repeat([len(row["tok_ids"]) for row in rows], [len(row["act_info"]) for row in rows])
        if (info[:, 1:3] > lengths[:, None]).any():
            raise ValueError("Invalid action type or entity pointer")
    check(joined(*cards), vocab_size + 1, "Card ID outside the checkpoint vocabulary")
    check(joined("tok_zone"), 9, "Invalid entity zone")
    check(joined("tok_slot"), slot_count, "Invalid entity slot")
    if not np.isfinite(joined(*floats)).all():
        raise ValueError("Nonfinite slim wire feature")


def _validate(rows, cfg, vocab_size, policy, slot_count=256):
    slim = [row for row in rows if row.get("_premasked")]
    if slim:
        _validate_slim(slim, cfg, vocab_size, policy, slot_count)
        if len(slim) == len(rows):
            return
        rows = [row for row in rows if not row.get("_premasked")]
    metadata_limits = (cfg.ev_type_vocab, 2, 7, 16, 64)
    for row in rows:
        cards = [row[key] for key in ("deck", "played", "tok_ids", "ev_src", "ev_tgt")]
        if cfg.max_comp:
            cards.append(row["tok_comp_ids"])
            roles = row["tok_comp_roles"]
            if roles.max(initial=0) >= cfg.comp_role_vocab or roles.min(initial=0) < 0:
                raise ValueError("Invalid token component role")
        if policy:
            cards.append(row["act_ids"])
            info = row["act_info"]
            kind = info[:, 0]
            if kind.min(initial=0) < 0 or kind.max(initial=0) >= 12 or (
                info[:, 1:3].max(initial=0) > len(row["tok_ids"])
            ):
                raise ValueError("Invalid action type or entity pointer")
        if any(ids.min(initial=0) < 0 or ids.max(initial=0) > vocab_size for ids in cards):
            raise ValueError("Card ID outside the checkpoint vocabulary")
        zones = row["tok_zone"]
        if zones.min(initial=0) < 0 or zones.max(initial=0) >= 9:
            raise ValueError("Invalid entity zone")
        meta = row["ev_meta"]
        if meta.min(initial=0) < 0 or (meta.max(axis=0, initial=0) >= metadata_limits).any():
            raise ValueError("Invalid event metadata")
        # Reject unsafe embedding indices before submitting them to CUDA.
        if row["tok_slot"].min(initial=0) < 0 or row["tok_slot"].max(initial=0) >= slot_count:
            raise ValueError("Invalid entity slot")


def prepare_policy_rows(rows, cfg, global_strip_ids=frozenset()):
    version = getattr(cfg, "eot_mask_version", 1)
    if (not global_strip_ids and version != 3) or all(row.get("_premasked") for row in rows):
        return rows
    prepared = []
    for row in rows:
        if row.get("_premasked"):
            prepared.append(row)
            continue
        row = strip_global_dead_tags_row(row, global_strip_ids, version=version)
        if np.asarray(row["tok_slot"]).min(initial=0) < 0:
            raise ValueError("Invalid entity slot after global tag stripping")
        info = np.asarray(row["act_info"])
        if info.size and info[:, 1:3].max(initial=0) > len(row["tok_ids"]):
            raise ValueError("Invalid action entity pointer after global tag stripping")
        prepared.append(row)
    return prepared


def prepare_value_rows(rows, cfg, tag406_id=0, *, global_strip_ids=frozenset(), eot_strip_ids=None):
    version = getattr(cfg, "eot_mask_version", 1)
    strip_global = bool(global_strip_ids) or version == 3
    if (not cfg.mask_eot_dead_features and not strip_global) or all(row.get("_premasked") for row in rows):
        return rows
    prepared = []
    for row in rows:
        if row.get("_premasked"):
            prepared.append(row)
            continue
        meta = row["ev_meta"]
        mask_eot = cfg.mask_eot_dead_features and len(meta) and meta[-1][0] == 6 and meta[-1][1] == 1
        if mask_eot:
            row = mask_eot_dead_features_row(row, tag406_id, version=version, strip_ids=eot_strip_ids,
                                             global_strip_ids=global_strip_ids)
        elif strip_global:
            row = strip_global_dead_tags_row(row, global_strip_ids, version=version)
        if (mask_eot or strip_global) and np.asarray(row["tok_slot"]).min(initial=0) < 0:
            raise ValueError("Invalid entity slot after value preprocessing")
        prepared.append(row)
    return prepared


def validate_results(results, policy):
    if not policy:
        if not np.isfinite(results).all():
            raise ValueError("Nonfinite value logit")
    elif isinstance(results, TensorPolicy):
        valid = np.arange(results.data.shape[1]) <= results.lengths[:, None]
        if not np.isfinite(results.data[valid]).all():
            raise ValueError("Nonfinite inference logit")
    elif any(not np.isfinite(value) or not np.isfinite(logits).all() for value, logits in results):
        raise ValueError("Nonfinite inference logit")


def _bucket(size, buckets):
    return next((bucket for bucket in buckets if size <= bucket), None)


def _sampling_widths(decks, tokens, actions):
    tokens = _bucket(tokens, _TOKEN_BUCKETS)
    actions = _bucket(actions, _ACTION_BUCKETS) if actions is not None else 0
    if decks > _MAX_DECK_CARDS or tokens is None or actions is None:
        return None
    return _MAX_DECK_CARDS, tokens, actions


def _sampling_shape(size, widths):
    count = _bucket(size, _BATCH_BUCKETS)
    if count is None or widths is None or count * max(widths[1:]) > _MAX_GRAPH_STATES:
        return None
    return count, *widths


def _shape(rows, policy, max_events=None):
    decks = max((max(len(r.get("deck", ())), len(r.get("played", ()))) for r in rows), default=0)
    tokens = max((len(r["tok_ids"]) for r in rows), default=0)
    actions = max((len(r.get("act_info", ())) for r in rows), default=0) if policy else None
    if max_events is None:
        return _sampling_shape(len(rows), _sampling_widths(decks, tokens, actions))
    # Fixed state widths leave the graph slots for batch and history variation.
    count = _bucket(len(rows), _FULL_POLICY_BUCKETS if policy else _FULL_VALUE_BUCKETS)
    tokens = _bucket(tokens, _WIDTH_BUCKETS[-1:])
    actions = _bucket(actions, _WIDTH_BUCKETS[-1:]) if policy else 0
    if count is None or decks > _MAX_DECK_CARDS or tokens is None or actions is None:
        return None
    if count * max(tokens, actions) > _MAX_GRAPH_STATES:
        return None
    shape = count, _MAX_DECK_CARDS, tokens, actions
    longest = min(max_events, max(len(row["ev_meta"]) for row in rows))
    history = min(max_events, _bucket(longest, _HISTORY_BUCKETS))
    # Longer policy batches tend to pay for both replay and a full eager tie retry.
    if count * history > _MAX_GRAPH_EVENTS or (policy and count > 4 and history > 96):
        return None
    return (*shape, history)


def _row_widths(row, policy):
    widths = getattr(row, "widths", None)
    if widths is None:
        decks = max(len(row["deck"]), len(row["played"]))
        return _sampling_widths(decks, len(row["tok_ids"]), len(row["act_info"]) if policy else None)
    deck, played, tokens, actions = widths
    return _sampling_widths(max(deck, played), tokens, actions if policy else None)


def _coarse_widths(widths):
    tokens, actions = max(w[1] for w in widths), max(w[2] for w in widths)
    t, a = next((t, a) for t, a in _COARSE_WIDTHS if t >= tokens and a >= actions)
    return _MAX_DECK_CARDS, t, a if actions else 0


def _lengths(rows, policy):
    if hasattr(rows, "lengths"):
        return rows.lengths
    return np.asarray([getattr(row, "widths", None) or
                       (len(row["deck"]), len(row["played"]), len(row["tok_ids"]),
                        len(row["act_info"]) if policy else 0) for row in rows])


def _retry_shape(lengths):
    deck, played, tokens, actions = lengths.max(axis=0)
    cards = 32 if max(deck, played) <= 32 else 64
    t, a = next((t, a) for t, a in _COARSE_WIDTHS if t >= tokens and a >= actions)
    return _bucket(len(lengths), _TIE_BUCKETS), cards, t, a


def _padded_partitions(lengths, policy):
    """Choose up to three contiguous width tiers, charging for actual graph capacities."""
    deck, played, tokens, actions = lengths.T
    tier = np.searchsorted(_PADDED_TOKENS, tokens)
    if policy:
        tier[(actions > 16) & (tier < 2)] = 2
        tier[actions > 32] = 3
    tier[np.maximum(deck, played) > 32] = 3
    overflow = lengths.max(axis=1) > 64
    tier[overflow] = 4
    counts = np.bincount(tier, minlength=5).tolist()
    active = [i for i, n in enumerate(counts[:4]) if n]
    if active:
        # Four widths leave at most seven viable plans. Merging can cost
        # less when a split rounds both halves up to the next batch size.
        limit = _PADDED_BATCHES[-1]
        def cost(start, end):
            n = sum(counts[start:end + 1])
            full, rest = divmod(n, limit)
            capacity = full * limit + (_bucket(rest, _PADDED_BATCHES) if rest else 0)
            return capacity * _PADDED_MS[end] / 512 + _SPLIT_MARGIN_MS

        plans = [((0, active[-1]),)]
        if len(lengths) > 16:
            for i in active[:-1]:
                plans.append(((0, i), (i + 1, active[-1])))
                for j in active[:-1]:
                    if j > i:
                        plans.append(((0, i), (i + 1, j), (j + 1, active[-1])))
        plan = min(plans, key=lambda p: sum(cost(lo, hi) for lo, hi in p))
        for lo, hi in plan:
            tokens, actions = _PADDED_WIDTHS[hi]
            indices = (range(len(lengths)) if len(plan) == 1 and not counts[4]
                       else np.flatnonzero((tier >= lo) & (tier <= hi)).tolist())
            for start in range(0, len(indices), limit):
                chunk = indices[start:start + limit]
                shape = (_bucket(len(chunk), _PADDED_BATCHES), 64 if tokens == 64 else 32,
                         tokens, actions if policy else 0)
                yield shape, chunk
    if counts[4]:
        yield None, np.flatnonzero(overflow).tolist()


def _select(rows, indices):
    if len(indices) == len(rows):
        return rows
    return rows[indices] if hasattr(rows, "columns") else [rows[i] for i in indices]


def _partitions(rows, policy, max_events, *, coalesce=False, padded_coarse=False):
    if max_events is not None:
        yield _shape(rows, policy, max_events), range(len(rows))
        return

    if padded_coarse:
        yield from _padded_partitions(_lengths(rows, policy), policy)
        return

    groups = defaultdict(list)
    if hasattr(rows, "columns"):
        # Preserve slim grouping and tie order when only the transport changes.
        deck, played, tokens, actions = rows.lengths.T
        codes = np.searchsorted(_TOKEN_BUCKETS, tokens) * len(_ACTION_BUCKETS)
        if policy:
            codes += np.searchsorted(_ACTION_BUCKETS, actions)
        codes[np.maximum(deck, played) > _MAX_DECK_CARDS] = -1
        keys, first = np.unique(codes, return_index=True)
        for index in np.argsort(first):
            key = keys[index]
            t, a = divmod(int(key), len(_ACTION_BUCKETS))
            widths = None if key < 0 else (_MAX_DECK_CARDS, _TOKEN_BUCKETS[t], _ACTION_BUCKETS[a] if policy else 0)
            groups[widths] = np.flatnonzero(codes == key).tolist()
    else:
        for i, row in enumerate(rows):
            groups[_row_widths(row, policy)].append(i)

    if coalesce:
        # One parent graph for a small batch or the sparse tail of a large
        # batch. Keep dense groups tight and never pad an oversized input down.
        sparse = [w for w, ids in groups.items() if w is not None and (len(rows) <= 64 or len(ids) < 32)]
        if sparse:
            indices = [i for w in sparse for i in groups.pop(w)]
            parent = groups[_coarse_widths(sparse)]
            parent.extend(indices)
            parent.sort()  # Keep original order, including when the whole batch is reused.

    # Spend scarce capture slots on the largest groups first.
    limit = _BATCH_BUCKETS[-1]
    for widths, indices in sorted(groups.items(), key=lambda item: -len(item[1])):
        for start in range(0, len(indices), limit):
            chunk = indices[start:start + limit]
            yield _sampling_shape(len(chunk), widths), chunk


_Parent = namedtuple("_Parent", ("widths", "shapes"))


def _parent_groups(jobs):
    # Enlarging T or A inside a GEMM changes BF16 rounding, even when every
    # padded entry is masked. Capture the original kernels together instead.
    groups = defaultdict(list)
    for i, (shape, _, _) in enumerate(jobs):
        groups[(shape[1], *_coarse_widths((shape[1:],))[1:])].append(i)
    for widths, indices in groups.items():
        indices.sort(key=lambda i: jobs[i][0])
        yield _Parent(widths, tuple(jobs[i][0] for i in indices)), indices


class _ServingLookup:
    """Select a bit-exact projection table for each flattened GEMM size."""

    def __init__(self, table, project, role_vocab=8):
        self.tables = [table]
        self.project = project
        self.role_vocab = role_vocab
        self.by_size = {}

    def _select(self, size, components):
        # cuBLAS can change reduction order with the flattened row count.
        # Compare all entries once during warmup, never during capture/replay.
        if size < 32:  # Smaller than the smallest graph projection.
            return None
        candidate = torch.empty_like(self.tables[0])
        offsets = torch.arange(size, device=candidate.device)
        for start in range(0, len(candidate), size):
            index = (offsets + start).clamp_max_(len(candidate) - 1)
            actual = (self.project(index // self.role_vocab, index % self.role_vocab)
                      if components else self.project(index))
            chunk = candidate[start:start + size]
            chunk.copy_(actual[:len(chunk)])
        for table in self.tables:
            if torch.equal(candidate.view(torch.uint8), table.view(torch.uint8)):
                return table
        # One alternate covers the second reduction order on Ada. Unusual
        # kernels beyond that use the original projection to bound cache size.
        if len(self.tables) == 1:
            self.tables.append(candidate)
            return candidate
        return None

    def __call__(self, ids, roles=None):
        table = self.tables[0]
        if self.project is not None:
            size = ids.numel()
            if size not in self.by_size:
                self.by_size[size] = self._select(size, roles is not None)
            table = self.by_size[size]
            if table is None:
                return self.project(ids) if roles is None else self.project(ids, roles)
        index = ids if roles is None else ids * self.role_vocab + roles
        return torch.nn.functional.embedding(index, table)


def _serving_bytes(serving):
    return sum(table.nbytes for lookup in (serving.embed_card, serving.project_components, serving.project_fallback)
               for table in lookup.tables)


class _FloatProjection(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            return self.layer(x.float())


@torch.inference_mode()
def _serving_model(model, device, *, fp32=False, dtype=torch.bfloat16):
    count, width = model.card_delta.weight.shape
    if count * width > _MAX_EMBEDDING_ELEMENTS:
        return None, 0
    # Retry tables must be computed from FP32 weights, never from BF16 tables.
    ids = torch.arange(count, device=device)
    with torch.autocast("cuda", dtype=dtype, enabled=not fp32):
        cards = model.embed_card(ids)
        comp_table = model.comp_proj(cards[:, None, :] + model.comp_role_emb.weight).view(-1, width)
        tok_fallback_table = model.tok_proj(cards)
    # Bind to a shallow copy so the weak-key cache never owns the original model.
    reference = copy(model)
    serving = copy(model)
    if dtype == torch.float16 and not fp32:
        # Token attribute 8 can reach 4.29e8 in real games. Keep both
        # projections into the residual stream wide and preserve the final
        # scalar score before FP16 rounding can merge distinct actions.
        serving._modules = model._modules.copy()
        for name in ("zone_attr_proj", "tok_proj", "pol_head2"):
            setattr(serving, name, _FloatProjection(getattr(model, name)))
    # A single FP32 table per projection bounds retry memory. The ordinary
    # BF16 path still checks the exact reduction order for each flattened size.
    check_order = not fp32 and dtype == torch.bfloat16
    serving.embed_card = _ServingLookup(cards, reference.embed_card if check_order else None)
    serving.project_components = _ServingLookup(comp_table, reference.project_components if check_order else None,
                                               model.config.comp_role_vocab)
    serving.project_fallback = _ServingLookup(tok_fallback_table, reference.project_fallback if check_order else None)
    return serving, _serving_bytes(serving)


def _tie_margin(best, full_history=False):
    # Shape-dependent BF16 rounding can split a tie.
    ulp = ldexp(1.0, frexp(float(best))[1] - 7)
    # History adds BF16 attention and another padded axis before the policy head.
    return max(.03125, 2 * ulp) if full_history else max(.01, ulp)


def _near_policy_tie(logits, full_history=False):
    if len(logits) < 2:
        return False
    second, best = np.partition(logits, -2)[-2:]
    return float(best) - float(second) <= _tie_margin(best, full_history)


def _needs_eager_policy(row, logits, full_history=False):
    if not _near_policy_tie(logits, full_history):
        return False
    best = logits.max()
    contenders = np.flatnonzero(logits.astype(np.float64) >= float(best) - _tie_margin(best, full_history))
    if (logits[contenders] != best).any():
        return True
    # Equal BF16 scores alone do not prove a true tie. Identical action
    # inputs do, since the policy head scores each action independently.
    return any((row[key][contenders] != row[key][contenders[0]]).any()
               for key in ("act_info", "act_ids", "act_flags"))


# Calibrated with the FP32 score head on r12a-mild rollout states.
# The FP16 ULP of the absolute score would overstate the risk of a flip.
_FP16_TIE_MARGIN = .00025


def _different_actions(columns, batch, candidate, winner, fp16):
    """Compare only ambiguous actions, including identical copies in hand."""
    different = np.zeros(len(candidate), dtype=bool)
    for key in ("act_ids", "act_flags", "act_info"):
        col = columns[key]
        left, right = col[batch, candidate], col[batch, winner]
        if key != "act_info" or not fp16:
            different |= (left != right).any(axis=1)
            continue
        different |= (left[:, (0, 3, 4)] != right[:, (0, 3, 4)]).any(axis=1)
        # The encoder has no positional signal besides the explicit slot.
        # Pointers into identical token features produce identical scores.
        for x, y in zip(left[:, 1:3].T, right[:, 1:3].T):
            different |= (x > 0) != (y > 0)
            check = (x != y) & (x > 0) & (y > 0)
            if check.any():
                b, i, j = batch[check], x[check] - 1, y[check] - 1
                for name, values in columns.items():
                    if name.startswith("tok_"):
                        different[check] |= (values[b, i] != values[b, j]).reshape(len(b), -1).any(1)
    return different


def _tensor_ties(rows, results, fp16):
    logits = results.data[:, 1:]
    if logits.shape[1] < 2:
        return []
    top = logits.argmax(1)
    best = logits[np.arange(len(top)), top]
    margin = _FP16_TIE_MARGIN if fp16 else np.maximum(.01, np.ldexp(1., np.frexp(best)[1] - 7))
    close = logits >= (best.astype(np.float64) - margin)[:, None]
    close[~np.isfinite(best) | ~np.isfinite(results.data[:, 0])] = False
    close[np.arange(len(top)), top] = False
    batch, action = np.nonzero(close)
    if not len(batch):
        return []
    different = _different_actions(rows.columns, batch, action, top[batch], fp16)
    if not fp16:
        different |= logits[batch, action] != best[batch]
    return np.unique(batch[different]).tolist()


def _fp16_tie(row, logits):
    if len(logits) < 2:
        return False
    top = logits.argmax()
    close = np.flatnonzero(logits.astype(np.float64) >= float(logits[top]) - _FP16_TIE_MARGIN)
    if len(close) < 2:
        return False
    columns = {key: row[key][None] for key in ("act_info", "act_ids", "act_flags", "tok_ids",
               "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles")}
    return _different_actions(columns, np.zeros_like(close), close, np.full_like(close, top), True).any()


class StagingSlot(dict):
    """One pinned allocation for a listener, kept alive through all shape changes."""

    def __init__(self):
        super().__init__()
        # A listener must never touch the CUDA pinned allocator during capture.
        # Oversized frames fall back to packing on the inference thread.
        self.storage = torch.empty(32 * _MIB, dtype=torch.uint8, pin_memory=True)
        self.used = 0
        self.cache = {}
        self.wire = np.empty(0, np.uint8)
        self.jobs = None

    def snapshot(self, payload):
        if self.wire.size < len(payload):
            self.wire = np.empty(len(payload), np.uint8)
        target = self.wire[:len(payload)]
        np.copyto(target, np.frombuffer(payload, np.uint8))
        return memoryview(target).toreadonly()

    def reserve(self, size):
        start = (self.used + 63) & ~63
        self.used = start + size
        if self.used > self.storage.numel():
            raise MemoryError("AutoStone staging slot full")
        return self.storage[start:self.used]

    def lease(self, cfg, shapes):
        # Cache views, never allocations. A shape can land at different offsets
        # depending on the capacities of preceding tiers in the same wave.
        self.clear()
        self.used = 0
        for shape in shapes:
            key = self.used, shape
            cached = self.cache.get(key)
            if cached is None or cached[0].native_pack != (cfg, shape):
                tile = _PinnedTile(cfg, shape, self)
                if len(self.cache) == _MAX_GRAPHS:
                    self.cache.clear()
                self.cache[key] = tile, self.used
            else:
                tile, self.used = cached
            self[shape] = tile


class TensorPolicy:
    """Owned readback, with action lengths independent of the reusable SHM slot."""

    def __init__(self, data, lengths):
        self.data = data
        self.lengths = lengths

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return TensorPolicy(self.data[index], self.lengths[index])
        row = self.data[index]
        if np.isnan(row[0]):
            return None  # Mandatory eager retry, even with tie diagnostics.
        return row[0], row[1:1 + int(self.lengths[index])]

    def __setitem__(self, index, result):
        value, logits = result
        self.data[index, 0] = value
        self.data[index, 1:1 + len(logits)] = logits

    def encode(self):
        # Same <fi + n*f> response as slim, compacted in one indexed copy.
        width = int(self.lengths.max(initial=0)) + 2
        packed = np.empty((len(self), width), dtype="<f4")
        packed[:, 0] = self.data[:, 0]
        packed[:, 1].view("<i4")[:] = self.lengths
        packed[:, 2:] = self.data[:, 1:width - 1]
        valid = _RESPONSE_COLUMNS[:width] < self.lengths[:, None] + 2
        return b"".join((struct.pack("<Bi", 0, len(self)), packed[valid]))


class _PinnedTile:
    """One exclusive input/output pair, including for repeated replays of the same graph."""

    def __init__(self, cfg, shape, staging=None):
        self.shape = shape
        count, cards, tokens, actions = shape[:4]
        schema = []
        for key, (dtype, tail) in state_fields(cfg, False).items():
            width = actions if key.startswith("act_") else tokens if key.startswith("tok_") else cards
            dtype = torch.int64 if dtype == np.int32 else torch.float32
            schema.append((key, dtype, (count, width, *tail)))
        schema.extend((
            ("dense", torch.float32, (count, cfg.dense_dim)),
            ("tok_mask", torch.bool, (count, tokens)),
            ("act_mask", torch.bool, (count, actions)),
        ))
        if len(shape) == 5:
            history = shape[4]
            for key, (dtype, tail) in EVENT_FIELDS.items():
                dtype = torch.int64 if dtype == np.int32 else torch.float32
                schema.append((key, dtype, (count, history, *tail)))
            schema.append(("ev_lengths", torch.int64, (count,)))
        layout = []
        end = 0
        for key, dtype, dims in schema:
            offset = (end + 7) & ~7
            end = offset + int(np.prod(dims)) * dtype.itemsize
            layout.append((key, dtype, dims, offset, end))
        self.host = (torch.empty(end, dtype=torch.uint8, pin_memory=True) if staging is None
                     else staging.reserve(end))
        self.host_bytes = self.host.numpy()
        self.layout = layout
        self.views = {
            key: self.host[start:end].view(dtype).view(dims).numpy()
            for key, dtype, dims, start, end in layout
        }
        if staging is None:
            self.host_output = torch.empty((count, 1 + actions), dtype=torch.float32, pin_memory=True)
        else:
            output = staging.reserve(count * (1 + actions) * 4)
            self.host_output = output.view(torch.float32).view(count, 1 + actions)
        self.output_view = self.host_output.numpy()
        self.fields = [(key, view) for key, view in self.views.items()
                       if key not in ("dense", "tok_mask", "act_mask", "ev_lengths")
                       and key not in EVENT_FIELDS and view.shape[1]]
        self.event_fields = [(key, self.views[key]) for key in EVENT_FIELDS if key in self.views]
        self.event_lengths = self.views.get("ev_lengths")
        self.max_events = cfg.max_events
        self.actions = actions
        self.native_pack = (cfg, shape) if cfg.history_mode == "none" and len(shape) == 4 else None

    def pack_columns(self, columns, indices=None):
        for key, target in self.views.items():
            if not target.size:
                continue
            source = columns[key]
            if target.dtype == np.bool_:
                # Keep the wire bytes intact until the listener checks masks.
                target = target.view(np.uint8)
            if indices is None:
                n, width = source.shape[:2]
                target[:n, :width] = source
            else:
                n, width = len(indices), min(source.shape[1], target.shape[1])
                if key == "tok_attrs":
                    # Limit the temporary gathered by advanced indexing to
                    # 64 rows. A whole wide frame can be over 11 MiB.
                    for i in range(0, n, 64):
                        chunk = indices[i:i + 64]
                        target[i:i + len(chunk), :width] = source[chunk, :width]
                else:
                    target[:n, :width] = source[indices, :width]
            target[n:] = 0
            target[:n, width:] = 0

    def pack(self, rows):
        if hasattr(rows, "columns"):
            self.pack_columns(rows.columns)
            return
        if self.native_pack is not None:
            cfg, shape = self.native_pack
            if try_pack(rows, cfg, shape, self.host_bytes, self.views) is True:
                return
        self.host_bytes.fill(0)
        dense = self.views["dense"]
        tok_mask = self.views["tok_mask"]
        act_mask = self.views["act_mask"]
        for i, row in enumerate(rows):
            dense[i] = row["dense"]
            tok_mask[i, :len(row["tok_ids"])] = True
            if self.actions:
                act_mask[i, :len(row.get("act_info", ()))] = True
            for key, view in self.fields:
                values = row.get(key)
                if values is not None and len(values):
                    view[i, :len(values)] = values
            if self.event_lengths is not None:
                length = min(len(row["ev_meta"]), self.max_events)
                # Right padding stays invisible to causal attention. The model
                # masks cross-attention and selects the last event by this length.
                self.event_lengths[i] = length
                if length:
                    for key, view in self.event_fields:
                        view[i, :length] = row[key][-length:]

    def results(self, rows, policy):
        data = self.output_view[:len(rows)]
        if not policy:
            return data[:, 0].copy()
        if hasattr(rows, "columns"):
            return TensorPolicy(data.copy(), rows.lengths[:, 3].copy())
        results = []
        for row, out in zip(rows, data):
            widths = getattr(row, "widths", None)
            count = widths[3] if widths is not None else len(row["act_info"])
            results.append((out[0], out[1:1 + count].copy()))
        return results


def stage_coarse_batch(tiles, cfg, rows, policy, coalesce, *, padded_coarse=False):
    """Pack an exclusive set of tiles while the preceding wave runs on the GPU."""
    tiles.jobs = None
    partitions = list(_partitions(rows, policy, None, coalesce=coalesce, padded_coarse=padded_coarse))
    if len({shape for shape, _ in partitions}) < len(partitions):
        # Repeated shapes need separate in-flight buffers on the replay stream.
        tiles.clear()
        return
    tiles.lease(cfg, (shape for shape, _ in partitions if shape is not None))
    jobs = []
    for shape, indices in partitions:
        if shape is None:
            continue
        tile = tiles[shape]
        if hasattr(rows, "columns") and len(indices) != len(rows):
            selected = np.asarray(indices, dtype=np.intp)
            if try_gather(rows.columns, shape, tile.host_bytes, tile.views, indices) is not True:
                tile.pack_columns(rows.columns, selected)
            # The same pinned views can service tie checks until the lease
            # ends. The original compact rows remain available for retries.
            columns = {key: tile.views[key][:len(indices)] for key in rows.columns}
            batch = type(rows)(columns, rows.lengths[selected], rows.dense_meta[selected])
        else:
            batch = _select(rows, indices)
            tile.pack(batch)
        jobs.append((shape, batch, indices))
    if hasattr(rows, "columns") and len(jobs) == len(partitions):
        # Avoid gathering every column a second time on the inference thread.
        tiles.jobs = jobs


class _Graph(_PinnedTile):
    def __init__(self, cfg, shape, device, *, fp32=False, dtype=torch.bfloat16):
        # The first part also owns the graph. Each part has independent
        # addresses for its H2D and D2H copies.
        shapes = shape.shapes if isinstance(shape, _Parent) else (shape,)
        super().__init__(cfg, shapes[0])
        self.fp32 = fp32
        self.dtype = dtype
        self.device = torch.empty_like(self.host, device=device)
        self.batch = {
            key: self.device[start:end].view(dtype).view(dims)
            for key, dtype, dims, start, end in self.layout
        }
        self.output = torch.empty_like(self.host_output, device=device)
        self.children = tuple(_Graph(cfg, s, device, fp32=fp32, dtype=dtype) for s in shapes[1:])
        self.cuda_bytes = self.device.nbytes + self.output.nbytes + sum(p.cuda_bytes for p in self.children)
        self.extra_tiles = []
        self.in_flight = 0

    def next_tile(self, cfg):
        if not self.in_flight:
            return self
        if self.in_flight > len(self.extra_tiles):
            tile = _PinnedTile(cfg, self.shape)
            # The server caps a call at 1024 rows. Do not retain more tiles for
            # oversized callers of the standalone API.
            if self.in_flight * self.shape[0] < _PADDED_BATCHES[-1]:
                self.extra_tiles.append(tile)
            return tile
        return self.extra_tiles[self.in_flight - 1]

    def capture(self, model, stream, pool):
        def forward():
            with torch.autocast("cuda", dtype=self.dtype, enabled=not self.fp32, cache_enabled=False):
                for part in (self, *self.children):
                    output = model(part.batch, return_aux=False, return_rep=False)
                    torch.cat((output["value_logit"][:, None], output["policy_logits"]), dim=1, out=part.output)
                    if self.dtype == torch.float16:
                        # Masked actions carry -inf. Signal failures through the
                        # existing readback without an extra synchronization.
                        invalid = ~torch.isfinite(part.output)
                        invalid[:, 1:] &= part.batch["act_mask"]
                        part.output[:, 0].masked_fill_(invalid.any(1), torch.nan)

        # Prime on the replay stream. Device-side zeroing keeps the host tile
        # available for the real request without a warmup H2D lifetime fence.
        for part in (self, *self.children):
            part.device.zero_()
        forward()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=pool, capture_error_mode="thread_local")
        try:
            forward()
        finally:
            graph.capture_end()
        self.graph = graph

    def replay(self, tiles):
        parts = (self, *self.children)
        for part, tile in zip(parts, tiles):
            part.device.copy_(tile.host, non_blocking=True)
        self.graph.replay()
        for part, tile in zip(parts, tiles):
            tile.host_output.copy_(part.output, non_blocking=True)


class _Replay:
    def __init__(self, stream, graph, tiles):
        self.stream = stream
        self.graph = graph
        self.tiles = tiles
        graph.in_flight += 1


class _ModelCache:
    def __init__(self, *, stable=False, fp32=False, dtype=torch.bfloat16):
        self.stable = stable
        self.fp32 = fp32
        self.dtype = dtype
        self.graphs = {}
        self.failed = set()
        self.disabled = False
        self.graph_bytes = 0
        self.large_batch = False
        self.next_pressure_check = 0
        self.stream = None
        self.pool = None
        self.serving = None
        self.serving_ready = False

    def _budget(self):
        if not self.fp32:
            return _LARGE_GRAPH_BYTES if self.large_batch else _MAX_GRAPH_BYTES
        return _MAX_TIE_GRAPH_BYTES - sum(c.graph_bytes for c in _TIE_CACHE.values() if c is not self)

    def _under_pressure(self, device, headroom=0):
        self.next_pressure_check = perf_counter() + _PRESSURE_CHECK_SECONDS
        free, total = torch.cuda.mem_get_info(device)
        reserved = torch.cuda.memory_reserved(device)
        return (free < max(1024 * _MIB, total // 8) + headroom
                or reserved + headroom > min(_MAX_PROCESS_RESERVED, total // 4))

    def _measure_bytes(self, device, extra=None):
        segments = torch.cuda.memory_snapshot()
        if segments and "segment_pool_id" not in segments[0]:
            # Older allocators only report process-wide reserved memory.
            return torch.cuda.memory_reserved(device)
        pool_bytes = sum(segment["total_size"] for segment in segments
                         if segment["device"] == device.index and segment["segment_pool_id"] == self.pool)
        serving_bytes = _serving_bytes(self.serving) if self.serving is not None else 0
        return (pool_bytes + serving_bytes + sum(graph.cuda_bytes for graph in self.graphs.values())
                + (0 if extra is None else extra.cuda_bytes))

    def _disable(self, device, stats):
        # The allocator retains shared segments until the last graph is released.
        # Release the whole pool once under pressure and never recapture it.
        if self.stream is not None:
            self.stream.synchronize()
            stats["recovery_syncs"] += 1
        stats["cache_evictions"] += len(self.graphs)
        self.graphs.clear()
        self.serving = None
        self.pool = None
        self.graph_bytes = 0
        self.disabled = True
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    def predict(self, model, cfg, shape, rows, policy, device, stats, *, staged=None):
        if not isinstance(shape, _Parent) and shape[0] > _BATCH_BUCKETS[-1]:
            self.large_batch = True
        if self.disabled:
            stats["fallback_graph_budget"] += 1
            return NotImplemented
        if shape in self.failed:
            stats["fallback_cached_failure"] += 1
            return NotImplemented
        # Near the cap, reuse the least padded compatible graph. Stable sampling
        # and full history must keep their deterministic shapes.
        if (not self.stable and len(shape) == 4 and shape not in self.graphs
                and len(self.graphs) * 4 >= _MAX_GRAPHS * 3):
            compatible = (s for s in self.graphs if len(s) == 4 and bool(s[3]) == policy and s[1] >= shape[1]
                          and s[0] >= shape[0] and s[2] >= shape[2] and s[3] >= shape[3])
            shape = min(compatible, key=lambda s: s[0] * (s[2] + s[3]), default=shape)
            # The staging slot for a wider shape belongs to another partition.
            staged = None
        graph = self.graphs.get(shape)
        missing = graph is None
        if perf_counter() >= self.next_pressure_check and self._under_pressure(device):
            del graph
            self._disable(device, stats)
            stats["fallback_graph_budget"] += 1
            return NotImplemented
        if missing:
            if isinstance(shape, _Parent) and sum(isinstance(s, _Parent) for s in self.graphs) >= _MAX_PARENT_GRAPHS:
                stats["parent_budget_misses"] += 1
                return NotImplemented
            headroom = _CAPTURE_HEADROOM
            if self.fp32 and not self.serving_ready:
                count, width = model.card_delta.weight.shape
                headroom += count * (9 * width + cfg.d_model) * 4
            if (len(self.graphs) >= _MAX_GRAPHS or self._under_pressure(device, headroom)
                    or (self.fp32 and self.graph_bytes + headroom > self._budget())):
                stats["fallback_graph_budget"] += 1
                return NotImplemented

        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
            self.pool = torch.cuda.graph_pool_handle()
        try:
            with torch.cuda.device(device), torch.cuda.stream(self.stream):
                if missing:
                    graph = _Graph(cfg, shape, device, fp32=self.fp32, dtype=self.dtype)
                    stats["capture_attempts"] += 1
                    started = perf_counter()
                    try:
                        if not self.serving_ready:
                            self.serving, _ = _serving_model(model, device, fp32=self.fp32, dtype=self.dtype)
                            self.serving_ready = True
                        graph.capture(self.serving if self.serving is not None else model, self.stream, self.pool)
                    finally:
                        stats["capture_ms"] += (perf_counter() - started) * 1000
                    stats["captures"] += 1
                    self.graph_bytes = self._measure_bytes(device, graph)
                    if not self.fp32:
                        stats["peak_cache_bytes"] = max(stats["peak_cache_bytes"], self.graph_bytes)
                    if self.graph_bytes <= self._budget() and not self._under_pressure(device):
                        self.graphs[shape] = graph
                if shape in self.graphs:
                    batches = rows if isinstance(shape, _Parent) else (rows,)
                    tiles = []
                    for part, batch in zip((graph, *graph.children), batches):
                        tile = staged.get(part.shape) if staged is not None else None
                        if tile is None or part.shape != tile.shape:
                            tile = part.next_tile(cfg)
                            tile.pack(batch)
                        else:
                            stats["staged_rows"] += len(batch)
                        tiles.append(tile)
                        stats["graph_bucket_rows"] += part.shape[0]
                    if not missing:
                        stats["cache_hits"] += 1
                    started = perf_counter()
                    try:
                        graph.replay(tiles)
                        stats["graph_replays"] += 1
                    except BaseException:
                        # A failed launch can still have a pending H2D read.
                        self.stream.synchronize()
                        stats["recovery_syncs"] += 1
                        raise
                    finally:
                        stats["replay_ms"] += (perf_counter() - started) * 1000
        except RuntimeError as error:
            # A device assert or a lost CUDA context cannot safely fall back.
            message = str(error).lower()
            if any(word in message for word in ("device-side assert", "illegal memory access", "launch failure")):
                raise
            oom = isinstance(error, torch.OutOfMemoryError) or "out of memory" in message
            if not oom and not any(word in message for word in ("capture", "cuda graph", "not supported")):
                raise
        else:
            if shape in self.graphs:
                return _Replay(self.stream, graph, tiles)
            del graph
            self._disable(device, stats)
            stats["fallback_graph_budget"] += 1
            return NotImplemented

        self.stream.synchronize()
        stats["recovery_syncs"] += 1
        del graph
        stats["fallback_cuda_error"] += 1
        self.failed.add(shape)
        self.graph_bytes = self._measure_bytes(device)
        if (oom or shape in self.graphs or self.graph_bytes > self._budget()
                or self._under_pressure(device)):
            self._disable(device, stats)
        return NotImplemented


def _graph_device(model, vocab_size, cfg, opcode, rows, device, bf16):
    device = torch.device(device)
    if (device.type != "cuda" or not bf16 or opcode not in (1, 2, 3) or not rows
            or cfg.history_mode not in ("none", "full") or cfg.arch_version != 3
            or (cfg.history_mode == "full" and not 0 < cfg.max_events <= _HISTORY_BUCKETS[-1])
            or type(model) is not AutoStoneNet or model.training or cfg != model.config):
        return None
    device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
    if (model.card_delta.weight.device != device or model.card_delta.weight.dtype != torch.float32
            or model.card_delta.num_embeddings != vocab_size + 1
            or torch.cuda.get_device_capability(device)[0] < 8
            or torch.cuda.get_allocator_backend() != "native"):
        return None
    if opcode == 2 and not hasattr(rows, "columns") and any(len(row.get("act_info", ())) for row in rows):
        return None
    return device


def _run_graph(model, cfg, shape, rows, policy, device, stats, *, stable=False, fp32=False, staged=None,
               dtype=torch.bfloat16):
    caches = _TIE_CACHE if fp32 else _STABLE_CACHE if stable else _FP16_CACHE if dtype == torch.float16 else _CACHE
    cache = caches.get(model)
    if cache is None:
        cache = caches[model] = _ModelCache(stable=stable, fp32=fp32, dtype=dtype)
    try:
        return cache.predict(model, cfg, shape, rows, policy, device, stats, staged=staged)
    finally:
        if fp32:
            total = sum(c.graph_bytes for c in caches.values())
            stats["peak_tie_cache_bytes"] = max(stats["peak_tie_cache_bytes"], total)
        else:
            stats["peak_cache_bytes"] = max(stats["peak_cache_bytes"], cache.graph_bytes)


def _run_wave(model, cfg, jobs, policy, device, stats, *, coarse_buckets=False, **options):
    """Keep the shared graph pool and all pinned tiles leased through readback."""
    pending = []
    outputs = [None] * len(jobs)
    stream = None
    with _CUDA_LOCK:
        try:
            if (coarse_buckets and len(jobs) > 1
                    and sum(len(job[1]) for job in jobs) <= _BATCH_BUCKETS[-1]):
                for parent, indices in _parent_groups(jobs):
                    if len(indices) == 1:
                        continue
                    batches = [jobs[i][1] for i in indices]
                    result = _run_graph(model, cfg, parent, batches, policy, device, stats, **options)
                    if result is NotImplemented:
                        continue  # Try the original graphs independently.
                    stream = result.stream
                    pending.append(result)
                    for i, tile in zip(indices, result.tiles):
                        outputs[i] = tile
            for i, (shape, batch, _) in enumerate(jobs):
                if outputs[i] is not None:
                    continue
                result = _run_graph(model, cfg, shape, batch, policy, device, stats, **options)
                if isinstance(result, _Replay):
                    # A wave always uses one model and one precision cache.
                    stream = result.stream
                    pending.append(result)
                    outputs[i], = result.tiles
                else:
                    outputs[i] = result
        finally:
            if stream is not None:
                started = perf_counter()
                try:
                    stream.synchronize()
                finally:
                    elapsed = (perf_counter() - started) * 1000
                    stats["replay_ms"] += elapsed
                    stats["graph_sync_ms"] += elapsed
                    stats["graph_syncs"] += 1
                    if options.get("fp32"):
                        stats["tie_graph_syncs"] += 1
                    for result in pending:
                        result.graph.in_flight -= 1
        return [output.results(batch, policy) if isinstance(output, _PinnedTile) else output
                for (_, batch, _), output in zip(jobs, outputs)]


def _predict_graph(model, cfg, rows, policy, device, stats):
    shape = _shape(rows, policy, cfg.max_events if cfg.history_mode == "full" else None)
    if shape is None:
        stats["fallback_shape"] += 1
        return NotImplemented

    results, = _run_wave(model, cfg, [(shape, rows, None)], policy, device, stats)
    if results is not NotImplemented:
        validate_results(results, policy)
    return results


def _stable_shape(row, policy, cfg):
    # Use one state-width bucket per row to bound the number of graphs.
    # Cards have a separate fixed width, including both deck and played.
    width = _bucket(max(len(row["tok_ids"]), len(row["act_info"]) if policy else 0), _WIDTH_BUCKETS)
    if width is None or max(len(row["deck"]), len(row["played"])) > 64:
        return None
    state_shape = (64, width, width if policy else 0)
    if cfg.history_mode == "none":
        return (16, *state_shape)
    events = min(len(row["ev_meta"]), cfg.max_events)
    history = min(cfg.max_events, _bucket(events, _HISTORY_BUCKETS))
    return (8 if history <= 32 else 4, *state_shape, history)


def predict_stable_batch(model, vocab_size, cfg, opcode, rows, *, device, bf16, stats, eager_row,
                         coarse_buckets=False):
    """Predict preprocessed rows with a backend and shape determined per row."""
    if not rows:
        return []
    device = _graph_device(model, vocab_size, cfg, opcode, rows, device, bf16)
    if device is None:
        raise ValueError("Stable sampling requires an eval-mode v3 none/full model on supported CUDA BF16")
    policy = opcode in (1, 3)
    full_history = cfg.history_mode == "full"
    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[_stable_shape(row, policy, cfg)].append(index)

    results = [None] * len(rows)
    jobs = []
    for shape, indices in buckets.items():
        if shape is None:
            stats["fallback_shape"] += len(indices)
            stats["fallback_batches"] += len(indices)
            stats["fallback_rows"] += len(indices)
            for index in indices:
                results[index] = eager_row(rows[index])
            continue
        capacity = shape[0]
        for start in range(0, len(indices), capacity):
            chunk = indices[start:start + capacity]
            batch = [rows[index] for index in chunk]
            jobs.append((shape, batch, chunk))
    started = perf_counter()
    try:
        outputs = _run_wave(model, cfg, jobs, policy, device, stats, stable=True,
                            coarse_buckets=coarse_buckets and not full_history)
    finally:
        stats["graph_ms"] += (perf_counter() - started) * 1000
    for (shape, _, chunk), predicted in zip(jobs, outputs):
        if predicted is NotImplemented:
            # Memory pressure or capture failure must not change this
            # bucket's arithmetic after a client has cached its results.
            raise RuntimeError(f"Stable sampling CUDA graph unavailable for shape {shape}")
        validate_results(predicted, policy)
        stats["graph_batches"] += 1
        for index, result in zip(chunk, predicted):
            if policy and _needs_eager_policy(rows[index], result[1], full_history):
                stats["tie_rows"] += 1
                stats["fallback_batches"] += 1
                stats["fallback_rows"] += 1
                result = eager_row(rows[index])
            else:
                stats["graph_rows"] += 1
            results[index] = result
    return results


def _retry_fp32(model, cfg, rows, results, ties, device, stats):
    """Replace only near ties from history-free graphs. Return eager misses."""
    retry = []
    jobs = []
    limit = _TIE_BUCKETS[-1]
    for start in range(0, len(ties), limit):
        indices = ties[start:start + limit]
        batch = _select(rows, indices)
        shape = _retry_shape(_lengths(batch, True))
        jobs.append((shape, batch, indices))
    started = perf_counter()
    try:
        outputs = _run_wave(model, cfg, jobs, True, device, stats, fp32=True)
    finally:
        stats["tie_graph_ms"] += (perf_counter() - started) * 1000
    for (_, batch, indices), predicted in zip(jobs, outputs):
        if predicted is NotImplemented:
            retry.extend(indices)
            continue
        validate_results(predicted, True)
        stats["graph_batches"] += 1
        stats["tie_graph_batches"] += 1
        stats["tie_graph_rows"] += len(batch)
        stats["tie_rows"] += len(batch)  # The worker counts the remaining eager ties.
        if isinstance(results, TensorPolicy):
            width = min(results.data.shape[1], predicted.data.shape[1])
            results.data[indices, :width] = predicted.data[:, :width]
        else:
            for i, result in zip(indices, predicted):
                results[i] = result
    return retry


def predict_fast_batch(model, vocab_size, cfg, opcode, rows, *, device, bf16, stats, async_batch=False,
                       coarse_buckets=False, staged=None, padded_coarse=False, fast_dtype="bf16"):
    """Retry missing predictions and near ties in original input order."""
    if fast_dtype not in ("bf16", "fp16"):
        raise ValueError("Expected fast_dtype bf16 or fp16")
    fp16 = fast_dtype == "fp16"
    device = _graph_device(model, vocab_size, cfg, opcode, rows, device, bf16 or fp16)
    if device is None:
        stats["fallback_unsupported"] += 1
        return NotImplemented
    policy = opcode in (1, 3)
    full_history = cfg.history_mode == "full"
    results = None
    retry = []
    ties = []
    jobs = getattr(staged, "jobs", None)
    if jobs is None:
        jobs = []
        for shape, indices in _partitions(rows, policy, cfg.max_events if full_history else None,
                                          coalesce=async_batch, padded_coarse=padded_coarse):
            if shape is None:
                stats["fallback_shape"] += len(indices)
                retry.extend(indices)
                continue
            jobs.append((shape, _select(rows, indices), indices))
    options = {"staged": staged} if staged is not None else {}
    if fp16:
        options["dtype"] = torch.float16
    outputs = _run_wave(model, cfg, jobs, policy, device, stats,
                        coarse_buckets=coarse_buckets and not padded_coarse, **options)
    for (_, batch, indices), predicted in zip(jobs, outputs):
        if predicted is NotImplemented:
            retry.extend(indices)
            continue
        stats["graph_batches"] += 1
        if not fp16:
            validate_results(predicted, policy)
        elif not policy or isinstance(predicted, TensorPolicy):
            values = predicted.data[:, 0] if policy else predicted
            failed = np.flatnonzero(~np.isfinite(values))
            stats["nonfinite_rows"] += len(failed)
            retry.extend(indices[i] for i in failed)
        if isinstance(predicted, TensorPolicy):
            ties.extend(indices[i] for i in _tensor_ties(batch, predicted, fp16))
        elif policy and fp16:
            for j, (value, logits) in enumerate(predicted):
                if not np.isfinite(value) or not np.isfinite(logits).all():
                    stats["nonfinite_rows"] += 1
                    predicted[j] = None
                    retry.append(indices[j])
                elif _fp16_tie(batch[j], logits):
                    ties.append(indices[j])
        elif policy:
            ties.extend(i for i, (_, logits) in zip(indices, predicted)
                        if _needs_eager_policy(rows[i], logits, full_history))
        if batch is rows:
            results = predicted
            break
        if results is None:
            # A missing policy result always requires eager, even in tie benchmarks.
            if isinstance(predicted, TensorPolicy):
                data = np.full((len(rows), rows.columns["act_info"].shape[1] + 1), -np.inf, np.float32)
                data[:, 0] = np.nan
                results = TensorPolicy(data, rows.lengths[:, 3].copy())
            else:
                results = [None] * len(rows) if policy else np.empty(len(rows), dtype=np.float32)
        if isinstance(predicted, TensorPolicy):
            width = min(results.data.shape[1], predicted.data.shape[1])
            results.data[indices, :width] = predicted.data[:, :width]
        elif policy:
            for i, result in zip(indices, predicted):
                results[i] = result
        else:
            results[indices] = predicted
    if results is None:
        return NotImplemented
    if ties and async_batch and not full_history:
        ties = _retry_fp32(model, cfg, rows, results, sorted(ties), device, stats)
    return results, sorted(retry + ties)


@torch.inference_mode()
def predict_fast(model, vocab_size, cfg, opcode, rows, tag406_id=0, *, device, bf16,
                 global_strip_ids=frozenset(), eot_strip_ids=None):
    """Standalone graph API. A policy tie signals that the caller must use eager."""
    device = _graph_device(model, vocab_size, cfg, opcode, rows, device, bf16)
    if device is None:
        return NotImplemented
    policy = opcode in (1, 3)
    rows = normalize_comp_roles_rows(rows, cfg)
    _validate(rows, cfg, vocab_size, policy, model.slot_emb.num_embeddings)
    if policy:
        rows = prepare_policy_rows(rows, cfg, global_strip_ids)
    else:
        rows = prepare_value_rows(rows, cfg, tag406_id, global_strip_ids=global_strip_ids, eot_strip_ids=eot_strip_ids)
    results = _predict_graph(model, cfg, rows, policy, device, Counter())
    if (results is not NotImplemented and policy
            and any(_near_policy_tie(logits, cfg.history_mode == "full") for _, logits in results)):
        return NotImplemented
    return results
