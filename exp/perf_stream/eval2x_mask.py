"""Vectorized v3 wire masks. The existing functions remain the reference."""
from functools import lru_cache

import numpy as np

from autostone_gpu_server import prev_turns_prefix_length
from train_autostone import strip_global_dead_tags_row, mask_eot_dead_features_row


@lru_cache(maxsize=32)
def _lookup(ids):
    table = np.zeros(max(ids, default=0) + 1, dtype=np.bool_)
    if ids:
        table[list(ids)] = True
    return table


def strip(row, ids):
    zones = row["tok_zone"]
    cards = row["tok_ids"]
    slots = row["tok_slot"]
    attrs = row["tok_attrs"]
    if (not all(isinstance(x, np.ndarray) for x in (zones, cards, slots, attrs)) or
            any(k in row and not isinstance(row[k], np.ndarray)
                for k in ("tok_comp_ids", "tok_comp_roles", "act_info"))):
        return strip_global_dead_tags_row(row, ids, version=3)
    if ids:
        table = _lookup(frozenset(ids))
        remove = ((zones == 6) | (zones == 7)) & (cards >= 0) & (cards < len(table))
        remove[remove] = table[cards[remove]]
        if remove.any():
            keep = ~remove
            out = row.copy()
            for key in ("tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles"):
                if key in row:
                    out[key] = row[key][keep]
            if "act_info" in row:
                remap = np.concatenate((np.zeros(1, dtype=np.int32), np.where(keep, keep.cumsum(), -1)))
                actions = row["act_info"].copy()
                ptr = actions[:, 1:3]
                valid = (ptr > 0) & (ptr < len(remap))
                ptr[valid] = remap[ptr[valid]]
                out["act_info"] = actions
            row = out
            zones, slots, attrs = (row[k] for k in ("tok_zone", "tok_slot", "tok_attrs"))
    hand = zones == 3
    slot_mask = (hand | (zones == 6) | (zones == 7)) & (slots != 0)
    hand_mask = hand & ((attrs[:, 9] != 0) | np.signbit(attrs[:, 9]))
    if slot_mask.any() or hand_mask.any():
        row = row.copy()
        if slot_mask.any():
            row["tok_slot"] = slots.copy()
            row["tok_slot"][slot_mask] = 0
        if hand_mask.any():
            row["tok_attrs"] = attrs.copy()
            row["tok_attrs"][hand_mask, 9] = 0
    return row


def eot(row, strip_ids, global_ids):
    if not isinstance(row["tok_attrs"], np.ndarray):
        return mask_eot_dead_features_row(row, version=3, strip_ids=strip_ids, global_strip_ids=global_ids)
    row = strip(row, frozenset(strip_ids).union(global_ids)).copy()
    dense = row["dense"].copy()
    dense[76] = dense[107] = 0
    zones = row["tok_zone"]
    attrs = row["tok_attrs"].copy()
    attrs[zones == 1, 11] = 0
    attrs[zones == 3, 2] = 0
    attrs[(zones == 6) & (attrs[:, 0] > .5) & (attrs[:, 3] != 1), 9] = 0
    row.update(dense=dense, tok_attrs=attrs)
    return row


def v62_legacy(row, global_ids, strip_ids):
    meta = row["ev_meta"]
    if not (len(meta) and meta[-1][0] == 6 and meta[-1][1] == 1):
        return row
    keep = prev_turns_prefix_length(meta)
    row = eot(row, strip_ids, global_ids)
    row["dense"][89:93] = 0
    own_board = row["tok_zone"] == 4
    row["tok_attrs"][own_board, 16] = 0
    row["tok_attrs"][own_board, 24] = 0
    for name in ("ev_src", "ev_tgt", "ev_meta", "ev_delta"):
        row[name] = row[name][:keep]
    return row


def assert_equal(rows, refs):
    for row, ref in zip(rows, refs, strict=True):
        assert row.keys() == ref.keys()
        for key in row:
            a, b = np.asarray(row[key]), np.asarray(ref[key])
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError(f"Fast v3 mask differs in {key}")
