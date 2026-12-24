"""Batch-vectorized CPU encoder for MixedWorker's single-card-token wire rows."""

import numpy as np
import torch

from .encoder import ACTIONS, POINTERS
from .encoder_v2 import (_EYE4, _EYE7, _EYE9, _EYE12, _EYE16, component_role_features,
                         numeric_dims, _attach_cards, encode_wire_batch_v2 as _reference)


MIN_FAST_BATCH = 16
_I32, _I16, _U8, _F32 = map(np.dtype, (np.int32, np.int16, np.uint8, np.float32))


class _UnsupportedWire(Exception):
    pass


def _ragged(counts):
    """Row index, within-row index, and exclusive row starts in packed order."""
    starts = np.cumsum(counts, dtype=np.int32) - counts
    row = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    local = np.arange(len(row), dtype=np.int32) - starts[row]
    return row, local, starts


def _pack(rows, counts, fields, *, tail=False):
    # Skip empty rows: the wire server also uses [] for value-only actions.
    active = [(rows[i], int(counts[i])) for i in np.flatnonzero(counts)]
    for key, dtype, shape in fields:
        arrays = []
        for row, n in active:
            a = np.asarray(row[key][-n:] if tail else row[key])
            if a.dtype != dtype or a.shape != (n, *shape):
                raise _UnsupportedWire
            arrays.append(a)
        yield np.concatenate(arrays) if arrays else np.empty((0, *shape), dtype)


def _components(rows, entities, entity_rows):
    """Pack nonzero components, retaining row-major entity/column order."""
    arrays, role_arrays, present = [], [], []
    width = None
    for row, n in zip(rows, entities):
        a = np.asarray(row.get("tok_comp_ids", ()))
        present.append(bool(a.size))
        if not a.size:
            continue
        if a.dtype != _I32 or a.ndim != 2 or a.shape[0] != n:
            raise _UnsupportedWire
        if width is None:
            width = a.shape[1]
        if a.shape[1] != width:
            raise _UnsupportedWire
        arrays.append(a)
        roles = np.asarray(row.get("tok_comp_roles", ()))
        if roles.dtype != _U8 or roles.shape != a.shape:
            if a.any():
                raise _UnsupportedWire
            roles = np.zeros(a.shape, _U8)
        role_arrays.append(roles)
    if not arrays:
        empty = np.empty(0, _I32)
        return empty, empty, np.empty(0, _U8)
    ids = np.concatenate(arrays)
    owner, col = ids.nonzero()
    cards = ids[owner, col]
    roles = np.concatenate(role_arrays)[owner, col]
    if not all(present):
        owner = np.flatnonzero(np.asarray(present)[entity_rows])[owner]
    return owner, cards, roles


def _encode(rows, encoder, wire_to_gid, wire_is_unk, use_cache):
    b = len(rows)
    entities = np.array([len(r["tok_ids"]) for r in rows], _I32)
    decks = np.array([len(r["deck"]) for r in rows], _I32)
    played = np.array([len(r["played"]) for r in rows], _I32)
    actions = np.array([len(r["act_ids"]) for r in rows], _I32)
    events = np.array([min(len(r["ev_src"]), encoder.max_events) for r in rows], _I32)
    er, ei, estart = _ragged(entities)
    owner, comp_card, role = _components(rows, entities, er)
    comp_counts = np.bincount(owner, minlength=len(er)).astype(_I32)
    comp_per_row = np.bincount(er[owner], minlength=b).astype(_I32)
    bases = 4 + entities + comp_per_row + decks + played + actions
    if bases.max() > encoder.max_seq_len:
        raise ValueError("State and glossary exceed sequence capacity")
    assert entities.max() < encoder.max_entities
    events = np.minimum(events, encoder.max_seq_len - bases)
    lengths = (bases + events).astype(np.int64)
    width = int(lengths.max())
    shape = (b, width)
    ids = np.zeros(shape, _I32)
    data = {k: np.zeros(shape, _I16) for k in POINTERS}
    for k in ACTIONS:
        data[k] = np.full((b, int(actions.max())), -1, _I32)
    tables = np.zeros((3, *shape), _I32)
    categorical = encoder.categorical
    batch_rows = np.arange(b, dtype=_I32)
    ids[:, 0] = 14
    ids[batch_rows, events + 1] = 15
    ids[batch_rows, lengths - 1] = 11
    positions, features = {}, {}

    def emit(name, tag, row, pos, *cols):
        ids[row, pos] = tag
        positions[name] = (row * width + pos).astype(_I32, copy=False)
        features[name] = np.column_stack(cols).astype(_F32, copy=False)

    # The retained history is the tail after both max_events and sequence truncation.
    r, local, _ = _ragged(events)
    pos = local + 1
    s, t, meta, delta = _pack(rows, events, (
        ("ev_src", _I32, ()), ("ev_tgt", _I32, ()),
        ("ev_meta", _U8, (5,)), ("ev_delta", _F32, (6,))), tail=True)
    kind, own, side, ts, turn = meta.T
    prefix = ((_EYE16[kind.clip(0, 15)], own, _EYE7[side.clip(0, 6)])
              if categorical else (kind / 15, own, side / 2))
    tables[1, r, pos], tables[2, r, pos] = wire_to_gid[s], wire_to_gid[t]
    emit("event", 4, r, pos, *prefix, ts.clip(0, 15) / 15, turn.clip(0, 63) / 63,
         wire_is_unk[s], wire_is_unk[t], delta)
    features["event"][:, -6:] /= 10

    dense = [np.asarray(row["dense"]) for row in rows]
    if any(a.dtype != _F32 or a.shape != (128,) for a in dense):
        raise _UnsupportedWire
    emit("dense", 5, batch_rows, events + 2, np.stack(dense))

    # Exclusive component prefix gives each entity's interleaved token location.
    comp_prefix = np.empty(len(er) + 1, _I32)
    comp_prefix[0] = 0
    np.cumsum(comp_counts, dtype=_I32, out=comp_prefix[1:])
    entity_pos = events[er] + 3 + ei + comp_prefix[:-1] - comp_prefix[estart[er]]
    c, zone, slot, attrs = _pack(rows, entities, (
        ("tok_ids", _I32, ()), ("tok_zone", _U8, ()), ("tok_slot", _U8, ()),
        ("tok_attrs", _F32, (44,))))
    tables[0, er, entity_pos] = wire_to_gid[c]
    data["ent_id"][er, entity_pos] = ei + 1
    slots = slot / 16
    slots[(zone == 6) | (zone == 7)] = 0
    if encoder.canonical_hand_slot:
        hand = zone == 3
        slots[hand] = 0
        attrs[hand, 9] = 0
    emit("entity", 6, er, entity_pos, _EYE9[zone.clip(0, 8)] if categorical else zone / 8,
         slots, wire_is_unk[c], attrs)
    r = er[owner]
    pos = entity_pos[owner] + 1 + np.arange(len(owner), dtype=_I32) - comp_prefix[owner]
    tables[0, r, pos] = wire_to_gid[comp_card]
    data["ent_id"][r, pos] = ei[owner] + 1
    emit("component", 7, r, pos, component_role_features(role, encoder),
         wire_is_unk[comp_card])

    p = events + 3 + entities + comp_per_row
    for tag, name, counts in ((8, "deck", decks), (9, "played", played)):
        r, local, _ = _ragged(counts)
        pos = p[r] + local
        c, count = _pack(rows, counts, ((name, _I32, ()), (name + "_counts", _F32, ())))
        tables[0, r, pos] = wire_to_gid[c]
        emit(name, tag, r, pos, count / 10, wire_is_unk[c])
        p += counts

    r, local, _ = _ragged(actions)
    pos = p[r] + local
    act_ids, info, flags = _pack(rows, actions, (
        ("act_ids", _I32, (2,)), ("act_info", _I16, (5,)), ("act_flags", _F32, (4,))))
    s, t = act_ids.T
    kind, se, te, place, choice = info.T
    tables[1, r, pos], tables[2, r, pos] = wire_to_gid[s], wire_to_gid[t]
    data["action_pos"][r, local] = pos
    locations = np.full((b, int(entities.max()) + 1), -1, _I32)
    locations[er, ei + 1] = entity_pos
    valid = []
    for prefix, index in (("src", se), ("tgt", te)):
        index = np.where((index > 0) & (index <= entities[r]), index, 0)
        data[prefix + "_ent_id"][r, pos] = index
        data["action_" + prefix + "_pos"][r, local] = locations[r, index]
        valid.append(index > 0)
    cols = ((_EYE12[kind.clip(0, 11)], _EYE4[choice.clip(0, 3)],
             place >= 0, place.clip(0, 7) / 7) if categorical else
            (kind / 12, place / 8, choice / 4))
    emit("action", 10, r, pos, *cols, flags, wire_is_unk[s], wire_is_unk[t], *valid)

    for i in np.flatnonzero(lengths - 4 + events + actions >= encoder.max_refs):
        assert np.count_nonzero(np.unique(tables[:, i])) < encoder.max_refs

    data.update(token_ids=ids, record_type=ids.astype(np.uint8), value_pos=lengths - 1,
                card_slot=np.full(shape, -1, _I32))
    if lengths.min() != width:
        data["mask"] = np.arange(width) < lengths[:, None]
    for name in encoder.dims:
        data[name + "_idx"] = positions[name]
        data[name] = features[name]
    batch = {k: torch.from_numpy(v) for k, v in data.items()}
    _attach_cards(batch, tables, encoder.catalog, use_cache)
    return batch


def encode_wire_batch_v2(rows, encoder, wire_to_gid, wire_is_unk, *, use_cache=True):
    """Drop-in CPU batch encoder; fall back for small or nonstandard wire batches."""
    batch, _ = encode_with_path(rows, encoder, wire_to_gid, wire_is_unk, use_cache=use_cache)
    return batch


def encode_with_path(rows, encoder, wire_to_gid, wire_is_unk, *, use_cache=True):
    """Return the encoded batch and whether the vectorized path was used."""
    if (isinstance(rows, (list, tuple)) and len(rows) >= MIN_FAST_BATCH and encoder.n_card_tokens == 1
            and isinstance(encoder.max_events, (int, np.integer)) and encoder.max_events >= 0
            and isinstance(encoder.max_seq_len, (int, np.integer))
            and encoder.dims == numeric_dims(encoder.categorical, encoder.comp_role_vocab)
            and isinstance(wire_to_gid, np.ndarray) and wire_to_gid.ndim == 1 and wire_to_gid.dtype == _I32
            and isinstance(wire_is_unk, np.ndarray) and wire_is_unk.ndim == 1 and wire_is_unk.dtype == _F32):
        try:
            return _encode(rows, encoder, wire_to_gid, wire_is_unk, use_cache), True
        except _UnsupportedWire:
            pass
    return _reference(rows, encoder, wire_to_gid, wire_is_unk, use_cache=use_cache), False
