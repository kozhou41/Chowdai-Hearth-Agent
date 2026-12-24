from dataclasses import dataclass

import numpy as np
import torch

from .encoder import ACTIONS, DIMS, POINTERS, EncodedStep, V62Encoder, collate_steps


@dataclass
class CompactStep(EncodedStep):
    card_gid: np.ndarray
    src_gid: np.ndarray
    tgt_gid: np.ndarray
    card_slot: np.ndarray


class Catalog:
    def __init__(self, tok):
        self.ids = {c: i for i, c in enumerate(sorted(tok.card_tokens), 1)}
        self.size = len(self.ids)
        self.rows = [()] + [tok.card_tokens[c] for c in self.ids]

    def bpe(self, gids):
        rows = [self.rows[i] for i in gids]
        ids = np.zeros((len(rows), max(map(len, rows), default=0)), np.int32)
        for dst, row in zip(ids, rows):
            dst[:len(row)] = row
        return torch.from_numpy(ids), torch.from_numpy(ids != 0)


def catalog(tok):
    if not hasattr(tok, "_v622"):
        tok._v622 = Catalog(tok)
    return tok._v622


DIMS_V3 = dict(dense=128, entity=55, event=34, component=9, deck=2, played=2, action=26)


def numeric_dims(categorical, comp_role_vocab):
    return {**DIMS_V3, "component": comp_role_vocab + 1} if categorical else DIMS


def component_role_features(roles, encoder):
    vocab = encoder.comp_role_vocab
    if vocab == 8:
        roles = np.where(roles == 8, 2, roles)
    return (_EYE8 if vocab == 8 else _EYE9)[roles.clip(0, vocab - 1)] if encoder.categorical else roles / 16


def _onehot(val, size):
    idx = min(max(int(val), 0), size - 1)
    result = [0.0] * size
    result[idx] = 1.0
    return result


class V622Encoder(V62Encoder):
    def __init__(self, tokenizer, n_card_tokens=1, max_events=64, max_refs=192,
                 max_entities=128, max_seq_len=1024, categorical: bool = False,
                 canonical_hand_slot: bool = False, comp_role_vocab: int = 8):
        super().__init__(tokenizer, max_events, max_refs, max_entities, max_seq_len)
        if n_card_tokens < 1:
            raise ValueError("n_card_tokens must be positive")
        self.n_card_tokens = n_card_tokens
        self.categorical = bool(categorical)
        self.canonical_hand_slot = bool(canonical_hand_slot)
        if comp_role_vocab not in (8, 9):
            raise ValueError("comp_role_vocab must be 8 or 9")
        self.comp_role_vocab = comp_role_vocab
        self.dims = numeric_dims(self.categorical, comp_role_vocab)
        self.catalog = catalog(tokenizer)
        self.card_to_gid = self.catalog.ids

    def _encode(self, dense, entities, actions, deck, played, events):
        assert len(entities) < self.max_entities
        refs = {}
        gids = [0]
        k = self.n_card_tokens

        def register(c):
            if c and c not in refs:
                if c.upper() in ("UNKNOWN", "UNK", "HIDDEN", "?"):
                    refs[c] = (0, 1)
                else:
                    gid = self.card_to_gid.get(c)
                    if gid is None:
                        gid = len(self.catalog.rows)
                        self.catalog.rows.append(self.tokenizer.encode_text(c))
                        self.card_to_gid[c] = gid
                    refs[c] = (len(gids), 0)
                    gids.append(gid)

        refs.update({"": (0, 0), None: (0, 0)})
        for e in entities:
            register(e[0])
        for e in entities:
            for c, _ in e[4]:
                register(c)
        for a in actions:
            register(a[0])
            register(a[1])
        for c, _ in deck + played:
            register(c)
        for e in events:
            register(e[0])
            register(e[1])

        length = (4 + (1 + k*(len(gids)-1) if k > 1 else 0) + len(events) + len(entities)
                  + sum(len(e[4]) for e in entities) + len(deck) + len(played) + len(actions))
        if length > self.max_seq_len:
            if not events:
                raise ValueError("State and glossary exceed sequence capacity")
            # Rebuild references so a discarded event cannot leak through its glossary entry.
            return self._encode(dense, entities, actions, deck, played, events[1:])
        assert len(gids) <= self.max_refs
        ids = np.empty(length, np.int32)
        ptr = np.zeros((6, length), np.int16)
        pos = {k: [] for k in self.dims}
        vals = {k: [] for k in self.dims}
        slots = np.full(length, -1, np.int32)
        p = 0
        if k > 1:
            ids[0] = 13
            p = 1 + k*(len(gids)-1)
            ids[1:p] = 1
            ptr[0, 1:p].reshape(-1, k)[:] = np.arange(1, len(gids))[:, None]
            slots[1:p].reshape(-1, k)[:] = np.arange(k)
        ids[p] = 14
        p += 1

        def emit(tag, name, features, ref=0, ent=0, sr=0, tr=0, se=0, te=0):
            nonlocal p
            ids[p] = tag
            ptr[:, p] = ref, ent, sr, tr, se, te
            pos[name].append(p)
            vals[name].append(features)
            p += 1

        for s, t, kind, own, side, ts, turn, delta in events:
            sr, su = refs[s]
            tr, tu = refs[t]
            prefix = ([*_onehot(kind, 16), own, *_onehot(side, 7)] if self.categorical
                      else [kind/15, own, side/2])
            emit(4, "event", [*prefix, min(15, max(0, ts))/15,
                              min(63, max(0, turn))/63, su, tu, *delta], sr=sr, tr=tr)
        ids[p] = 15
        p += 1
        emit(5, "dense", dense)
        locations = [-1]
        for i, (c, zone, slot, attrs, comps) in enumerate(entities, 1):
            locations.append(p)
            r, u = refs[c]
            zones = _onehot(zone, 9) if self.categorical else [zone/8]
            if self.canonical_hand_slot and zone == 3:
                slot_val = 0
                attrs = list(attrs)
                if len(attrs) > 9:
                    attrs[9] = 0.0
            else:
                slot_val = 0 if zone in (6, 7) else slot/16
            emit(6, "entity", [*zones, slot_val, u, *attrs], r, i)
            for c, role in comps:
                r, u = refs[c]
                if role == 8 and self.comp_role_vocab == 8:
                    role = 2
                roles = _onehot(role, self.comp_role_vocab) if self.categorical else [role/16]
                emit(7, "component", [*roles, u], r, i)
        for tag, name, items in ((8, "deck", deck), (9, "played", played)):
            for c, count in items:
                r, u = refs[c]
                emit(tag, name, [count/10, u], r)
        src, tgt = [], []
        for s, t, kind, se, te, position, choice, flags in actions:
            sr, su = refs[s]
            tr, tu = refs[t]
            se = se if 0 < se < len(locations) else 0
            te = te if 0 < te < len(locations) else 0
            src.append(locations[se])
            tgt.append(locations[te])
            if self.categorical:
                choose_bucket = 0 if choice <= 0 else min(int(choice), 3)
                has_pos = 1.0 if position >= 0 else 0.0
                pos_val = min(max(int(position), 0), 7) / 7.0 if position >= 0 else 0.0
                prefix = [*_onehot(kind, 12), *_onehot(choose_bucket, 4), has_pos, pos_val]
            else:
                prefix = [kind/12, position/8, choice/4]
            emit(10, "action", [*prefix, *flags, su, tu, se > 0, te > 0],
                 sr=sr, tr=tr, se=se, te=te)
        ids[p] = 11
        assert p == length - 1
        numeric = {k: (np.asarray(pos[k], np.int32), np.asarray(vals[k], np.float32).reshape(-1, d))
                   for k, d in self.dims.items()}
        numeric["event"][1][:, -6:] /= 10
        lookup = np.asarray(gids, np.int32)
        return CompactStep(ids, ids.astype(np.uint8), *ptr, numeric,
                           numeric["action"][0], np.asarray(src, np.int32), np.asarray(tgt, np.int32), p,
                           lookup[ptr[0]], lookup[ptr[2]], lookup[ptr[3]], slots)



_EYE16, _EYE12, _EYE9, _EYE8, _EYE7, _EYE4 = (
    np.eye(n, dtype=np.float32) for n in (16, 12, 9, 8, 7, 4))


def build_wire_lookup(encoder, cards):
    gids = np.zeros(len(cards), np.int32)
    unknown = np.zeros(len(cards), np.float32)
    for i, card in enumerate(cards):
        if not i or not card:
            continue
        if card.upper() in ("UNKNOWN", "UNK", "HIDDEN", "?"):
            unknown[i] = 1
        else:
            if card not in encoder.card_to_gid:
                encoder.card_to_gid[card] = len(encoder.catalog.rows)
                encoder.catalog.rows.append(encoder.tokenizer.encode_text(card))
            gids[i] = encoder.card_to_gid[card]
    return gids, unknown


def _base_len(row):
    return (4 + len(row["tok_ids"]) + np.count_nonzero(row.get("tok_comp_ids", ()))
            + len(row["deck"]) + len(row["played"]) + len(row["act_ids"]))


def estimate_wire_seq_len(row, max_events, max_seq_len):
    return min(_base_len(row) + min(len(row["ev_src"]), max_events), max_seq_len)


def encode_wire_batch_v2(rows, encoder, wire_to_gid, wire_is_unk, *, use_cache=True):
    if not rows or encoder.n_card_tokens != 1:
        raise ValueError("Expected nonempty single-card-token batch")
    bases = np.array([_base_len(r) for r in rows], dtype=np.int64)
    if bases.max() > encoder.max_seq_len:
        raise ValueError("State and glossary exceed sequence capacity")
    lengths = np.minimum(bases + [min(len(r["ev_src"]), encoder.max_events) for r in rows],
                         encoder.max_seq_len)
    width = int(lengths.max())
    shape = (len(rows), width)
    ids = np.zeros(shape, np.int32)
    data = {k: np.zeros(shape, np.int16) for k in POINTERS}
    for k in ACTIONS:
        data[k] = np.full((len(rows), max(len(r["act_ids"]) for r in rows)), -1, np.int32)
    tables = np.zeros((3, *shape), np.int32)
    positions = {k: [] for k in encoder.dims}
    features = {k: [] for k in encoder.dims}
    categorical = encoder.categorical

    for i, row in enumerate(rows):
        def emit(name, tag, pos, *columns):
            ids[i, pos] = tag
            positions[name].append(pos + i * width)
            features[name].append(np.column_stack(columns).astype(np.float32, copy=False))

        n = len(row["tok_ids"])
        assert n < encoder.max_entities
        ev = int(lengths[i] - bases[i])
        end = int(lengths[i] - 1)
        ids[i, [0, ev + 1, end]] = 14, 15, 11
        if ev:
            s, t, meta, delta = (np.asarray(row[k][-ev:]) for k in
                                 ("ev_src", "ev_tgt", "ev_meta", "ev_delta"))
            kind, own, side, ts, turn = meta.T
            prefix = ((_EYE16[kind.clip(0, 15)], own, _EYE7[side.clip(0, 6)])
                      if categorical else (kind / 15, own, side / 2))
            pos = np.arange(1, ev + 1, dtype=np.int32)
            tables[1, i, pos], tables[2, i, pos] = wire_to_gid[s], wire_to_gid[t]
            emit("event", 4, pos, *prefix, ts.clip(0, 15) / 15, turn.clip(0, 63) / 63,
                 wire_is_unk[s], wire_is_unk[t], delta)
            features["event"][-1][:, -6:] /= 10
        emit("dense", 5, np.array([ev + 2], np.int32), np.asarray(row["dense"])[None])
        p = ev + 3
        locations = np.full(n + 1, -1, np.int32)
        if n:
            comps = np.asarray(row.get("tok_comp_ids", ()))
            counts = np.count_nonzero(comps, axis=1) if comps.size else np.zeros(n, int)
            # Each entity is immediately followed by its nonzero components.
            locations[1:] = p + np.arange(n) + counts.cumsum() - counts
            pos = locations[1:]
            c, zone, slot, attrs = (np.asarray(row[k]) for k in
                                    ("tok_ids", "tok_zone", "tok_slot", "tok_attrs"))
            tables[0, i, pos] = wire_to_gid[c]
            data["ent_id"][i, pos] = np.arange(1, n + 1)
            slots = slot / 16
            slots[(zone == 6) | (zone == 7)] = 0
            if encoder.canonical_hand_slot:
                slots[zone == 3] = 0
                attrs = attrs.copy()
                attrs[zone == 3, 9] = 0
            emit("entity", 6, pos, _EYE9[zone.clip(0, 8)] if categorical else zone / 8,
                 slots, wire_is_unk[c], attrs)
            if counts.any():
                owner, col = comps.nonzero()
                c = comps[owner, col]
                role = np.asarray(row["tok_comp_roles"])[owner, col]
                pos = (p + owner + 1 + np.arange(len(owner))).astype(np.int32)
                tables[0, i, pos] = wire_to_gid[c]
                data["ent_id"][i, pos] = owner + 1
                emit("component", 7, pos, component_role_features(role, encoder),
                     wire_is_unk[c])
            p += n + int(counts.sum())
        for tag, name in ((8, "deck"), (9, "played")):
            if len(row[name]):
                c = np.asarray(row[name])
                pos = np.arange(p, p + len(c), dtype=np.int32)
                tables[0, i, pos] = wire_to_gid[c]
                emit(name, tag, pos, np.asarray(row[name + "_counts"]) / 10, wire_is_unk[c])
                p += len(c)
        if p < end:
            s, t = np.asarray(row["act_ids"]).T
            kind, se, te, place, choice = np.asarray(row["act_info"]).T
            pos = np.arange(p, end, dtype=np.int32)
            tables[1, i, pos], tables[2, i, pos] = wire_to_gid[s], wire_to_gid[t]
            data["action_pos"][i, :len(pos)] = pos
            valid = []
            for prefix, index in (("src", se), ("tgt", te)):
                index = np.where((index > 0) & (index <= n), index, 0)
                data[prefix + "_ent_id"][i, pos] = index
                data["action_" + prefix + "_pos"][i, :len(pos)] = locations[index]
                valid.append(index > 0)
            cols = ((_EYE12[kind.clip(0, 11)], _EYE4[choice.clip(0, 3)],
                     place >= 0, place.clip(0, 7) / 7) if categorical else
                    (kind / 12, place / 8, choice / 4))
            emit("action", 10, pos, *cols, row["act_flags"], wire_is_unk[s], wire_is_unk[t], *valid)
        if end - 3 + ev + len(row["act_ids"]) >= encoder.max_refs:
            assert np.count_nonzero(np.unique(tables[:, i])) < encoder.max_refs

    data.update(token_ids=ids, record_type=ids.astype(np.uint8), value_pos=lengths - 1,
                card_slot=np.full(shape, -1, np.int32))
    if lengths.min() != width:
        data["mask"] = np.arange(width) < lengths[:, None]
    for name, dim in encoder.dims.items():
        data[name + "_idx"] = (np.concatenate(positions[name]) if positions[name]
                               else np.empty(0, np.int32))
        data[name] = np.concatenate(features[name]) if features[name] else np.empty((0, dim), np.float32)
    batch = {k: torch.from_numpy(v) for k, v in data.items()}
    _attach_cards(batch, tables, encoder.catalog, use_cache)
    return batch


def collate_steps_v2(steps, tokenizer, device=None, use_cache=False):
    batch = collate_steps(steps)
    cat = catalog(tokenizer)
    shape = batch["token_ids"].shape
    tables = np.zeros((3, *shape), np.int32)
    slots = np.full(shape, -1, np.int32)
    for i, s in enumerate(steps):
        n = s.value_pos + 1
        tables[:, i, :n] = s.card_gid, s.src_gid, s.tgt_gid
        slots[i, :n] = s.card_slot
    batch["card_slot"] = torch.from_numpy(slots)
    _attach_cards(batch, tables, cat, use_cache)
    return {k: v.to(device) for k, v in batch.items()} if device else batch


def _attach_cards(batch, tables, cat, use_cache):
    if not use_cache or tables.max() > cat.size:
        gids = np.unique(tables)
        gids = gids[gids != 0]
        batch["unique_gids"] = torch.from_numpy(gids)
        ids, mask = cat.bpe(gids)
        batch["card_bpe_ids"], batch["card_bpe_mask"] = ids, mask
        if ids.size(0) > 32 and ids.size(1) > 48:
            lens = np.array([len(cat.rows[i]) for i in gids], dtype=np.int32)
            short = np.flatnonzero(lens <= 48).astype(np.int64)
            long = np.flatnonzero(lens > 48).astype(np.int64)
            if short.size and long.size and (width := int(lens[short].max())) > 0:
                for name, idx, end in (("short", short, width), ("long", long, None)):
                    batch[f"card_{name}_idx"] = torch.from_numpy(idx)
                    batch[f"card_{name}_ids"] = torch.from_numpy(ids.numpy()[idx, :end])
                    batch[f"card_{name}_mask"] = torch.from_numpy(mask.numpy()[idx, :end])
        remap = np.zeros(len(cat.rows), np.int32)
        remap[gids] = np.arange(1, len(gids)+1)
        tables = remap[tables]
    for key, data in zip(("card_gid", "src_gid", "tgt_gid"), tables):
        batch[key] = torch.from_numpy(data)
