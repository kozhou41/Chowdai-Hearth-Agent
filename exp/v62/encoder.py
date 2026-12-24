from dataclasses import dataclass

import numpy as np
import torch

DIMS = dict(dense=128, entity=47, event=13, component=2, deck=2, played=2, action=11)
POINTERS = ("ref_id", "ent_id", "src_ref_id", "tgt_ref_id", "src_ent_id", "tgt_ent_id")
ACTIONS = ("action_pos", "action_src_pos", "action_tgt_pos")
FLAGS = ("HasTarget", "TargetIsOwnHero", "TargetIsEnemyHero", "IsMinionPlayWithBoard")


@dataclass
class EncodedStep:
    token_ids: np.ndarray
    record_type: np.ndarray
    ref_id: np.ndarray
    ent_id: np.ndarray
    src_ref_id: np.ndarray
    tgt_ref_id: np.ndarray
    src_ent_id: np.ndarray
    tgt_ent_id: np.ndarray
    numeric: dict
    action_pos: np.ndarray
    action_src_pos: np.ndarray
    action_tgt_pos: np.ndarray
    value_pos: int


class V62Encoder:
    def __init__(self, tokenizer, max_events=64, max_refs=192, max_entities=128, max_seq_len=4096):
        self.tokenizer = tokenizer
        self.max_events = max_events
        self.max_refs = max_refs
        self.max_entities = max_entities
        self.max_seq_len = max_seq_len

    def encode_jsonl_step(self, game, step):
        state = step["State"]
        end = step["EventCursor"]
        history = game[f"EventsSeat{step['Seat']}"]
        if not 0 <= end <= len(history):
            raise ValueError("Invalid EventCursor")
        events = [(e.get("SourceCardId"), e.get("TargetCardId"), e["EventType"], e["IsOwn"],
                   e["TargetSide"], e["TurnStep"], e["Turn"], e["Delta6"])
                  for e in history[max(0, end-self.max_events):end]]
        entities = [(t["CardId"], t["Zone"], t["Slot"], t["Attrs"],
                     [(c, r) for c, r in zip(t.get("CompIds", ()), t.get("CompRoles", ())) if c])
                    for t in state["Tokens"]]
        actions = [(a.get("SourceCardId"), a.get("TargetCardId"), a["ActionType"],
                    a["SourceTokenIdx"], a["TargetTokenIdx"], a["Position"], a["ChooseOne"],
                    [a[k] for k in FLAGS]) for a in step["Actions"]]
        return self._encode(state["Dense128"], entities, actions,
                            [(x["Id"], x["Count"]) for x in state["OwnDeck"]],
                            [(x["Id"], x["Count"]) for x in state["OppPlayed"]], events)

    def encode_wire_row(self, row, id_to_card_str):
        def card(i):
            return id_to_card_str[int(i)] if i else ""

        entities = []
        for i, cid in enumerate(row["tok_ids"]):
            components = []
            if "tok_comp_ids" in row:
                components = [(card(c), r) for c, r in zip(row["tok_comp_ids"][i],
                                                           row["tok_comp_roles"][i]) if c]
            entities.append((card(cid), row["tok_zone"][i], row["tok_slot"][i],
                             row["tok_attrs"][i], components))
        actions = [(card(s), card(t), *info, flags) for (s, t), info, flags in
                   zip(row["act_ids"], row["act_info"], row["act_flags"])]
        start = max(0, len(row["ev_src"]) - self.max_events)
        events = [(card(s), card(t), *meta, delta) for s, t, meta, delta in
                  zip(*(row[k][start:] for k in ("ev_src", "ev_tgt", "ev_meta", "ev_delta")))]
        return self._encode(row["dense"], entities, actions,
                            [(card(i), n) for i, n in zip(row["deck"], row["deck_counts"])],
                            [(card(i), n) for i, n in zip(row["played"], row["played_counts"])], events)

    def _encode(self, dense, entities, actions, deck, played, events):
        assert len(entities) < self.max_entities
        refs = {}
        spans = []

        def register(c):
            if c and c not in refs:
                if c.upper() in ("UNKNOWN", "UNK", "HIDDEN", "?"):
                    refs[c] = (0, 1)
                else:
                    tokens, missing = self.tokenizer.encode_card(c)
                    spans.append((2 if missing else 1, *tokens))
                    refs[c] = (len(spans), 0)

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

        length = (5 + sum(map(len, spans)) + len(events) + len(entities)
                  + sum(len(e[4]) for e in entities) + len(deck) + len(played) + len(actions))
        if length > self.max_seq_len:
            if not events:
                raise ValueError("State and glossary exceed sequence capacity")
            # Rebuild references so a discarded event cannot leak through its glossary entry.
            return self._encode(dense, entities, actions, deck, played, events[1:])
        assert len(spans) < self.max_refs
        ids = np.empty(length, np.int32)
        ptr = np.zeros((6, length), np.int16)
        pos = {k: [] for k in DIMS}
        vals = {k: [] for k in DIMS}
        ids[0] = 13
        p = 1
        for i, span in enumerate(spans, 1):
            stop = p + len(span)
            ids[p:stop] = span
            ptr[0, p:stop] = i
            p = stop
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
            emit(4, "event", [kind/15, own, side/2, min(15, max(0, ts))/15,
                              min(63, max(0, turn))/63, su, tu, *delta], sr=sr, tr=tr)
        ids[p] = 15
        p += 1
        emit(5, "dense", dense)
        locations = [-1]
        for i, (c, zone, slot, attrs, comps) in enumerate(entities, 1):
            locations.append(p)
            r, u = refs[c]
            emit(6, "entity", [zone/8, 0 if zone in (6, 7) else slot/16, u, *attrs], r, i)
            for c, role in comps:
                r, u = refs[c]
                emit(7, "component", [role/16, u], r, i)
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
            emit(10, "action", [kind/12, position/8, choice/4, *flags, su, tu, se > 0, te > 0],
                 sr=sr, tr=tr, se=se, te=te)
        ids[p] = 11
        assert p == length - 1
        numeric = {k: (np.asarray(pos[k], np.int32), np.asarray(vals[k], np.float32).reshape(-1, d))
                   for k, d in DIMS.items()}
        numeric["event"][1][:, 7:] /= 10
        return EncodedStep(ids, np.where(ids < 16, ids, 1).astype(np.uint8), *ptr, numeric,
                           numeric["action"][0], np.asarray(src, np.int32), np.asarray(tgt, np.int32), p)


def collate_steps(steps, device=None):
    lengths = np.array([s.value_pos + 1 for s in steps])
    width = int(lengths.max())
    batch = {}

    def put(key, array):
        batch[key] = torch.as_tensor(array, device=device)

    for key in ("token_ids", "record_type", *POINTERS, *ACTIONS):
        rows = [getattr(s, key) for s in steps]
        action = key in ACTIONS
        size = max(map(len, rows)) if action else width
        data = np.full((len(rows), size), -1 if action else 0, rows[0].dtype)
        for dst, row in zip(data, rows):
            dst[:len(row)] = row
        put(key, data)
    for name in DIMS:
        pairs = [s.numeric[name] for s in steps]
        put(name + "_idx", np.concatenate([i * width + p for i, (p, _) in enumerate(pairs)]))
        put(name, np.concatenate([v for _, v in pairs]))
    put("value_pos", lengths - 1)
    if lengths.min() != width:
        put("mask", np.arange(width) < lengths[:, None])
    return batch
