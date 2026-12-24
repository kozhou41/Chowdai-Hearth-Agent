"""JSONL counterpart of MixedWorker's v3 wire mask."""

import sys
from pathlib import Path

import numpy as np

exp_dir = str(Path(__file__).resolve().parents[1])
if exp_dir not in sys.path:
    sys.path.insert(0, exp_dir)

from autostone_gpu_server import prev_turns_prefix_length, mask_eot_dead_features_row
from train_autostone import EOT_DEAD_TURN_TAGS, GLOBAL_DEAD_COUNTER_TAGS_V3


EOT_STRIP_TAGS_V3 = frozenset((*GLOBAL_DEAD_COUNTER_TAGS_V3, *EOT_DEAD_TURN_TAGS))
EOT_MASK_MODES = ("legacy", "keep_curr_turn", "none")


def _validate_mode(mode):
    if mode not in EOT_MASK_MODES:
        raise ValueError(f"Invalid EOT mask mode: {mode}")


def _eot_end_index_jsonl(events):
    for idx in range(len(events) - 1, -1, -1):
        event = events[idx]
        if event["EventType"] != 13:
            return idx + 1 if event["EventType"] == 6 and event["IsOwn"] else None
    return None


def _eot_end_index_meta(meta):
    for idx in range(len(meta) - 1, -1, -1):
        kind, own = meta[idx, :2]
        if kind != 13:
            return idx + 1 if kind == 6 and own == 1 else None
    return None


def mask_v62_eot_jsonl(game, sample, *, mode="legacy"):
    _validate_mode(mode)
    seat = sample["Seat"]
    end = sample.get("EventCursor", 0)
    if mode == "none":
        return game, dict(sample, EventCursor=end, Actions=[])
    state = sample["State"]
    key = f"EventsSeat{seat}"
    # AutoEventLog.Recent limits history before the server strips the current turn.
    recent = game[key][max(0, end - 256):end]
    if mode == "legacy":
        if not (recent and recent[-1]["EventType"] == 6 and recent[-1]["IsOwn"] == 1):
            return game, dict(Seat=seat, EventCursor=end, State=state, Actions=[])
    else:
        keep = _eot_end_index_jsonl(recent)
        if keep is None:
            return game, dict(sample, EventCursor=end, Actions=[])

    dense = list(state["Dense128"])
    dense[76] = dense[107] = 0.0
    dense[89:93] = [0.0] * 4
    tokens = []
    for token in state["Tokens"]:
        zone = token["Zone"]
        if zone in (6, 7) and token["CardId"] in EOT_STRIP_TAGS_V3:
            continue
        masked = token.copy()
        if zone in (3, 6, 7):
            masked["Slot"] = 0
        attrs = token["Attrs"]
        if zone == 1:
            indices = (11,)
        elif zone == 3:
            indices = (2, 9)
        elif zone == 4:
            indices = (16, 24)
        elif zone == 6 and attrs[0] > 0.5 and attrs[3] != 1:
            indices = (9,)
        else:
            indices = ()
        if indices:
            masked["Attrs"] = list(attrs)
            for index in indices:
                masked["Attrs"][index] = 0.0
        tokens.append(masked)

    if mode == "legacy":
        meta = np.array([[e["EventType"], e["IsOwn"], e["TargetSide"], e["TurnStep"], e["Turn"]]
                         for e in recent], dtype=np.int32)
        keep = prev_turns_prefix_length(meta)
    masked_state = dict(state, Dense128=dense, Tokens=tokens)
    return {key: recent[:keep]}, dict(Seat=seat, EventCursor=keep, State=masked_state, Actions=[])


def mask_v62_eot_wire_row(row, eot_global_ids, eot_strip_ids, *, mode="legacy"):
    _validate_mode(mode)
    if mode == "none":
        return row
    meta = row["ev_meta"]
    if mode == "legacy":
        if not (len(meta) and meta[-1][0] == 6 and meta[-1][1] == 1):
            return row
        keep = prev_turns_prefix_length(meta)
    else:
        keep = _eot_end_index_meta(meta)
        if keep is None:
            return row
    masked = mask_eot_dead_features_row(
        row, version=3, strip_ids=eot_strip_ids, global_strip_ids=eot_global_ids)
    dense = masked["dense"].copy()
    dense[89:93] = 0.0
    masked["dense"] = dense
    own_board = np.asarray(masked["tok_zone"]) == 4
    if own_board.any():
        attrs = masked["tok_attrs"].copy()
        attrs[own_board, 16] = 0.0
        attrs[own_board, 24] = 0.0
        masked["tok_attrs"] = attrs
    for name in ("ev_src", "ev_tgt", "ev_meta", "ev_delta"):
        masked[name] = masked[name][:keep]
    return masked
