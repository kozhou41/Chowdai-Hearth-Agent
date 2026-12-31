"""Train AutoStone v3 value models on our rollouts and multi-world pairs."""

import argparse
from array import array
from collections import defaultdict
from dataclasses import replace
import gzip
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_autostone as auto
from v62.protected_seeds import FORBID, seed_ranges


DEFAULT_CONFIG = auto.AutoConfig(arch_version=4, d_model=384, comp_role_vocab=9, use_omniscient_critic=False, value_dropout=0.25,
                                 mask_eot_dead_features=True, eot_mask_version=3)
INITIALIZATION = "random_with_public_semantic_embeddings"
CACHE_VERSION = 1
EOT, TURN0, SOT = range(3)
KINDS = ("eot", "turn0", "sot")
CARD_FIELDS = ("deck", "played", "tok_ids", "tok_comp_ids", "ev_src", "ev_tgt")
DISTILL_FIELDS = ("teacher_ckpts", "teacher_weights", "distill_weight", "distill_temp", "mw_distill_weight")
PROGRESS_TOKEN_NAMES = auto.PROGRESS_TOKEN_NAMES


def mw_path_weights(paths, weights=None):
    if weights is None:
        weights = [1.] * len(paths)
    if len(weights) != len(paths):
        raise ValueError("--mw-train-weights requires one weight per --mw-train-pairs path")
    result = {}
    for path, weight in zip(paths, weights):
        sample_weight = array("f", [weight])[0]
        if not math.isfinite(sample_weight) or sample_weight <= 0:
            raise ValueError("--mw-train-weights must be finite and positive in float32")
        path = path.resolve()
        if result.setdefault(path, weight) != weight:
            raise ValueError(f"Conflicting --mw-train-weights for {path}")
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jsonl-dirs", nargs="+", type=Path, default=[])
    p.add_argument("--jsonl-files", nargs="+", type=Path, default=[])
    p.add_argument("--forbid-seeds", default=FORBID)
    p.add_argument("--embeddings", type=Path, default=auto.DEFAULT_EMBEDDINGS)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--turn0-weight", type=float, default=1.0)
    p.add_argument("--sot-weight", type=float, default=0.0)
    p.add_argument("--progress-sample-weight", type=float, default=1.)
    p.add_argument("--future-aux-weight", type=float, default=0.)
    p.add_argument("--future-aux-horizon", type=int, default=3)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--head-wd", type=float, default=0.05)
    p.add_argument("--card-delta-lr-mult", type=float, default=1.)
    p.add_argument("--card-delta-wd", type=float, help="Weight decay for the separate card delta group (fallback: --wd)")
    p.add_argument("--value-dropout", type=float, help="Value dropout for a fresh model (default: 0.25)")
    p.add_argument("--aux-weight", type=float, default=0.2)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-games", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--init-ckpt", type=Path)
    init.add_argument("--config", type=Path, help="AutoConfig JSON for a fresh model")
    p.add_argument("--teacher-ckpts", type=Path, nargs="+", default=[])
    p.add_argument("--teacher-weights", type=float, nargs="+", default=None)
    p.add_argument("--distill-weight", type=float, default=0.)
    p.add_argument("--distill-temp", type=float, default=1.)
    p.add_argument("--mw-distill-weight", type=float, default=0.)
    p.add_argument("--allow-bc-init", action="store_true")
    p.add_argument("--mw-train-pairs", nargs="+", type=Path, default=[])
    p.add_argument("--mw-train-weights", nargs="+", type=float, default=None)
    p.add_argument("--mw-val-pairs", nargs="+", type=Path, default=[])
    p.add_argument("--mw-batch-size", type=int, default=64)
    p.add_argument("--mw-weight", type=float, default=1.0)
    p.add_argument("--mw-soft-weight", type=float, default=0.35)
    p.add_argument("--mw-huber-weight", type=float, default=0.50)
    p.add_argument("--mw-logit-bce-weight", type=float, default=1.0)
    p.add_argument("--mw-logit-temp", type=float, default=2.0)
    p.add_argument("--mw-delta-power", type=float, default=0.5)
    p.add_argument("--mw-anchor-weight", type=float, default=1.0)
    p.add_argument("--td-lambda", type=float, default=0.0)
    p.add_argument("--td-horizon", type=int, default=3)
    p.add_argument("--mw-hindsight-blend", type=float, default=0.0)
    p.add_argument("--mw-eval-only", action="store_true")
    a = p.parse_args(argv)
    if not math.isfinite(a.progress_sample_weight) or a.progress_sample_weight < 1:
        p.error("--progress-sample-weight must be finite and >= 1")
    if not math.isfinite(a.td_lambda) or not 0 <= a.td_lambda <= 1:
        p.error("--td-lambda must be finite and in [0, 1]")
    if a.td_horizon < 1:
        p.error("--td-horizon must be >= 1")
    if not math.isfinite(a.mw_hindsight_blend) or not 0 <= a.mw_hindsight_blend <= 1:
        p.error("--mw-hindsight-blend must be finite and in [0, 1]")
    if not math.isfinite(a.future_aux_weight) or a.future_aux_weight < 0 or a.future_aux_horizon < 1:
        p.error("--future-aux-weight must be finite and nonnegative; --future-aux-horizon must be >= 1")
    if a.prepare_only and (not a.cache_dir or a.mw_eval_only):
        p.error("--prepare-only requires --cache-dir and is incompatible with --mw-eval-only")
    if a.mw_eval_only and (not a.init_ckpt or not a.mw_val_pairs or a.mw_train_pairs):
        p.error("--mw-eval-only requires --init-ckpt and --mw-val-pairs without --mw-train-pairs")
    if a.mw_train_pairs and not (a.init_ckpt or a.config):
        p.error("--mw-train-pairs requires --init-ckpt or --config")
    if a.config and not (a.jsonl_dirs or a.jsonl_files or a.cache_dir):
        p.error("--config requires anchor data for vocabulary, embeddings and dense statistics")
    if not (0 <= a.distill_weight <= 1 and 0 <= a.mw_distill_weight <= 1):
        p.error("--distill-weight and --mw-distill-weight must be in [0, 1]")
    if not math.isfinite(a.distill_temp) or a.distill_temp <= 0:
        p.error("--distill-temp must be finite and positive")
    if bool(a.teacher_ckpts) != (a.distill_weight > 0):
        p.error("--teacher-ckpts and positive --distill-weight must be supplied together")
    if a.mw_distill_weight and not (a.teacher_ckpts and a.mw_train_pairs):
        p.error("--mw-distill-weight requires --teacher-ckpts and --mw-train-pairs")
    if a.teacher_ckpts and (a.mw_eval_only or a.prepare_only):
        p.error("Distillation requires training")
    if a.teacher_ckpts and a.mw_train_pairs and not (a.mw_anchor_weight or a.mw_distill_weight):
        p.error("MW-only distillation requires positive --mw-distill-weight")
    if a.teacher_weights is not None and (len(a.teacher_weights) != len(a.teacher_ckpts)
            or not all(math.isfinite(w) and w > 0 for w in a.teacher_weights)):
        p.error("--teacher-weights requires one finite positive weight per teacher")
    if a.teacher_ckpts:
        weights = a.teacher_weights or [1.] * len(a.teacher_ckpts)
        scale = max(weights)
        total = math.fsum(w / scale for w in weights)
        a.teacher_weights = [(w / scale) / total for w in weights]
    if a.mw_train_weights is not None:
        try:
            mw_path_weights(a.mw_train_pairs, a.mw_train_weights)
        except ValueError as exc:
            p.error(str(exc))
    if not (a.jsonl_dirs or a.jsonl_files or a.cache_dir or a.mw_train_pairs or a.mw_eval_only):
        p.error("Supply --jsonl-dirs, --jsonl-files, --cache-dir or multi-world data")
    if not (a.prepare_only or a.mw_eval_only or a.out_dir):
        p.error("Training requires --out-dir")
    try:
        seed_ranges(a.forbid_seeds)
    except ValueError as exc:
        p.error(str(exc))
    nonnegative = (a.turn0_weight, a.sot_weight, a.wd, a.head_wd, a.card_delta_lr_mult,
                   0. if a.card_delta_wd is None else a.card_delta_wd, a.aux_weight, a.mw_weight,
                   a.mw_soft_weight, a.mw_huber_weight, a.mw_logit_bce_weight,
                   a.mw_delta_power, a.mw_anchor_weight)
    if (min(a.epochs, a.batch_size, a.cpu_threads, a.mw_batch_size) < 1 or a.max_games < 0
            or not all(math.isfinite(v) for v in (*nonnegative, a.lr, a.min_lr, a.grad_clip, a.mw_logit_temp))
            or not 0 <= a.min_lr <= a.lr or min(a.lr, a.grad_clip) <= 0
            or min(nonnegative) < 0 or a.mw_logit_temp <= 0
            or (a.value_dropout is not None and not 0 <= a.value_dropout < 1)
            or not 0 <= a.warmup_frac < 0.5):
        p.error("Invalid learning rates, weights, clipping, batch size, epochs or game limit")
    if (a.mw_train_pairs and not a.mw_anchor_weight
            and not a.mw_weight * (a.mw_soft_weight + a.mw_huber_weight + a.mw_logit_bce_weight)):
        p.error("MW-only training requires positive MW loss weights")
    return a


def jsonl_paths(a):
    paths = set(a.jsonl_files)
    for directory in a.jsonl_dirs:
        if not directory.is_dir():
            raise ValueError(f"Not a JSONL directory: {directory}")
        paths.update(directory.rglob("*.jsonl"))
    paths = sorted({p.resolve() for p in paths if p.suffix == ".jsonl" and not p.name.endswith(".partial.jsonl")})
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("No complete JSONLs found or an input file is missing")
    return paths


def card_ids(node):
    """Collect IDs even from unused decisions, sibling states and histories."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("CardId", "SourceCardId", "TargetCardId") or (key == "Id" and "Count" in node):
                if isinstance(value, str) and value:
                    yield value
            elif key in ("CompIds", "OppHandIds"):
                yield from (card for card in value or () if isinstance(card, str) and card)
            elif isinstance(value, (dict, list)):
                yield from card_ids(value)
    elif isinstance(node, list) and node and isinstance(node[0], dict):
        for child in node:
            yield from card_ids(child)


def turn_step(sample):
    if "TurnStep" in sample:
        return sample["TurnStep"]
    state = sample["State"]
    if "TurnStep" in state:
        return state["TurnStep"]
    # AutoStep has no TurnStep property in C#; EncodeAutoState stores it / 10.
    dense = auto.dense_features(state)
    if len(dense) <= 107:
        raise ValueError("SOT extraction requires TurnStep or dense feature 107")
    return round(dense[107] * 10)


class PackedRows:
    """Ragged numpy columns backed by growable byte arrays, not per-row Python objects."""

    def __init__(self, fields):
        self.fields = fields
        self.storage = {key: bytearray() for key in fields}
        self.offsets = {key: array("q", [0]) for key in fields}
        self.arrays = None

    def append(self, row):
        for key, (dtype, shape) in self.fields.items():
            values = np.asarray(row[key], dtype=dtype).reshape(-1, *shape)
            self.storage[key].extend(values.tobytes())
            offsets = self.offsets[key]
            offsets.append(offsets[-1] + len(values))

    def finish(self):
        self.arrays = {key: np.frombuffer(self.storage[key], dtype=dtype).reshape(-1, *shape)
                       for key, (dtype, shape) in self.fields.items()}
        self._index_layouts()

    def _index_layouts(self):
        # Verify once, including for old mmap caches. Never assume related columns
        # have identical offsets just because their total lengths happen to match.
        self.layouts = {}
        for key, offsets in self.offsets.items():
            group = key.split("_", 1)[0]
            ref = {"tok": "tok_ids", "ev": "ev_src"}.get(group, group)
            self.layouts[key] = (ref if ref in self.offsets and
                                 np.array_equal(offsets, self.offsets[ref]) else key)

    def __len__(self):
        return len(next(iter(self.offsets.values()))) - 1

    def __getitem__(self, index):
        return {key: values[self.offsets[key][index]:self.offsets[key][index + 1]]
                for key, values in self.arrays.items()}

    @property
    def nbytes(self):
        return sum(v.nbytes for v in self.arrays.values()) + sum(np.asarray(v).nbytes for v in self.offsets.values())

    def save(self, directory, prefix):
        for key in self.fields:
            np.save(directory / f"{prefix}_{key}.npy", self.arrays[key], allow_pickle=False)
            np.save(directory / f"{prefix}_{key}_offsets.npy", np.asarray(self.offsets[key], dtype=np.int64),
                    allow_pickle=False)

    def load(self, directory, prefix):
        self.storage = {}
        self.arrays = {}
        for key, (dtype, shape) in self.fields.items():
            values = cache_array(directory, f"{prefix}_{key}")
            offsets = cache_array(directory, f"{prefix}_{key}_offsets")
            if (values.dtype != dtype or values.shape[1:] != shape or offsets.dtype != np.int64
                    or offsets.ndim != 1 or not len(offsets) or offsets[0] != 0
                    or offsets[-1] != len(values)):
                raise ValueError(f"Invalid packed cache column: {prefix}_{key}")
            self.arrays[key], self.offsets[key] = values, offsets
        if len({len(v) for v in self.offsets.values()}) != 1:
            raise ValueError(f"Inconsistent packed cache row counts: {prefix}")
        self._index_layouts()


def cache_array(directory, name):
    return np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def _progress_hits(states, vocab, vocab_lut):
    cols = states.arrays

    def matches(ids, names):
        return np.isin(ids, [vocab[name] for name in names if vocab.get(name, 0) > 0])

    def rows(key, indices):
        # Repeated offsets represent empty rows.
        return np.searchsorted(states.offsets[key], indices, side="right") - 1

    ids, deck = cols["tok_ids"], cols["deck"]
    if vocab_lut is not None:
        ids, deck = vocab_lut[ids], vocab_lut[deck]
    hits = matches(ids, PROGRESS_TOKEN_NAMES)
    quests = np.isin(cols["tok_zone"], (6, 7)) & (cols["tok_attrs"][:, 2] > .5)
    hits |= quests & (ids != vocab.get("GLOBAL_NZOTH_DR_POOL", -1))
    indices = np.flatnonzero(hits)
    portals = np.flatnonzero(matches(deck, (*auto.PORTAL_PROGRESS, "TIME_020")))
    payoff = np.zeros(len(states), dtype=bool)
    payoff[rows("deck", np.flatnonzero(matches(deck, auto.NZOTH_PAYOFFS)))] = True
    owned = np.isin(cols["tok_zone"], auto.OWN_CARD_ZONES)
    payoff[rows("tok_ids", np.flatnonzero(owned & matches(ids, auto.NZOTH_PAYOFFS)))] = True
    return (rows("tok_ids", indices), indices, ids), (rows("deck", portals), deck[portals]), payoff


def progress_rows(states, vocab, vocab_lut=None):
    dense = states.arrays["dense"]
    # Herald is common background progress, but a change between MW choices matters.
    active = (dense[:, [108, 109, 112, 113]] > 0).any(axis=1)
    tokens, portals, payoff = _progress_hits(states, vocab, vocab_lut)
    active[tokens[0]] = True
    active[portals[0]] = True
    if dense.shape[1] > 114:
        active |= payoff & (dense[:, 114] > 0)
    return active


def progress_divergent_pairs(states, vocab, vocab_lut=None):
    cols = states.arrays
    dense = cols["dense"]
    delta = np.abs(dense[::2, 108:115] - dense[1::2, 108:115]) > 1e-5
    divergent = delta[:, :6].any(axis=1)
    tokens, portals, payoff = _progress_hits(states, vocab, vocab_lut)
    if dense.shape[1] > 114:
        divergent |= delta[:, 6] & (payoff[::2] | payoff[1::2])

    # Only materialize signatures for rows with relevant tokens or deck cards.
    signatures = defaultdict(lambda: ([], []))
    rows, indices, ids = tokens
    for row, i in zip(rows, indices):
        attrs = cols["tok_attrs"][i]
        signatures[row // 2][row % 2].append(
            (ids[i], cols["tok_zone"][i], round(float(attrs[2]), 2), round(float(attrs[8]), 3)))
    for row, card in zip(*portals):
        signatures[row // 2][row % 2].append((card,))
    for pair, (a, b) in signatures.items():
        divergent[pair] |= sorted(a) != sorted(b)
    return divergent


def public_progress_scalars(sample):
    state = sample["State"]
    progress = []
    for opponent in (False, True):
        components, quests, _ = auto.public_progress_components(state, opponent=opponent)
        progress.append(sum(components) + sum(quests.values()))
    for token in state.get("Tokens", ()) or ():
        zone = token["Zone"]
        if zone not in (6, 7) or token["CardId"] != "GLOBAL_PENDING_QUEST_REWARD":
            continue
        attrs = auto.feature_vector(token["Attrs"], 9)
        progress[zone - 6] += min(1., attrs[8] * 3)
    return progress[0], progress[1], (sample.get("OwnHp", 30) - sample.get("OppHp", 30)) / 30.


def future_eot_targets(samples, horizon):
    by_seat = defaultdict(list)
    for i, sample in enumerate(samples):
        by_seat[sample["Seat"]].append(i)
    targets = np.empty((len(samples), 4), dtype=np.float32)
    for indices in by_seat.values():
        indices.sort(key=lambda i: (samples[i].get("Turn", samples[i]["State"].get("Turn", 0)),
                                    samples[i].get("EventCursor", 0)))
        values = [public_progress_scalars(samples[i]) for i in indices]
        for k, i in enumerate(indices):
            own, opp, hp = values[min(k + horizon, len(indices) - 1)]
            targets[i] = own, opp, hp, own - values[k][0]
    return targets


def _packed_batch(data, ix, device, config, lut=None):
    pairs = isinstance(data, MWPairDataset)
    states = data.rows if pairs else data.states
    if pairs:
        histories, refs = states, ix
    else:
        histories = data.histories
        refs = np.asarray(data.refs)[ix]
        ends = np.asarray(data.cursors)[ix].astype(np.int64)
        starts = np.maximum(0, ends - config.max_events)

    batch = {}

    plans = {}

    def indices(columns, key, ids, history):
        offsets = np.asarray(columns.offsets[key])
        left, right = offsets[ids], offsets[ids + 1]
        if history:
            if pairs:
                if config.max_events < data.config.max_events:
                    left = np.maximum(left, right - config.max_events)
            else:
                right, left = np.minimum(right, left + ends), left + starts
        lengths = np.maximum(0, right - left)
        pos = np.arange(lengths.max())
        valid = pos < lengths[:, None]
        # Advanced indexing copies even read-only mmap data. Redirect padding
        # before gathering, then zero it after translation (ID zero is data too).
        index = left[:, None] + pos
        padding = ~valid
        index[padding] = 0
        return index, padding, lengths, valid

    def gather(columns, key, ids, dtype, history=False):
        layout = history, columns.layouts[key]
        if layout not in plans:
            plans[layout] = indices(columns, key, ids, history)
        index, padding, lengths, valid = plans[layout]
        values = np.asarray(columns.arrays[key]).take(index, axis=0)
        if key in CARD_FIELDS and lut is not None:
            values = lut[values]
        if key == "tok_comp_roles" and config.comp_role_vocab == 8:
            values[values == 8] = 2
        values[padding] = 0
        target_dtype = torch.long if dtype == np.int32 else torch.float32
        batch[key] = torch.from_numpy(values).to(device=device, dtype=target_dtype, non_blocking=True)
        return lengths, valid

    for key, (dtype, shape) in auto.state_fields(config, False).items():
        if key.startswith("act_"):
            batch[key] = torch.empty((len(ix), 0, *shape), device=device,
                                     dtype=torch.long if dtype == np.int32 else torch.float32)
        else:
            _, valid = gather(states, key, ix, dtype)
            if key == "tok_ids":
                tok_mask = valid
    dense = np.asarray(states.offsets["dense"])
    if np.any(dense[ix] >= dense[ix + 1]):
        raise IndexError("index 0 is out of bounds for axis 0 with size 0")
    batch["dense"] = torch.from_numpy(np.asarray(states.arrays["dense"])[dense[ix]]).to(device, non_blocking=True)
    batch["tok_mask"] = torch.from_numpy(tok_mask).to(device, non_blocking=True)
    batch["act_mask"] = torch.empty((len(ix), 0), dtype=torch.bool, device=device)
    for key, (dtype, _) in auto.EVENT_FIELDS.items():
        lengths, valid = gather(histories, key, refs, dtype, history=True)
        if key == "ev_src":
            ev_lengths, ev_mask = lengths, valid
    batch["ev_lengths"] = torch.from_numpy(ev_lengths).to(device, non_blocking=True)
    batch["ev_mask"] = torch.from_numpy(ev_mask).to(device, non_blocking=True)
    return batch


def _dataset_batch(data, indices, device):
    if not isinstance(indices, (list, tuple, np.ndarray, range)):
        indices = list(indices)
    pairs = isinstance(data, MWPairDataset)
    try:
        ix = np.asarray(indices)
    except ValueError:  # Ragged lists have no NumPy index vector.
        ix = np.asarray(indices, dtype=object)
    if (ix.ndim == 1 and ix.size and ix.dtype.kind in "iu"
            and ix.min() >= 0 and ix.max() < len(data)):
        ix = ix.astype(np.intp, copy=False)
        if pairs:
            ix = (ix[:, None] * 2 + (0, 1)).ravel()
        return _packed_batch(data, ix, device, data.config, None if pairs else data.vocab_lut)

    # Preserve Python indexing and the original exceptions for unusual inputs.
    rows = ([data.row(2 * i + side) for i in indices for side in (0, 1)] if pairs
            else [data.row(i) for i in indices])
    return auto.pack_states(rows, device, config=data.config) | auto.pack_history(rows, device)


class ValueDataset:
    SCALARS = dict(refs=np.int32, cursors=np.int32, labels=np.float32,
                   kinds=np.uint8, hp_targets=np.float32, turn_targets=np.float32)

    def __init__(self, config, future_horizon=0):
        self.future_horizon = future_horizon
        if future_horizon:
            self.future_targets = array("f")
            self.future_mask = array("f")
        self.config = config
        self.vocab_lut = None
        fields = {k: v for k, v in auto.state_fields(config, False).items() if not k.startswith("act_")}
        self.states = PackedRows(fields | {"dense": (np.float32, (config.dense_dim,))})
        self.histories = PackedRows(auto.EVENT_FIELDS)
        self.refs = array("i")
        self.cursors = array("i")
        self.labels = array("f")
        self.kinds = array("B")
        self.hp_targets = array("f")
        self.turn_targets = array("f")
        self.seeds = set()

    def add_game(self, game, vocab, *, include_sot):
        config = self.config
        global_ids, eot_ids = auto.eot_mask_tag_ids(vocab, config)
        history_refs = {}
        self.seeds.add(int(game["Seed"]))
        for kind, key in ((EOT, "EotSamples"), (TURN0, "Turn0Samples"), (SOT, "Steps")):
            if kind == SOT and not include_sot:
                continue
            samples = game.get(key, ()) or ()
            if self.future_horizon and kind == EOT:
                targets = future_eot_targets(samples, self.future_horizon)
            for i, sample in enumerate(samples):
                if kind == SOT and turn_step(sample) != 0:
                    continue
                seat = sample["Seat"]
                if seat not in (1, 2):
                    raise ValueError(f"Invalid sample seat in seed {game['Seed']}: {seat}")
                events = game[f"EventsSeat{seat}"]
                cursor = sample.get("EventCursor", 0)
                if not 0 <= cursor <= len(events):
                    raise ValueError(f"Invalid EventCursor in seed {game['Seed']}, seat {seat}")
                if seat not in history_refs:
                    history_refs[seat] = len(self.histories)
                    self.histories.append(auto.encode_events(events, vocab))
                row = auto.encode_state(sample, vocab, actions=False, config=config)
                if kind == EOT:
                    row = auto.mask_eot_dead_features_row(row, version=config.eot_mask_version,
                                                         strip_ids=eot_ids, global_strip_ids=global_ids)
                else:
                    row = auto.strip_global_dead_tags_row(row, global_ids, version=config.eot_mask_version)
                self.states.append(row)
                self.refs.append(history_refs[seat])
                self.cursors.append(cursor)
                winner = game["Winner"]
                self.labels.append(1.0 if winner == seat else 0.0 if winner == 3 - seat else 0.5)
                self.kinds.append(kind)
                if self.future_horizon:
                    self.future_targets.extend(targets[i] if kind == EOT else (0.,) * 4)
                    self.future_mask.append(float(kind == EOT))
                self.hp_targets.append((sample.get("OwnHp", 30) - sample.get("OppHp", 30)) / 30.0)
                turn = sample["State"].get("Turn", 0)
                self.turn_targets.append(math.log1p(max(0, game.get("Turns", turn) - turn)) / 3.0)

    def finish(self):
        self.states.finish()
        self.histories.finish()
        self.bind_targets()
        if self.future_horizon:
            self.future_targets = np.asarray(self.future_targets, dtype=np.float32).reshape(-1, 4)
            self.future_mask = np.asarray(self.future_mask, dtype=np.float32)

    def bind_targets(self):
        self.y = np.asarray(self.labels, dtype=np.float32)
        self.kind = np.asarray(self.kinds, dtype=np.uint8)
        self.hp = np.asarray(self.hp_targets, dtype=np.float32)
        self.turns = np.asarray(self.turn_targets, dtype=np.float32)

    def __len__(self):
        return len(self.labels)

    def row(self, i, config=None):
        config = config or self.config
        row = self.states[i]
        row["dense"] = row["dense"][0]
        end = self.cursors[i]
        start = max(0, end - config.max_events)
        row.update({key: values[start:end] for key, values in self.histories[self.refs[i]].items()})
        if self.vocab_lut is not None:
            for key in CARD_FIELDS:
                if key in row:
                    row[key] = self.vocab_lut[row[key]]
        return auto.normalize_comp_roles_row(row, config.comp_role_vocab)

    def batch(self, indices, device):
        return _dataset_batch(self, indices, device)

    def counts(self):
        return {name: int((self.kind == kind).sum()) for kind, name in enumerate(KINDS)}

    @property
    def nbytes(self):
        extra = self.future_targets.nbytes + self.future_mask.nbytes if self.future_horizon else 0
        return extra + self.states.nbytes + self.histories.nbytes + sum(
            np.asarray(getattr(self, key)).nbytes for key in self.SCALARS)

    def save(self, directory, prefix):
        self.states.save(directory, f"{prefix}_states")
        self.histories.save(directory, f"{prefix}_histories")
        for key, dtype in self.SCALARS.items():
            np.save(directory / f"{prefix}_{key}.npy", np.asarray(getattr(self, key), dtype=dtype),
                    allow_pickle=False)
        if self.future_horizon:
            np.save(directory / f"{prefix}_future_targets.npy", self.future_targets, allow_pickle=False)
            np.save(directory / f"{prefix}_future_mask.npy", self.future_mask, allow_pickle=False)

    @classmethod
    def load(cls, directory, prefix, config, seeds, future_horizon=0):
        data = cls(config, future_horizon)
        data.states.load(directory, f"{prefix}_states")
        data.histories.load(directory, f"{prefix}_histories")
        for key, dtype in cls.SCALARS.items():
            values = cache_array(directory, f"{prefix}_{key}")
            if values.dtype != dtype or values.shape != (len(data.states),):
                raise ValueError(f"Invalid cache column: {prefix}_{key}")
            setattr(data, key, values)
        if future_horizon:
            for key, shape in (("future_targets", (len(data), 4)), ("future_mask", (len(data),))):
                values = cache_array(directory, f"{prefix}_{key}")
                if values.dtype != np.float32 or values.shape != shape:
                    raise ValueError(f"Invalid cache column: {prefix}_{key}")
                setattr(data, key, values)
        data.seeds = set(seeds)
        data.bind_targets()
        return data


def parse_datasets(a, config, paths, *, fixed_vocab=None, fixed_semantic=None, train_only=False):
    forbidden = seed_ranges(a.forbid_seeds)
    if fixed_vocab is None:
        vocab, semantic = auto.load_semantic(a.embeddings)
    else:
        vocab, semantic = dict(fixed_vocab), fixed_semantic
    if semantic.shape[1] != config.sem_dim:
        raise ValueError("Semantic embedding width must match AutoConfig.sem_dim")
    if "" in vocab:
        raise ValueError("Semantic vocabulary must reserve the empty ID for implicit padding")

    def extend_vocab(ids):
        if fixed_vocab is not None:
            return
        for card in sorted({card for card in ids if card not in vocab}):
            vocab[card] = len(vocab) + 1

    extend_vocab(("UNKNOWN", "UNK", "HIDDEN", "?", *auto.GLOBAL_DEAD_COUNTER_TAGS_V3, *auto.EOT_DEAD_TURN_TAGS))
    horizon = a.future_aux_horizon if not train_only and a.future_aux_weight > 0 else 0
    train, val = ValueDataset(config, horizon), ValueDataset(config, horizon)
    seen, val_offsets = set(), defaultdict(list)
    counts = dict(games=0, duplicates=0, forbidden=0, train_games=0, val_games=0)
    for path in paths:
        with path.open("rb") as stream:
            while not a.max_games or counts["games"] < a.max_games:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                game = json.loads(line)
                seed = int(game["Seed"])
                if any(lo <= seed <= hi for lo, hi in forbidden):
                    counts["forbidden"] += 1
                    continue
                identity = seed, game["Seat"], game["Primary"], game["Opponent"]
                if identity in seen:
                    counts["duplicates"] += 1
                    continue
                seen.add(identity)
                counts["games"] += 1
                if seed % 20 == 0:
                    # Defer validation encoding until the training-only vocabulary is complete.
                    val_offsets[path].append(offset)
                    counts["val_games"] += 1
                else:
                    extend_vocab(card_ids(game))
                    train.add_game(game, vocab, include_sot=a.sot_weight > 0)
                    counts["train_games"] += 1
        if a.max_games and counts["games"] >= a.max_games:
            break
    train.finish()
    if train_only:
        return train
    for path, offsets in val_offsets.items():
        with path.open("rb") as stream:
            for offset in offsets:
                stream.seek(offset)
                val.add_game(json.loads(stream.readline()), vocab, include_sot=a.sot_weight > 0)
    assert not train.seeds & val.seeds, "Training and validation seeds overlap"
    val.finish()
    if not a.init_ckpt and (not train.counts()["eot"] or not val.counts()["eot"]):
        raise ValueError("Both seed splits must contain EOT samples")
    vectors = np.zeros((len(vocab) + 1, config.sem_dim), dtype=np.float32)
    vectors[:len(semantic)] = semantic
    meta = dict(counts, inputs=list(map(str, paths)), forbid_seeds=a.forbid_seeds,
                train_seeds=sorted(train.seeds), val_seeds=sorted(val.seeds),
                train_rows=train.counts(), val_rows=val.counts(), data_bytes=train.nbytes + val.nbytes,
                embeddings=str(a.embeddings.resolve()), initialization=INITIALIZATION)
    print(json.dumps({k: v for k, v in meta.items() if not k.endswith("_seeds")}), flush=True)
    return train, val, vocab, vectors, meta


def file_stamp(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def cache_manifest(a, config, inputs, embedding_stamp):
    return dict(cache_version=CACHE_VERSION, inputs=inputs, forbid_seeds=a.forbid_seeds,
                embeddings=str(a.embeddings.resolve()), embedding_stamp=embedding_stamp,
                sot_included=a.sot_weight > 0,
                max_games=a.max_games, eot_mask_version=config.eot_mask_version,
                arch_version=config.arch_version, mask_eot_dead_features=config.mask_eot_dead_features,
                sem_dim=config.sem_dim, dense_dim=config.dense_dim, tok_attr_dim=config.tok_attr_dim,
                max_comp=config.max_comp,
                **({"future_aux_horizon": a.future_aux_horizon} if a.future_aux_weight > 0 else {}),
                **({"comp_role_vocab": config.comp_role_vocab} if config.comp_role_vocab != 8 else {}))


def load_datasets(a, config=DEFAULT_CONFIG, *, fixed_vocab=None, fixed_semantic=None):
    explicit_inputs = bool(a.jsonl_dirs or a.jsonl_files)
    paths = jsonl_paths(a) if explicit_inputs else []
    if not a.cache_dir:
        return parse_datasets(a, config, paths, fixed_vocab=fixed_vocab, fixed_semantic=fixed_semantic)

    manifest_path = a.cache_dir / "meta.json"
    saved = {}
    try:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if explicit_inputs:
        inputs = [file_stamp(path) for path in paths]
    else:
        inputs = saved.get("manifest", {}).get("inputs", [])
        paths = [Path(item["path"]) for item in inputs]
        # Cache-only use can be offline, but detect changes to sources still on disk.
        inputs = [file_stamp(path) if path.is_file() else item for path, item in zip(paths, inputs)]
    if a.embeddings.is_file():
        embedding_stamp = file_stamp(a.embeddings)
    elif not explicit_inputs and saved.get("manifest", {}).get("embeddings") == str(a.embeddings.resolve()):
        embedding_stamp = saved["manifest"].get("embedding_stamp")
    else:
        embedding_stamp = None
    manifest = cache_manifest(a, config, inputs, embedding_stamp)
    if saved.get("manifest") == manifest:
        try:
            directory = a.cache_dir / saved["generation"]
            vocab, meta = saved["vocab"], saved["meta"]
            semantic = cache_array(directory, "semantic")
            if semantic.shape != (len(vocab) + 1, config.sem_dim) or semantic.dtype != np.float32:
                raise ValueError("Invalid cached semantic embeddings")
            horizon = manifest.get("future_aux_horizon", 0)
            train = ValueDataset.load(directory, "train", config, meta["train_seeds"], horizon)
            val = ValueDataset.load(directory, "val", config, meta["val_seeds"], horizon)
            if train.seeds & val.seeds:
                raise ValueError("Cached training and validation seeds overlap")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Cache invalid: {exc}", flush=True)
        else:
            if fixed_vocab is not None and fixed_vocab != vocab:
                if not a.allow_bc_init:
                    raise ValueError("Checkpoint vocabulary does not match cached dataset vocabulary")
                # Translate cached card IDs without writing to the read-only mmap columns.
                lut = np.zeros(len(vocab) + 1, dtype=np.int32)
                for card, old_id in vocab.items():
                    lut[old_id] = fixed_vocab.get(card, 0)
                train.vocab_lut = val.vocab_lut = lut
                print(f"Cache hit (vocabulary remapped): {a.cache_dir}", flush=True)
                return train, val, fixed_vocab, fixed_semantic, meta
            if fixed_vocab is not None or not saved.get("fixed_vocab", False):
                print(f"Cache hit: {a.cache_dir}", flush=True)
                # The semantic buffer is small and torch expects writable numpy storage.
                return train, val, vocab, np.array(semantic), meta
    if not paths or not all(path.is_file() for path in paths):
        raise ValueError("No valid cache and source JSONLs are unavailable; supply --jsonl-dirs or --jsonl-files")
    result = parse_datasets(a, config, paths, fixed_vocab=fixed_vocab, fixed_semantic=fixed_semantic)
    train, val, vocab, semantic, meta = result
    # Publish an immutable generation only after every array has been written.
    generation = f"data-{uuid4().hex}"
    directory = a.cache_dir / generation
    directory.mkdir(parents=True)
    train.save(directory, "train")
    val.save(directory, "val")
    np.save(directory / "semantic.npy", semantic, allow_pickle=False)
    tmp = a.cache_dir / f"{generation}.json.tmp"
    tmp.write_text(json.dumps(dict(manifest=manifest, generation=generation, vocab=vocab, meta=meta,
                                   fixed_vocab=fixed_vocab is not None)), encoding="utf-8")
    tmp.replace(manifest_path)
    print(f"Cache built: {a.cache_dir}", flush=True)
    return result


def check_checkpoint_path(path):
    for candidate in (str(path), str(path.resolve())):
        if any(marker in candidate.lower() for marker in ("r5-3722", "r5_3722", "r2-train")):
            raise ValueError("Forbidden checkpoint path (r5-3722, r5_3722 or r2-train)")


def load_initial_checkpoint(path, *, allow_bc_init=False):
    check_checkpoint_path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint.get("autonet_value_meta")
    if not isinstance(meta, dict) or meta.get("initialization") != INITIALIZATION:
        if not allow_bc_init:
            raise ValueError("--init-ckpt requires our own autonet_value_meta initialization")
        summary = path.parent / "bc-summary.json"
        if "iteration" in checkpoint or not summary.is_file():
            raise ValueError("--allow-bc-init requires a BC checkpoint with bc-summary.json and no iteration")
        checkpoint["autonet_value_meta"] = dict(initialization=INITIALIZATION, bc_init=True,
                                                bc_summary=str(summary.resolve()))
    settings = checkpoint.get("config", {})
    if (settings.get("arch_version") not in (3, 4) or settings.get("mask_eot_dead_features") is not True
            or settings.get("eot_mask_version") != 3):
        raise ValueError("--init-ckpt requires architecture v3 or v4 and EOT mask version 3")
    config = auto.model_config(settings)
    vocab = checkpoint.get("vocab")
    if not isinstance(vocab, dict) or "" in vocab or sorted(vocab.values()) != list(range(1, len(vocab) + 1)):
        raise ValueError("Invalid --init-ckpt vocabulary")
    semantic = checkpoint.get("state_dict", {}).get("sem_emb")
    if not isinstance(semantic, torch.Tensor) or semantic.shape != (len(vocab) + 1, config.sem_dim):
        raise ValueError("--init-ckpt semantic embeddings do not match vocabulary/config")
    return checkpoint, config, vocab, semantic.numpy()


class MWPairDataset:
    """Two consecutive state/history rows per pair, sharing the training vocabulary."""

    def __init__(self, config):
        self.config = config
        fields = {k: v for k, v in auto.state_fields(config, False).items() if not k.startswith("act_")}
        self.rows = PackedRows(fields | {"dense": (np.float32, (config.dense_dim,))} | auto.EVENT_FIELDS)
        self.probabilities = array("f")
        self.weights = array("f")
        self.seeds = set()

    def add_pair(self, pair, vocab, global_ids, eot_ids, sample_weight=1.):
        for side in ("A", "B"):
            row = auto.encode_state({"State": pair[f"EotState{side}"]}, vocab, actions=False, config=self.config)
            row = auto.mask_eot_dead_features_row(row, version=self.config.eot_mask_version,
                                                 strip_ids=eot_ids, global_strip_ids=global_ids)
            row.update(auto.encode_events(pair[f"EotEvents{side}"][-self.config.max_events:], vocab))
            self.rows.append(row)
        self.probabilities.extend((pair["MeanWinA"], pair["MeanWinB"]))
        self.weights.append(sample_weight)
        self.seeds.add(int(pair["Seed"]))

    def finish(self):
        self.rows.finish()
        self.p = np.frombuffer(self.probabilities, dtype=np.float32).reshape(-1, 2)
        self.sample_weight = np.frombuffer(self.weights, dtype=np.float32)

    def batch_targets(self, indices, device):
        pa, pb = torch.from_numpy(self.p[indices]).to(device).unbind(-1)
        return pa, pb, torch.from_numpy(self.sample_weight[indices]).to(device)

    def __len__(self):
        return len(self.probabilities) // 2

    def row(self, i, config=None):
        config = config or self.config
        row = self.rows[i]
        row["dense"] = row["dense"][0]
        if config.max_events < self.config.max_events:
            for key in auto.EVENT_FIELDS:
                row[key] = row[key][-config.max_events:]
        return auto.normalize_comp_roles_row(row, config.comp_role_vocab)

    def batch(self, indices, device):
        return _dataset_batch(self, indices, device)


def blend_mw_hindsight_targets(pair, blend):
    """Blend finite T+2/T+3 hindsight means into the terminal MW target."""
    pa, pb = float(pair["MeanWinA"]), float(pair["MeanWinB"])
    if blend <= 0:
        return pa, pb, False
    horizons = []
    for suffix in ("2", "3"):
        values = (pair.get(f"MeanHindsight{suffix}A"), pair.get(f"MeanHindsight{suffix}B"))
        if all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in values):
            horizons.append(tuple(map(float, values)))
    if not horizons:
        return pa, pb, False
    ha = sum(v[0] for v in horizons) / len(horizons)
    hb = sum(v[1] for v in horizons) / len(horizons)
    return (1 - blend) * pa + blend * ha, (1 - blend) * pb + blend * hb, True


def load_mw_pairs(paths, vocab, config, forbid_seeds, *, excluded_seeds=(), weights=None,
                  hindsight_blend=0.0):
    data = MWPairDataset(config)
    excluded_seeds = set(excluded_seeds)
    forbidden = seed_ranges(forbid_seeds)
    global_ids, eot_ids = auto.eot_mask_tag_ids(vocab, config)
    blended = terminal_only = 0
    for path, weight in sorted(mw_path_weights(paths, weights).items()):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                pair = json.loads(line)
                seed = int(pair["Seed"])
                if seed in excluded_seeds or any(lo <= seed <= hi for lo, hi in forbidden):
                    continue
                pa, pb, used_hindsight = blend_mw_hindsight_targets(pair, hindsight_blend)
                if used_hindsight:
                    blended += 1
                elif hindsight_blend > 0:
                    terminal_only += 1
                if pair["ValidWorlds"] < 1 or not all(math.isfinite(p) for p in (pa, pb)):
                    continue
                if not (0 <= pa <= 1 and 0 <= pb <= 1):
                    raise ValueError(f"Invalid MW win probabilities in seed {seed}")
                if used_hindsight:
                    pair = dict(pair, MeanWinA=pa, MeanWinB=pb)
                data.add_pair(pair, vocab, global_ids, eot_ids, weight)
    data.finish()
    if paths and not len(data):
        raise ValueError("No valid MW pairs remain after filtering seeds and targets")
    assert not data.seeds & excluded_seeds, "MW training and validation seeds overlap"
    data.hindsight_blended_pairs = blended
    data.hindsight_terminal_only_pairs = terminal_only
    return data


def compute_td_lambda_targets(teacher_probs, labels, kinds, refs, cursors, td_lambda, td_horizon):
    """Apply finite-horizon TD(lambda) only to chronologically grouped EOT rows."""
    probs = np.asarray(teacher_probs, dtype=np.float32)
    out = probs.copy()
    labels = np.asarray(labels, dtype=np.float32)
    kinds = np.asarray(kinds)
    refs = np.asarray(refs)
    cursors = np.asarray(cursors)
    if not (0 <= td_lambda <= 1) or td_horizon < 1:
        raise ValueError("Invalid TD(lambda) parameters")
    groups = defaultdict(list)
    for i in np.flatnonzero(kinds == EOT):
        groups[int(refs[i])].append(int(i))
    for indices in groups.values():
        indices.sort(key=lambda i: (int(cursors[i]), i))
        for k, idx in enumerate(indices):
            z = float(labels[idx])
            total = 0.0
            for h in range(1, td_horizon + 1):
                m = k + h
                total += (td_lambda ** (h - 1)) * (float(probs[indices[m]]) if m < len(indices) else z)
            out[idx] = np.float32(np.clip((1 - td_lambda) * total + (td_lambda ** td_horizon) * z, 0., 1.))
    return out.astype(np.float32, copy=False)


def _needs_encoding(src, config, pairs):
    return (src.eot_mask_version != config.eot_mask_version
            or src.mask_eot_dead_features != config.mask_eot_dead_features
            or src.comp_role_vocab < config.comp_role_vocab
            or (pairs and src.max_events < config.max_events))


def _source_stamps(paths):
    try:
        return [file_stamp(path) for path in paths]
    except OSError:
        # Let the original loader validate missing or inaccessible sources.
        return None


def teacher_dataset(data, config, vocab, semantic, meta, a, *, reuse=None):
    # Masking and role folding at ingestion are irreversible. Re-encode only
    # when the packed student columns have discarded inputs this teacher needs.
    src = data.config
    pairs = isinstance(data, MWPairDataset)
    if _needs_encoding(src, config, pairs):
        paths = a.mw_train_pairs if pairs else [Path(p) for p in meta["inputs"]]
        other = None
        if reuse is not None:
            stamps = _source_stamps(paths)
            previous, other = reuse.pop(pairs, (None, None))
            if stamps is None or stamps != previous or _needs_encoding(other.config, config, pairs):
                other = None
        if other is None and pairs:
            other = load_mw_pairs(a.mw_train_pairs, vocab, config, a.forbid_seeds,
                                  weights=a.mw_train_weights, excluded_seeds=meta["excluded"],
                                  hindsight_blend=getattr(a, "mw_hindsight_blend", 0.0))
        elif other is None:
            if not all(p.is_file() for p in paths):
                raise ValueError("Teacher mask/roles require original training JSONLs to re-encode cached rows")
            encoding = replace(src, comp_role_vocab=config.comp_role_vocab,
                               eot_mask_version=config.eot_mask_version,
                               mask_eot_dead_features=config.mask_eot_dead_features)
            other = parse_datasets(a, encoding, paths, fixed_vocab=vocab, fixed_semantic=semantic, train_only=True)
        if len(other) != len(data) or other.seeds != data.seeds:
            raise ValueError("Training data changed during teacher encoding")
        if reuse is not None and stamps is not None and stamps == _source_stamps(paths):
            reuse[pairs] = stamps, other
        data = other
    return data


@torch.inference_mode()
def precompute_teachers(a, vocab, train, mw_train, device, semantic, meta):
    anchor = torch.zeros(len(train), dtype=torch.float64, device="cpu") if train is not None else None
    pairs = torch.zeros((len(mw_train), 2), dtype=torch.float64, device="cpu") if a.mw_distill_weight else None
    # One extra packed encoding per source, never a checkpoint or a batch.
    reuse = {}
    for path, weight in zip(a.teacher_ckpts, a.teacher_weights):
        check_checkpoint_path(path)
        teacher, target_vocab = auto.load_checkpoint(path, device)
        teacher.eval()
        cfg = teacher.config
        if cfg.arch_version not in (3, 4):
            raise ValueError("Value teachers require AutoStone architecture v3")
        lut = np.zeros(len(vocab) + 1, dtype=np.int32)
        for card, idx in vocab.items():
            lut[idx] = target_vocab.get(card, 0)

        def accumulate(data, total, size):
            data = teacher_dataset(data, cfg, vocab, semantic, meta, a, reuse=reuse)
            remap = lut[data.vocab_lut] if isinstance(data, ValueDataset) and data.vocab_lut is not None else lut
            flat = total.view(-1)
            for start in range(0, flat.numel(), size):
                dest = flat[start:start + size]
                batch = _packed_batch(data, np.arange(start, start + len(dest)), device, cfg, remap)
                logits = teacher(batch, return_aux=False)["value_logit"]
                dest.add_(logits.reshape(-1).to(device="cpu", dtype=torch.float64), alpha=weight)

        try:
            if anchor is not None:
                accumulate(train, anchor, a.batch_size)
            if pairs is not None:
                accumulate(mw_train, pairs, 2 * a.mw_batch_size)
        finally:
            del teacher
            torch.cuda.empty_cache()
    return tuple(t.div_(a.distill_temp).sigmoid_().float().numpy() if t is not None else None
                 for t in (anchor, pairs))


def multiworld_loss(va, vb, pa, pb, a, sample_weight=None):
    target = pa - pb
    soft = (F.binary_cross_entropy_with_logits(va, pa, reduction="none") +
            F.binary_cross_entropy_with_logits(vb, pb, reduction="none")) / 2
    huber = F.smooth_l1_loss(va.sigmoid() - vb.sigmoid(), target, reduction="none")
    logit_bce = F.binary_cross_entropy_with_logits((va - vb) / a.mw_logit_temp,
                                                  .5 + .5 * target, reduction="none")
    w = target.abs().clamp_min(.02).pow(a.mw_delta_power)
    if sample_weight is not None:
        w = w * sample_weight
    losses = a.mw_soft_weight * soft + a.mw_huber_weight * huber + a.mw_logit_bce_weight * logit_bce
    return (losses * w).sum() / w.sum().clamp_min(1e-12)


def multiworld_metrics(va, vb, pa, pb):
    pred = va.sigmoid() - vb.sigmoid()
    target = pa - pb
    direction = (va - vb).sign()
    decisive = target.abs() >= .05
    correct = torch.where(direction == 0, .5, (direction == target.sign()).float())
    centered_pred, centered_target = pred - pred.mean(), target - target.mean()
    denom = centered_pred.norm() * centered_target.norm()
    return dict(mw_pair_mse=float((pred - target).square().mean()),
                mw_pearson_r=float((centered_pred * centered_target).sum() / denom) if denom > 0 else None,
                mw_sign_acc=float(correct[decisive].mean()) if decisive.any() else None,
                mw_choice_regret_pp=float(50 * (target.abs() - direction * target).mean()),
                mw_n_pairs=len(target))


@torch.inference_mode()
def evaluate_mw(model, data, device, a):
    model.eval()
    logits = []
    for start in range(0, len(data), a.mw_batch_size):
        ix = np.arange(start, min(start + a.mw_batch_size, len(data)))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
            output = model(data.batch(ix, device), return_aux=False)
        logits.append(output["value_logit"].float().cpu().reshape(-1, 2))
    va, vb = torch.cat(logits).unbind(-1)
    pa, pb = torch.from_numpy(data.p).unbind(-1)
    return multiworld_metrics(va, vb, pa, pb)


def optimizer_groups(model, wd, head_wd, *, lr=None, card_delta_lr_mult=1., card_delta_wd=None):
    standard, head = [], []
    delta = auto.card_delta_group(model, lr=lr, wd=wd, lr_mult=card_delta_lr_mult, card_wd=card_delta_wd)
    for name, param in model.named_parameters():
        if param.requires_grad and not (delta is not None and name == "card_delta.weight"):
            (head if name.startswith(("value_head.", "card_delta.")) else standard).append(param)
    groups = [dict(params=standard, weight_decay=wd), dict(params=head, weight_decay=head_wd)]
    return groups + [delta] if delta is not None else groups


def lr_schedule(optimizer, a, total_steps):
    warmup = int(total_steps * a.warmup_frac)
    minimum = a.min_lr / a.lr

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / (total_steps - warmup))
        return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def anchor_loss(model, data, ix, device, a, row_weights, mean_weight, teacher_probs=None, future_head=None):
    w = torch.from_numpy(row_weights).to(device)
    y = torch.from_numpy(data.y[ix]).to(device)
    if teacher_probs is not None:
        y = torch.lerp(y, torch.from_numpy(teacher_probs[ix]).to(device), a.distill_weight)
    output = model(data.batch(ix, device), return_aux=a.aux_weight > 0, return_rep=future_head is not None)
    bce = (F.binary_cross_entropy_with_logits(output["value_logit"], y, reduction="none") * w).sum()
    loss = bce
    if a.aux_weight > 0:
        hp = torch.from_numpy(data.hp[ix]).to(device)
        turns = torch.from_numpy(data.turns[ix]).to(device)
        aux = (F.smooth_l1_loss(output["aux_hp_diff"], hp, reduction="none") +
               F.smooth_l1_loss(output["aux_turns_left"], turns, reduction="none"))
        loss = loss + a.aux_weight * (aux * w).sum()
    if future_head is not None:
        targets = torch.from_numpy(data.future_targets[ix]).to(device)
        mask = torch.from_numpy(data.future_mask[ix]).to(device)
        pred = future_head(output["state_rep"].float())
        future = F.smooth_l1_loss(pred, targets, reduction="none").mean(dim=-1)
        loss = loss + a.future_aux_weight * (future * mask * w).sum()
    # Normalize globally so homogeneous batches cannot cancel kind weights.
    return loss / (len(ix) * mean_weight), bce.detach()


@torch.no_grad()
def set_dense_stats(model, train):
    dense = train.states.arrays["dense"]
    total = np.zeros(model.config.dense_dim, dtype=np.float64)
    squares = np.zeros_like(total)
    count = 0
    for start in range(0, len(train), 8192):
        end = start + 8192
        values = dense[start:end].astype(np.float64)
        total += values.sum(0)
        squares += np.square(values).sum(0)
        count += len(values)
    mean = total / count
    std = np.sqrt(np.maximum(0, squares / count - mean ** 2))
    model.dense_mean.copy_(torch.from_numpy(mean))
    model.dense_std.copy_(torch.from_numpy(np.where(std < 0.05, 1, std)))


def batch_indices(data, indices, size, rng=None):
    if rng is not None:
        indices = rng.permutation(indices)
        offsets = np.asarray(data.states.offsets["tok_ids"])
        cursors = np.asarray(data.cursors)
        # Length-sort only within shuffled windows to reduce padding without a fixed curriculum.
        for start in range(0, len(indices), size * 8):
            group = indices[start:start + size * 8]
            length = offsets[group + 1] - offsets[group] + np.minimum(cursors[group], data.config.max_events)
            group = group[np.argsort(length, kind="stable")]
            chunks = [group[i:i + size] for i in range(0, len(group), size)]
            for j in rng.permutation(len(chunks)):
                yield chunks[j]
    else:
        for start in range(0, len(indices), size):
            yield indices[start:start + size]


@torch.inference_mode()
def evaluate(model, data, device, a):
    model.eval()
    record = {}
    for kind, name in ((EOT, "eot"), (TURN0, "turn0")):
        indices = np.flatnonzero(data.kind == kind)
        logits = []
        for ix in batch_indices(data, indices, a.batch_size):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
                output = model(data.batch(ix, device), return_aux=False)
            logits.extend(output["value_logit"].cpu().tolist())
        y = data.y[indices]
        if logits:
            scores = torch.tensor(logits, dtype=torch.float32)
            record[f"{name}_bce"] = float(F.binary_cross_entropy_with_logits(scores, torch.from_numpy(y)))
            record[f"{name}_auc"] = auto.binary_auc(y, logits)
        else:
            record.update({f"{name}_bce": None, f"{name}_auc": None})
    return record


def main(argv=None, *, config=DEFAULT_CONFIG):
    a = parse_args(argv)
    torch.set_num_threads(a.cpu_threads)
    checkpoint = None
    vocab = semantic = None
    if a.init_ckpt:
        checkpoint, config, vocab, semantic = load_initial_checkpoint(a.init_ckpt, allow_bc_init=a.allow_bc_init)
        if a.value_dropout is not None and a.value_dropout != config.value_dropout:
            raise ValueError("--value-dropout cannot change the configuration of --init-ckpt")
    else:
        if a.config:
            settings = json.loads(a.config.read_text(encoding="utf-8-sig"))
            if not isinstance(settings, dict):
                raise ValueError("--config must contain an AutoConfig JSON object")
            config = auto.model_config(vars(DEFAULT_CONFIG) | settings)
            if config.arch_version not in (3, 4):
                raise ValueError("--config requires AutoStone architecture v3")
        if a.value_dropout is not None:
            config = replace(config, value_dropout=a.value_dropout)
    train = val = None
    meta = {}
    if a.jsonl_dirs or a.jsonl_files or a.cache_dir:
        train, val, vocab, semantic, meta = load_datasets(
            a, config, fixed_vocab=vocab, fixed_semantic=semantic)
    if a.prepare_only:
        return []

    mw_val = load_mw_pairs(a.mw_val_pairs, vocab, config, a.forbid_seeds) if a.mw_val_pairs else None
    excluded = (val.seeds if val is not None else set()) | (mw_val.seeds if mw_val is not None else set())
    if checkpoint is not None:
        excluded.update(checkpoint["autonet_value_meta"].get("val_seeds", ()))
    mw_train = (load_mw_pairs(a.mw_train_pairs, vocab, config, a.forbid_seeds, excluded_seeds=excluded,
                              weights=a.mw_train_weights, hindsight_blend=a.mw_hindsight_blend)
                if a.mw_train_pairs else None)
    if mw_train is not None:
        assert not mw_train.seeds & excluded, "MW training and validation seeds overlap"
        if a.mw_hindsight_blend > 0:
            print(json.dumps(dict(mw_hindsight_blend=a.mw_hindsight_blend,
                                  mw_hindsight_blended_pairs=mw_train.hindsight_blended_pairs,
                                  mw_terminal_only_pairs=mw_train.hindsight_terminal_only_pairs)), flush=True)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    if checkpoint is None:
        # Only public semantic embeddings seed a fresh Stage-1 network.
        model = auto.AutoStoneNet(len(vocab) + 1, config, semantic=semantic)
        set_dense_stats(model, train)
    else:
        model = auto.AutoStoneNet(len(vocab) + 1, config)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.unknown_card_id_start = checkpoint.get("unknown_card_id_start")
    def validation():
        record = evaluate(model, val, device, a) if val is not None and len(val) else {}
        if mw_val is not None:
            record.update(evaluate_mw(model, mw_val, device, a))
        return record

    if a.mw_eval_only:
        model.to(device)
        record = dict(epoch=0, **validation())
        line = json.dumps(record, allow_nan=False)
        if a.out_dir:
            a.out_dir.mkdir(parents=True, exist_ok=True)
            (a.out_dir / "metrics.jsonl").write_text(line + "\n", encoding="utf-8")
        print(line, flush=True)
        return [record]

    weights = np.asarray([1.0, a.turn0_weight, a.sot_weight], dtype=np.float32)
    active = np.array([], dtype=np.int64)
    row_weight_table = weights[train.kind] if train is not None else None
    if train is not None:
        mask = row_weight_table > 0
        if mw_train is not None:
            mask &= train.kind != SOT
        active = np.flatnonzero(mask)
    use_anchor = mw_train is None or a.mw_anchor_weight > 0
    if use_anchor and not len(active):
        raise ValueError("Training requires global anchor rows (or --mw-anchor-weight 0 for MW-only training)")
    progress_meta = {}
    if a.progress_sample_weight > 1:
        rows = pairs = 0
        if train is not None:
            progress = progress_rows(train.states, vocab, train.vocab_lut)
            row_weight_table[progress] *= a.progress_sample_weight
            rows = int(progress[active].sum()) if use_anchor else 0
        if mw_train is not None:
            pair_mask = progress_divergent_pairs(mw_train.rows, vocab)
            mw_train.sample_weight = mw_train.sample_weight.copy()
            mw_train.sample_weight[pair_mask] *= a.progress_sample_weight
            pairs = int(pair_mask.sum())
        progress_meta = dict(progress_sample_weight=a.progress_sample_weight,
                             progress_active_rows=rows, progress_active_pairs=pairs)
        print(json.dumps(progress_meta), flush=True)
    mean_weight = float(row_weight_table[active].mean()) if len(active) else 1.0
    teacher_probs = None
    td_applied = False
    if a.teacher_ckpts:
        with torch.random.fork_rng(devices=[]):
            teacher_probs, mw_probs = precompute_teachers(
                a, vocab, train if use_anchor else None, mw_train, device, semantic, dict(meta, excluded=excluded))
        if a.td_lambda > 0 and teacher_probs is not None and train is not None:
            td_applied = True
            before = teacher_probs.copy()
            teacher_probs = compute_td_lambda_targets(teacher_probs, train.y, train.kind,
                                                      train.refs, train.cursors, a.td_lambda, a.td_horizon)
            eot = np.flatnonzero(train.kind == EOT)
            trajectories = len({int(train.refs[i]) for i in eot})
            print(json.dumps(dict(td_lambda=a.td_lambda, td_horizon=a.td_horizon,
                                  td_eot_trajectories=trajectories, td_eot_rows=len(eot),
                                  td_mean_abs_shift=float(np.abs(teacher_probs[eot] - before[eot]).mean()) if len(eot) else 0.)), flush=True)
        if mw_probs is not None:
            mw_train.p = (1. - a.mw_distill_weight) * mw_train.p + a.mw_distill_weight * mw_probs
            del mw_probs
    model.to(device)
    groups = optimizer_groups(model, a.wd, a.head_wd, lr=a.lr, card_delta_lr_mult=a.card_delta_lr_mult,
                              card_delta_wd=a.card_delta_wd)
    # Keep this head outside the inference model and its checkpoint state_dict.
    future_head = None
    if a.future_aux_weight > 0 and use_anchor:
        d = config.d_model
        future_head = torch.nn.Sequential(torch.nn.LayerNorm(2 * d), torch.nn.Linear(2 * d, d // 2),
                                          torch.nn.GELU(), torch.nn.Linear(d // 2, 4)).to(device)
        groups.append(dict(params=list(future_head.parameters()), weight_decay=a.head_wd))
    clip_params = list(model.parameters())
    if future_head is not None:
        clip_params.extend(future_head.parameters())
    optimizer = torch.optim.AdamW(groups, lr=a.lr, fused=device.type == "cuda")
    steps = (math.ceil(len(mw_train) / a.mw_batch_size) if mw_train is not None
             else math.ceil(len(active) / a.batch_size))
    schedule = lr_schedule(optimizer, a, a.epochs * steps)
    full_meta = dict(checkpoint["autonet_value_meta"] if checkpoint is not None else {})
    for key in (*DISTILL_FIELDS, "td_lambda", "td_horizon", "progress_sample_weight", "progress_active_rows", "progress_active_pairs",
                "future_aux_weight", "future_aux_horizon"):
        full_meta.pop(key, None)
    if a.teacher_ckpts:
        full_meta.update({key: getattr(a, key) for key in DISTILL_FIELDS})
        full_meta["teacher_ckpts"] = [str(path.resolve()) for path in a.teacher_ckpts]
    full_meta.update(meta, initialization=INITIALIZATION, stage=2 if checkpoint is not None else 1,
                     init_ckpt=str(a.init_ckpt.resolve()) if a.init_ckpt else None,
                     mw_train_pairs=[str(p.resolve()) for p in a.mw_train_pairs],
                     mw_val_pairs=[str(p.resolve()) for p in a.mw_val_pairs],
                     mw_train_seeds=sorted(mw_train.seeds) if mw_train is not None else [],
                     mw_val_seeds=sorted(mw_val.seeds) if mw_val is not None else [],
                     forbid_seeds=a.forbid_seeds, seed=a.seed, turn0_weight=a.turn0_weight,
                     sot_weight=a.sot_weight, aux_weight=a.aux_weight)
    full_meta.update(progress_meta)
    if td_applied:
        full_meta.update(td_lambda=a.td_lambda, td_horizon=a.td_horizon)
    if future_head is not None:
        full_meta.update(future_aux_weight=a.future_aux_weight, future_aux_horizon=a.future_aux_horizon)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    records, best_bce, best_mw = [], math.inf, (math.inf, math.inf)
    with (a.out_dir / "metrics.jsonl").open("w", encoding="utf-8") as log:
        def report(record):
            nonlocal best_bce, best_mw
            line = json.dumps(record, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            records.append(record)
            extra = dict(epoch=record["epoch"], metrics=record, autonet_value_meta=full_meta)
            if record.get("eot_bce") is not None and record["eot_bce"] < best_bce:
                best_bce = record["eot_bce"]
                auto.save_checkpoint(a.out_dir / "best.pt", model, vocab, **extra)
            if "mw_choice_regret_pp" in record:
                key = (record["mw_choice_regret_pp"], record["mw_pair_mse"])
                if key < best_mw:
                    best_mw = key
                    auto.save_checkpoint(a.out_dir / "best_mw.pt", model, vocab, **extra)
            auto.save_checkpoint(a.out_dir / "last.pt", model, vocab, **extra)

        if checkpoint is not None and mw_val is not None:
            report(dict(epoch=0, lr=schedule.get_last_lr()[0], **validation()))
        for epoch in range(1, a.epochs + 1):
            model.train()
            bce_sum = torch.zeros((), device=device)
            mw_sum = torch.zeros((), device=device)
            total_weight = 0.0
            mw_count = 0
            start = perf_counter()
            if mw_train is not None:
                permutation = rng.permutation(len(mw_train))
                jobs = (permutation[i:i + a.mw_batch_size]
                        for i in range(0, len(permutation), a.mw_batch_size))
            else:
                jobs = batch_indices(train, active, a.batch_size, rng)
            for ix in jobs:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=a.bf16 and device.type == "cuda"):
                    loss = 0
                    if mw_train is not None:
                        output = model(mw_train.batch(ix, device), return_aux=False)
                        va, vb = output["value_logit"].reshape(-1, 2).unbind(-1)
                        pa, pb, sample_weight = mw_train.batch_targets(ix, device)
                        pair_loss = multiworld_loss(va, vb, pa, pb, a, sample_weight)
                        loss = a.mw_weight * pair_loss
                        mw_sum += pair_loss.detach() * len(ix)
                        mw_count += len(ix)
                    if use_anchor:
                        anchor_ix = (rng.choice(active, size=a.batch_size, replace=len(active) < a.batch_size)
                                     if mw_train is not None else ix)
                        row_weights = row_weight_table[anchor_ix]
                        anchor, bce = anchor_loss(model, train, anchor_ix, device, a, row_weights, mean_weight,
                                                  teacher_probs, future_head)
                        loss = loss + (a.mw_anchor_weight if mw_train is not None else 1.) * anchor
                        bce_sum += bce
                        total_weight += float(row_weights.sum())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(clip_params, a.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
            record = dict(epoch=epoch, train_bce=float(bce_sum / total_weight) if total_weight else None,
                          lr=schedule.get_last_lr()[0], train_seconds=perf_counter() - start, **validation())
            if mw_count:
                record["train_mw_loss"] = float(mw_sum / mw_count)
            report(record)
    return records


if __name__ == "__main__":
    main()
