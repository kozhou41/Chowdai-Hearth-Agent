"""HPSH v1 read-only column views, deterministic prefixes and AutoStone adapters.

Use shard.tables[table][column] directly for zero-copy access. A range column
holds (offset, count) pairs with -1 for null and 0 for an empty collection.
shard[i] reconstructs the JSONL-compatible record, including float32 shortest
decimal round trips. Training batches keep float32 arrays as mapped views.
"""
import argparse
import hashlib
import mmap
import re
import struct
from zlib import crc32

import numpy as np


_HEADER = struct.Struct("<4sHHIIiiI32s32s32s32sI")
_ENTRY = struct.Struct("<64scBHQQQI")
SCHEMA_HASH = hashlib.sha256(b"HPSH/1:AutoState:128f:44f:6f:AutoAction11:SearchQ64").hexdigest()
_DTYPES = {b"i": "<i4", b"s": "<i4", b"r": "<i4", b"f": "<f4", b"d": "<f8", b"b": "?", b"u": "u1"}
_WIDTHS = {"Dense128": 128, "Attrs": 44, "Delta6": 6}
_CODES = {name: code for code, names in {
    b"r": ("ActionSteps Actions Bytes Candidates CompIds CompRoles DeltaEvents EotSamples EventsSeat1 EventsSeat2 "
           "OppDeckCounts OppHandIds OppPlayed Outcomes OwnDeck RootEvents SearchQ SearchVisits SiblingGroups "
           "SoftProbs States Steps Tokens Turn0Samples Worlds"),
    b"b": ("HasTarget IsMinionPlayWithBoard IsOwn IsTerminal SkippedFairView Stochastic TargetIsEnemyHero "
           "TargetIsOwnHero Terminal Turn0SampleFlag"),
    b"s": ("ActiveHero CardId Id LabelMode OppHero Opponent PlanKey Primary ProposalDigest SourceCardId "
           "TargetCardId WorldDigest"),
    b"d": ("A1Prob GroupWeight InclusionProb OldLogProb OldValueProb Outcome OutcomeY PbrsEotValue ProposalProb "
           "RootLogit RootPi RootV RootValueLogit TeacherH TeacherNeuralReply TeacherV5Rollout TeacherV63Deep "
           "TeacherV63Minimax TeacherV63ReplyRaw TeacherV63Static TerminalOutcome VLogit"),
    b"f": "Attrs Dense128 Delta6", b"u": "Data",
}.items() for name in names.split()}


def _code(table, field):
    if field == "Value":
        if table in ("SoftProbs", "SearchQ"):
            return b"d"
        return b"s" if table in ("CompIds", "PrivilegedHand") else b"i"
    if field.endswith("Valid"):
        return b"b"
    if field == "SearchQ" and table == "SiblingCandidates":
        return b"d"
    return _CODES.get(field, b"i")


_CHILDREN = {"OwnDeck": "DeckCounts", "OppPlayed": "DeckCounts", "States": "ObservableStates",
             "OppHandIds": "PrivilegedHand", "OppDeckCounts": "PrivilegedDeck",
             "Worlds": "FairWorlds", "Outcomes": "FairOutcomes"}
_EXTRA = {"Games": {"States", "Turn0SampleFlag", "NestedRank"}, "EotSamples": {"Outcome"},
          "FairRoots": {"Turn", "ActiveHero", "OppHero", "SkippedFairView", "NestedRank"},
          "FairCandidates": {"RootV", "RootPi", "RootLogit", "CandIdx"}}


def _child(table, field):
    if field == "Candidates":
        return "FairCandidates" if table == "FairRoots" else "SiblingCandidates"
    if field == "Bytes":
        return "PrivilegedUtf8" if table.startswith("Privileged") else "Utf8"
    return _CHILDREN.get(field, field)


def _require(cond, message):
    if not cond:
        raise ValueError(f"Invalid HPSH shard: {message}")


def _snake(record):
    if isinstance(record, dict):
        return {re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", k).lower(): _snake(v) for k, v in record.items()}
    if isinstance(record, list) and record and isinstance(record[0], dict):
        return [_snake(v) for v in record]
    return record


class Shard:
    def __init__(self, path, *, nested_limit=None, vocab_hash=None, feature_schema_hash=SCHEMA_HASH,
                 checkpoint_hash=None, privileged=True):
        if nested_limit is not None and nested_limit < 0:
            raise ValueError("nested_limit must be nonnegative")
        self.tables, self.types, self.counts = {}, {}, {}
        self.privileged = privileged
        with open(path, "rb") as f:
            self._map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            self._read(vocab_hash, feature_schema_hash, checkpoint_hash)
            self.limit = self.samples if nested_limit is None else min(nested_limit, self.samples)
        except BaseException:
            self.close()
            raise

    def _read(self, vocab_hash, feature_schema_hash, checkpoint_hash):
        data = memoryview(self._map)
        _require(len(data) >= _HEADER.size, "truncated header")
        (magic, version, self.record_kind, self.samples, n, self.seed_min, self.seed_max,
         self.skipped_fair_view, schema, vocab, model, config, crc) = _HEADER.unpack_from(data)
        _require(magic == b"HPSH" and version == 1 and self.record_kind in (1, 2), "magic, version or kind")
        end = _HEADER.size + n * _ENTRY.size
        _require(0 < n <= 1024 and end <= len(data), "directory size")
        header = bytearray(data[:end])
        header[156:160] = bytes(4)
        _require(crc32(header) == crc, "header CRC32")
        self.feature_schema_hash, self.vocab_hash = schema.hex(), vocab.hex()
        self.checkpoint_hash, self.search_config_hash = model.hex(), config.hex()
        _require(self.feature_schema_hash == SCHEMA_HASH == feature_schema_hash, "feature schema hash")
        _require(vocab_hash is None or self.vocab_hash == vocab_hash, "vocab hash")
        _require(checkpoint_hash is None or self.checkpoint_hash == checkpoint_hash, "checkpoint hash")
        _require(0 <= self.seed_min <= self.seed_max < 7_000_000, "seed firewall")
        for entry in _ENTRY.iter_unpack(data[_HEADER.size:end]):
            raw, code, flags, width, offset, length, count, checksum = entry
            name = raw.rstrip(b"\0").decode("ascii")
            _require(re.fullmatch(r"[A-Za-z0-9]+\.[A-Za-z0-9]+", name), "column name")
            table, field = name.split(".")
            _require(flags == int(table.startswith("Privileged")), "privileged flag")
            _require(code == _code(table, field) and (table, field) not in self.types, f"{name} type")
            dtype = np.dtype(_DTYPES[code])
            _require(width == (2 if code == b"r" else _WIDTHS.get(field, 1)), f"{name} width")
            _require(length == count * width * dtype.itemsize and offset == end and
                     count == self.counts.setdefault(table, count), f"{name} shape or offset")
            end += length
            _require(end <= len(data) and crc32(data[offset:end]) == checksum, f"{name} CRC32 or truncation")
            self.types[table, field] = code
            if flags and not self.privileged:
                continue
            values = np.frombuffer(data, dtype, count * width, offset)
            self.tables.setdefault(table, {})[field] = values.reshape(count, width) if width > 1 else values
        _require(end == len(data), "trailing data")
        _require("Vocabulary" in self.tables and
                 hashlib.sha256(self.tables["Vocabulary"]["Data"]).digest() == vocab, "vocab hash")
        self.root = "Games" if self.record_kind == 1 else "FairRoots"
        _require(self.samples > 0 and self.counts.get(self.root) == self.samples, "sample count")
        roots = self.tables[self.root]
        _require(np.array_equal(roots["NestedRank"], np.arange(self.samples)), "nested rank")
        _require(roots["Seed"].min() == self.seed_min and roots["Seed"].max() == self.seed_max, "seed bounds")
        self._strings = {}
        for table, cols in self.tables.items():
            for field, values in cols.items():
                code = self.types[table, field]
                if code == b"r":
                    start, size = values.T
                    bound = self.counts.get(_child(table, field), 0)
                    _require((start >= 0).all() and (size >= (-1 if field != "Bytes" else 0)).all() and
                             (start <= bound - np.maximum(size, 0)).all(), f"{table}.{field} range")
                    if field + "Valid" in cols:
                        _require(np.array_equal(cols[field + "Valid"], size >= 0), f"{table}.{field} validity")
                elif code == b"s":
                    bound = self.counts.get("PrivilegedStrings" if table.startswith("Privileged") else "Strings", 0)
                    _require((values >= -1).all() and (values < bound).all(), f"{table}.{field} string ID")
                elif field.endswith("StateIdx") or field in ("FirstActionIdx", "PrivilegedIdx"):
                    target = {"FirstActionIdx": "Actions", "PrivilegedIdx": "Privileged"}.get(field, "ObservableStates")
                    minimum = -1 if field in ("PrivilegedIdx", "EotStateIdx") else 0
                    _require((values >= minimum).all() and (values < self.counts.get(target, 0)).all(), field)
        if self.record_kind == 2:
            self._validate_fair(roots)

    def _validate_fair(self, roots):
        worlds, cands, outcomes = (self.tables[k] for k in ("FairWorlds", "FairCandidates", "FairOutcomes"))
        _require(worlds["Valid"].all() and outcomes["Terminal"].all() and
                 np.isin(outcomes["OutcomeY"], (0., .5, 1.)).all(), "incomplete fair labels")
        for (w, nw), (c, nc), (o, no) in zip(roots["Worlds"], roots["Candidates"], roots["Outcomes"]):
            _require(2 <= nc <= 4 and nw > 0 and int(nc) * int(nw) == no, "outcome count")
            wi, ci = worlds["WorldIdx"][w:w+nw], cands["CandIdx"][c:c+nc]
            _require(np.array_equal(wi, np.arange(nw)) and np.array_equal(ci, np.arange(nc)) and
                     (outcomes["WorldIdx"][o:o+no].reshape(nw, nc) == wi[:, None]).all() and
                     (outcomes["CandIdx"][o:o+no].reshape(nw, nc) == ci).all(), "fair outcome order")

    def _string(self, table, index):
        if index < 0:
            return None
        prefix = "Privileged" if table.startswith("Privileged") else ""
        key = prefix, index
        if key in self._strings:
            return self._strings[key]
        a, n = self.tables[prefix + "Strings"]["Bytes"][index]
        value = self.tables[prefix + "Utf8"]["Data"][a:a+n].tobytes().decode("utf8")
        if len(self._strings) < 16384:
            self._strings[key] = value
        return value

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        # External NumPy views keep their own reference to the mapping.
        self.tables.clear()
        self._map = None

    def __len__(self):
        return self.limit

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.batch(range(*index.indices(len(self))))
        row = self.training_record(index, mapped=False)
        if self.record_kind == 1:
            return row
        if row["LabelMode"] == "first_action":
            for i, cand in enumerate(row.pop("Candidates")):
                row[f"A{i}Action"] = cand["FirstAction"]
                row[f"Outcomes{i}"] = cand["Outcomes"]
        return _snake(row)

    def training_record(self, index, *, mapped=True):
        """PascalCase game or fair root with float32 features backed by the mmap."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self._row(self.root, index, mapped)
        if self.record_kind == 1:
            return row
        worlds, outcomes = row.pop("Worlds"), row.pop("Outcomes")
        candidates = row["Candidates"]
        row["WorldSeeds"] = [w["WorldSeed"] for w in worlds]
        row["WorldDigests"] = [w["WorldDigest"] for w in worlds]
        _require(len(outcomes) == len(candidates) * len(worlds), "outcome count")
        for i, cand in enumerate(candidates):
            cand["Outcomes"] = [o["OutcomeY"] for o in outcomes[i::len(candidates)]]
        return row

    def batch(self, indices):
        return [self[i] for i in indices]

    def _range(self, table, field, pair, mapped):
        start, size = map(int, pair)
        if size <= 0:
            return None if size == -1 else []
        child = _child(table, field)
        if "Value" in self.tables[child]:
            values = self.tables[child]["Value"][start:start + size]
            if self.types[child, "Value"] == b"s":
                return [self._string(child, v) for v in values]
            return values.tolist()
        return [self._row(child, j, mapped) for j in range(start, start + size)]

    def _row(self, table, index, mapped=False):
        cols = self.tables[table]
        result = {}
        for field, values in cols.items():
            if field in _EXTRA.get(table, ()) or field.endswith("Valid"):
                continue
            valid = cols.get(field + "Valid")
            if valid is not None and not valid[index]:
                continue
            code = self.types[table, field]
            v = values[index]
            if code == b"r":
                v = self._range(table, field, v, mapped)
            elif code == b"s":
                v = self._string(table, v)
            elif code == b"f":
                v = v if mapped else [float(str(x)) for x in v]
            elif field.endswith("StateIdx") or field == "FirstActionIdx":
                field = field[:-3]
                v = self._row("Actions" if field == "FirstAction" else "ObservableStates", v, mapped) if v >= 0 else None
            elif field == "PrivilegedIdx":
                if v >= 0 and self.privileged:
                    result.update(self._row("Privileged", v, mapped))
                continue
            else:
                v = v.item()
            if v is not None:
                result[field] = v
        return result

    def state_batch(self, indices, vocab, *, device="cpu", config=None, privileged=False):
        """Pack (game rank, local step index) pairs, or fair root ranks, for train_autostone."""
        from train_autostone import AutoConfig, encode_state, pack_states
        config = config or AutoConfig()
        rows = []
        for item in indices:
            rank, step = item if self.record_kind == 1 else (item, None)
            if not 0 <= rank < len(self):
                raise IndexError(rank)
            if self.record_kind == 1:
                start, count = self.tables["Games"]["Steps"][rank]
                if not 0 <= step < count:
                    raise IndexError(step)
                sample = self._row("Steps", int(start) + step, mapped=True)
            else:
                root = self.tables["FairRoots"]
                state = self._row("ObservableStates", root["RootStateIdx"][rank], mapped=True)
                a, n = root["Candidates"][rank]
                ids = self.tables["FairCandidates"]["FirstActionIdx"][a:a+n]
                sample = {"State": state, "Actions": [self._row("Actions", i) for i in ids]}
            rows.append(encode_state(sample, vocab, privileged=privileged, config=config))
        return pack_states(rows, device, privileged=privileged, config=config)


def read_shard(path, **kwargs):
    with Shard(path, **kwargs) as shard:
        yield from shard


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate a binary shard and inspect its deterministic prefix")
    parser.add_argument("path")
    parser.add_argument("--nested-limit", type=int)
    parser.add_argument("--vocab-hash")
    parser.add_argument("--checkpoint-hash")
    args = parser.parse_args()
    with Shard(**vars(args), privileged=False) as shard:
        seeds = shard.tables[shard.root]["Seed"][:len(shard)]
        print(shard.root, len(shard), "of", shard.samples, "seeds",
              (int(seeds.min()), int(seeds.max())) if len(seeds) else (), "vocab", shard.vocab_hash)

