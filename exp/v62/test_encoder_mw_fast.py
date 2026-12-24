"""CPU-only bitwise parity tests and reproducible R1-shaped encoder benchmark.

Run: python -B -m exp.v62.test_encoder_mw_fast
     python -B -m exp.v62.test_encoder_mw_fast --benchmark
"""

import argparse
from statistics import median
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import encoder_mw_fast as fast
from .encoder_v2 import V622Encoder, build_wire_lookup, collate_steps_v2, encode_wire_batch_v2, estimate_wire_seq_len
from .eot_mask import mask_v62_eot_wire_row
from .tokenizer import V62Tokenizer

# Reuse the existing wire fixtures without running their GPU tests or probing CUDA.
with patch.object(torch.cuda, "is_available", return_value=False):
    from . import test_v62_search_value as _fixtures


def assert_identical(expected, actual):
    assert list(expected) == list(actual), (list(expected), list(actual))
    for k, v in expected.items():
        w = actual[k]
        assert v.device.type == w.device.type == "cpu", k
        assert v.dtype == w.dtype and v.shape == w.shape, (k, v.dtype, w.dtype, v.shape, w.shape)
        assert v.numpy().tobytes() == w.numpy().tobytes(), k


def make_encoder(**kwargs):
    cards = {f"CARD_{i}": [17 + i % 100] * (60 if i % 4 == 0 else 9) for i in range(104)}
    tok = V62Tokenizer(cards=cards)
    enc = V622Encoder(tok, **(dict(categorical=True, max_events=128) | kwargs))
    lookup = build_wire_lookup(enc, ["", *cards, "UNKNOWN", "UNK", "HIDDEN", "?"])
    return enc, lookup


def make_rows(size, seed, *, value_only=False):
    """Variable wire sizes, sparse component slots, unknown IDs and invalid pointers."""
    rng = np.random.default_rng(seed)

    def cards(n):
        return rng.integers(0, 109, size=n, dtype=np.int32)

    rows = []
    for _ in range(size):
        n = int(rng.integers(12, 52))
        ev = int(rng.integers(0, 185))
        na = 0 if value_only else int(rng.integers(1, 36))
        nd, np_ = int(rng.integers(0, 24)), int(rng.integers(0, 20))
        meta = rng.integers(0, 25, (ev, 5), dtype=np.uint8)
        meta[:, 1] %= 2
        meta[:, 4] = rng.integers(0, 90, ev, dtype=np.uint8)
        row = _fixtures._make_wire_row(meta, tag_ids=cards(n), zones=rng.integers(0, 9, n, dtype=np.uint8))
        comp = np.where(rng.random((n, 6)) < .09, cards((n, 6)), 0).astype(np.int32)
        row.update(dense=rng.standard_normal(128, dtype=np.float32),
                   tok_attrs=rng.standard_normal((n, 44), dtype=np.float32),
                   tok_comp_ids=comp, tok_comp_roles=rng.integers(0, 10, (n, 6), dtype=np.uint8),
                   ev_src=cards(ev), ev_tgt=cards(ev), ev_delta=rng.standard_normal((ev, 6), dtype=np.float32),
                   deck=cards(nd), deck_counts=rng.integers(1, 10, nd).astype(np.float32),
                   played=cards(np_), played_counts=rng.integers(1, 10, np_).astype(np.float32),
                   act_ids=cards((na, 2)), act_info=rng.integers(-2, 15, (na, 5), dtype=np.int16),
                   act_flags=rng.integers(0, 2, (na, 4)).astype(np.float32))
        if na:
            row["act_info"][:, 1:3] = rng.integers(-2, n + 3, (na, 2), dtype=np.int16)
        else:
            row.update(act_ids=[], act_info=[], act_flags=[])
        rows.append(row)
    return rows


class EncoderParityTest(unittest.TestCase):
    def compare(self, rows, enc, lookup, *, use_cache=True, must_vectorize=True):
        # Compute a reference before patching fallback, and check that inputs stay unchanged.
        before = [{k: v.tobytes() for k, v in row.items() if isinstance(v, np.ndarray)} for row in rows]
        expected = encode_wire_batch_v2(rows, enc, *lookup, use_cache=use_cache)
        with patch.object(fast, "_reference", side_effect=AssertionError("unexpected fallback")
                          if must_vectorize else None, wraps=encode_wire_batch_v2) as reference:
            actual = fast.encode_wire_batch_v2(rows, enc, *lookup, use_cache=use_cache)
        assert_identical(expected, actual)
        self.assertEqual(reference.call_count, 0 if must_vectorize else 1)
        self.assertEqual(before, [{k: v.tobytes() for k, v in row.items() if isinstance(v, np.ndarray)}
                                  for row in rows])
        return actual

    def test_second_half_role_onehot(self):
        row = make_rows(1, 19, value_only=True)[0]
        row["tok_comp_ids"][:] = 0
        row["tok_comp_ids"][0, :2] = [1, 2]
        row["tok_comp_roles"][0, :2] = [2, 8]
        for vocab, second in ((8, 2), (9, 8)):
            enc, lookup = make_encoder(comp_role_vocab=vocab)
            result = self.compare([row] * 16, enc, lookup)
            self.assertEqual(result["component"].shape[1], vocab + 1)
            self.assertEqual(result["component"][:2, :vocab].argmax(dim=1).tolist(), [2, second])
            card_names = ["", *enc.tokenizer.card_tokens, "UNKNOWN", "UNK", "HIDDEN", "?"]
            individual = collate_steps_v2([enc.encode_wire_row(row, card_names)], enc.tokenizer)
            self.assertTrue(torch.equal(individual["component"], result["component"][:2]))

    def test_existing_fixture_edges(self):
        fixture = _fixtures.InferenceParityTest()
        fixture.setUp()
        short = dict(fixture.row, act_ids=[], act_info=[], act_flags=[])
        short.pop("tok_comp_ids")
        short.pop("tok_comp_roles")
        for categorical in (True, False):
            for canonical in (True, False):
                enc = V622Encoder(fixture.tok, categorical=categorical, canonical_hand_slot=canonical,
                                  max_seq_len=18, max_events=4)
                lookup = build_wire_lookup(enc, fixture.cards)
                for cache in (True, False):
                    with self.subTest(categorical=categorical, canonical=canonical, cache=cache):
                        rows = [fixture.row, short, fixture.empty] * 11
                        self.compare(rows, enc, lookup, use_cache=cache)
                        self.compare([fixture.empty] * 32, enc, lookup, use_cache=cache)
                        self.compare([fixture.row] * 32, enc, lookup, use_cache=cache)

    def test_ragged_production_shapes(self):
        for size in (16, 32, 64):
            for value_only in (False, True):
                rows = make_rows(size, 2026 + size, value_only=value_only)
                for canonical in (False, True):
                    enc, lookup = make_encoder(canonical_hand_slot=canonical, max_seq_len=190)
                    for cache in (True, False):
                        with self.subTest(size=size, value_only=value_only, canonical=canonical, cache=cache):
                            out = self.compare(rows, enc, lookup, use_cache=cache)
                            if not cache:
                                self.assertIn("card_short_ids", out)
                                self.assertIn("card_long_ids", out)

    def test_dynamic_catalog_and_zero_history(self):
        enc, lookup = make_encoder(max_events=0)
        # A new card requires noncached BPE attachment even with use_cache=True.
        extra = build_wire_lookup(enc, ["", "NEW_CARD"])
        lookup = tuple(np.concatenate((a, b[1:])) for a, b in zip(lookup, extra))
        rows = make_rows(32, 71)
        rows[0]["tok_ids"][0] = len(lookup[0]) - 1
        out = self.compare(rows, enc, lookup)
        self.assertIn("unique_gids", out)
        self.assertEqual(out["event"].shape, (0, 34))

    def test_history_truncation_and_unknowns(self):
        enc, lookup = make_encoder(max_events=3, max_seq_len=6)
        row = _fixtures._make_wire_row([[1, 0, 0, 0, 0]] * 4, tag_ids=(), zones=())
        row.update(deck=[], deck_counts=[], act_ids=[], act_info=[], act_flags=[],
                   ev_src=np.array([1, 2, 3, 105], np.int32),
                   ev_tgt=np.array([106, 107, 108, 0], np.int32))
        out = self.compare([row] * 32, enc, lookup, use_cache=False)
        # First two events must leave neither positions nor catalog entries behind.
        self.assertEqual(out["unique_gids"].tolist(), [lookup[0][3]])
        self.assertEqual(out["event"][:2, 26:28].tolist(), [[0., 1.], [1., 0.]])
        self.assertEqual(out["event_idx"].tolist()[:4], [1, 2, 7, 8])

    def test_readonly_wire_and_eot_mask(self):
        fixture = _fixtures.InferenceParityTest()
        fixture.setUp()
        row = dict(fixture.row)
        row["ev_meta"] = row["ev_meta"].copy()
        row["ev_meta"][-1] = [6, 1, 0, 1, 3]
        # FrameReader uses frombuffer views into immutable bytes.
        row = {k: np.frombuffer(v.tobytes(), v.dtype).reshape(v.shape) for k, v in row.items()}
        enc = V622Encoder(fixture.tok, categorical=True, canonical_hand_slot=True, max_events=128)
        lookup = build_wire_lookup(enc, fixture.cards)
        masked = mask_v62_eot_wire_row(row, {3}, {5}, mode="keep_curr_turn")
        masked = dict(masked, act_ids=[], act_info=[], act_flags=[])
        self.assertLess(len(masked["tok_ids"]), len(row["tok_ids"]))
        self.compare([row, masked] * 16, enc, lookup)

    def test_fallback_and_capacity(self):
        enc, lookup = make_encoder()
        rows = make_rows(32, 10)
        self.compare(rows[:1], enc, lookup, must_vectorize=False)
        # Mixed dtypes remain supported by the original per-row conversion path.
        rows[0]["ev_meta"] = rows[0]["ev_meta"].astype(np.int64)
        self.compare(rows, enc, lookup, must_vectorize=False)
        rows = make_rows(32, 10)
        rows[0]["tok_comp_ids"] = rows[0]["tok_comp_ids"][:, :4]
        rows[0]["tok_comp_roles"] = rows[0]["tok_comp_roles"][:, :4]
        self.compare(rows, enc, lookup, must_vectorize=False)
        rows = make_rows(32, 10)
        enc.max_seq_len = 4
        for fn in (encode_wire_batch_v2, fast.encode_wire_batch_v2):
            with self.assertRaisesRegex(ValueError, "State and glossary exceed sequence capacity"):
                fn(rows, enc, *lookup)
        enc.max_seq_len = 1024
        enc.max_refs = 2
        for fn in (encode_wire_batch_v2, fast.encode_wire_batch_v2):
            with self.assertRaises(AssertionError):
                fn(make_rows(32, 11), enc, *lookup)
        enc.max_refs = 192
        enc.max_entities = 2
        for fn in (encode_wire_batch_v2, fast.encode_wire_batch_v2):
            with self.assertRaises(AssertionError):
                fn(make_rows(32, 11), enc, *lookup)
        enc.n_card_tokens = 4
        for fn in (encode_wire_batch_v2, fast.encode_wire_batch_v2):
            with self.assertRaisesRegex(ValueError, "Expected nonempty single-card-token batch"):
                fn(rows, enc, *lookup)


def benchmark(rounds=5, iterations=8):
    enc, lookup = make_encoder()
    print("R1-shaped CPU encoder only; 1 card token, categorical, max_events=128, use_cache=True")
    print(f"Median of {rounds} alternating rounds, {iterations} batches/round")
    for value_only in (False, True):
        for size in (32, 64):
            batches = [make_rows(size, 20261222 + i, value_only=value_only) for i in range(iterations)]
            for rows in batches:
                rows.sort(key=lambda row: estimate_wire_seq_len(row, enc.max_events, enc.max_seq_len))
                assert_identical(encode_wire_batch_v2(rows, enc, *lookup),
                                 fast.encode_wire_batch_v2(rows, enc, *lookup))
            times = [[], []]
            fns = (encode_wire_batch_v2, fast.encode_wire_batch_v2)
            with patch.object(fast, "_reference", side_effect=AssertionError("benchmark fallback")):
                for trial in range(rounds):
                    for idx in ((0, 1) if trial % 2 == 0 else (1, 0)):
                        start = perf_counter()
                        for rows in batches:
                            fns[idx](rows, enc, *lookup)
                        times[idx].append((perf_counter() - start) / iterations)
            old, new = map(median, times)
            print(f"{'value' if value_only else 'policy':6s} batch={size}: "
                  f"{old * 1000:.3f} -> {new * 1000:.3f} ms/batch; "
                  f"{size / old:,.0f} -> {size / new:,.0f} rows/s; {old / new:.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=8)
    args, rest = parser.parse_known_args()
    torch.set_num_threads(1)
    if args.benchmark:
        benchmark(args.rounds, args.iterations)
    else:
        unittest.main(argv=[__file__, *rest])
