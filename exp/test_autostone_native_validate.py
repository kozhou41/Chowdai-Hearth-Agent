"""Native validation and graph packing parity, safety checks, and CPU benchmarks."""

from dataclasses import replace
from functools import partial
from statistics import median
import struct
import sys
from timeit import repeat
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from warnings import catch_warnings, filterwarnings

import numpy as np
import torch

import autostone_native_validate as native
import autostone_fast_inference as fast
from autostone_fast_inference import _validate
from autostone_gpu_server import FrameReader, REQUEST_HEADER
from train_autostone import AutoConfig, model_config


VOCAB = 4096
CFG = AutoConfig()
LEGACY = model_config({"arch_version": 2})
NO_HISTORY = replace(CFG, history_mode="none")


def parse(payload, cfg, policy):
    _, _, count = REQUEST_HEADER.unpack_from(payload)
    reader = FrameReader(payload, REQUEST_HEADER.size)
    rows = []
    for _ in range(count):
        row = reader.state(cfg.dense_dim, cfg.tok_attr_dim, cfg.max_comp)
        if policy:
            reader.actions(row)
        rows.append(row)
    assert reader.offset == len(payload)
    return rows


def payload(cfg, policy, shapes):
    rng = np.random.default_rng(4931)
    parts = [REQUEST_HEADER.pack(3 if policy else 2, 0, len(shapes))]

    def count(n):
        parts.append(struct.pack("<i", n))

    def cards(shape):
        parts.append(rng.integers(0, VOCAB + 1, shape, dtype=np.int32).astype("<i4").tobytes())

    def floats(shape):
        parts.append(rng.standard_normal(shape).astype("<f4").tobytes())

    for tokens, events, actions, decks, played in shapes:
        floats(cfg.dense_dim)
        for n in (decks, played):
            count(n)
            cards(n)
            floats(n)
        count(tokens)
        cards(tokens)
        parts.append(rng.integers(0, 9, tokens, dtype=np.uint8).tobytes())
        parts.append(rng.integers(0, 256, tokens, dtype=np.uint8).tobytes())
        floats((tokens, cfg.tok_attr_dim))
        if cfg.max_comp:
            cards((tokens, cfg.max_comp))
            parts.append(rng.integers(0, 8, (tokens, cfg.max_comp), dtype=np.uint8).tobytes())
        count(events)
        cards(events)
        cards(events)
        parts.append(rng.integers(0, (cfg.ev_type_vocab, 2, 7, 16, 64),
                                  (events, 5), dtype=np.uint8).tobytes())
        floats((events, 6))
        if policy:
            count(actions)
            info = rng.integers(-32768, 32768, (actions, 5), dtype=np.int16)
            info[:, 0] = rng.integers(0, 12, actions)
            info[:, 1:3] = rng.integers(-1, tokens + 1, (actions, 2))
            parts.append(info.astype("<i2", copy=False).tobytes())
            cards((actions, 2))
            floats((actions, 4))
    return b"".join(parts)


def python_validate(*args):
    # Continue to exercise the Python checks when the server wires in the extension.
    with patch.object(native, "_native", None):
        _validate(*args)


def cpu_graph(cfg, shape):
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)

    with patch.object(torch, "empty", side_effect=cpu_empty):
        return fast._Graph(cfg, shape, "cpu")


def python_pack(graph, rows):
    with patch.object(graph, "native_pack", None):
        graph.pack(rows)
    return graph.host_bytes.tobytes()


class OptionalLoadTests(unittest.TestCase):
    def test_local_build_loads_if_present(self):
        artifact = native._artifact()
        if artifact is not None and artifact.is_file():
            self.assertIsNotNone(native._native)

    def test_missing_build_returns_not_implemented(self):
        artifact = native._artifact()
        if artifact is not None:
            shadow = SimpleNamespace(try_validate=lambda *args: True, try_pack=lambda *args: True)
            with patch.object(native, "_CACHE", native._CACHE / "missing-native-build"), \
                    patch.dict(sys.modules, {native._MODULE: shadow}), \
                    patch.object(native.subprocess, "run") as run:
                self.assertIsNone(native._load())
                run.assert_not_called()
        with patch.object(native, "_native", None):
            self.assertIs(native.try_validate([], CFG, VOCAB, False), NotImplemented)
            self.assertIs(native.try_pack([], NO_HISTORY, None, None, None), NotImplemented)

    def test_incompatible_abi_filename(self):
        get_config_var = native.sysconfig.get_config_var
        with patch.object(native.sysconfig, "get_config_var", side_effect=lambda key:
                          ".incompatible.pyd" if key == "EXT_SUFFIX" else get_config_var(key)):
            self.assertIsNone(native._load())


class GraphPackFallbackTests(unittest.TestCase):
    def test_missing_extension_and_non_true_results(self):
        rows = parse(payload(NO_HISTORY, True, [(3, 3, 4, 2, 2)]), NO_HISTORY, True)
        graph = cpu_graph(NO_HISTORY, (4, 32, 32, 32))
        expected = python_pack(graph, rows)
        graph.host_bytes.fill(0xA5)
        with patch.object(native, "_native", None):
            graph.pack(rows)
        self.assertEqual(graph.host_bytes.tobytes(), expected)

        for result in (NotImplemented, None, False, 1, np.bool_(True), True):
            with self.subTest(result=result, type=type(result)):
                graph.host_bytes.fill(0xA5)
                before = graph.host_bytes.tobytes()
                with patch.object(fast, "try_pack", return_value=result) as attempt:
                    graph.pack(rows)
                attempt.assert_called_once()
                self.assertEqual(graph.host_bytes.tobytes(), before if result is True else expected)

    def test_full_history_does_not_call_native(self):
        cfg = replace(CFG, max_events=2)
        rows = parse(payload(cfg, False, [(3, 4, 0, 2, 2)]), cfg, False)
        graph = cpu_graph(cfg, (4, 32, 32, 0, 2))
        with patch.object(fast, "try_pack") as attempt:
            graph.pack(rows)
        attempt.assert_not_called()
        self.assertEqual(graph.event_lengths.tolist(), [2, 0, 0, 0])
        np.testing.assert_array_equal(graph.views["ev_meta"][0], rows[0]["ev_meta"][-2:])


@unittest.skipIf(native._native is None, "Build the optional extension with --build")
class NativeValidateTests(unittest.TestCase):
    def setUp(self):
        self.raw = payload(CFG, True, [(3, 3, 4, 2, 2)])
        self.rows = parse(self.raw, CFG, True)

    def test_valid_batches(self):
        shapes = [(0, 0, 0, 0, 0), (3, 7, 3, 2, 0), (64, 256, 64, 32, 32)]
        rng = np.random.default_rng(712)
        shapes += rng.integers(0, (65, 257, 65, 33, 33), (48, 5)).tolist()
        self.assertFalse(self.rows[0]["act_info"].flags.aligned)
        self.assertFalse(self.rows[0]["act_ids"].flags.aligned)
        self.assertFalse(self.rows[0]["tok_attrs"].flags.aligned)
        for cfg in (CFG, LEGACY):
            for policy in (False, True):
                with self.subTest(cfg=cfg.arch_version, policy=policy):
                    rows = parse(payload(cfg, policy, shapes), cfg, policy)
                    self.assertFalse(rows[2]["ev_src"].flags.aligned)
                    python_validate(rows, cfg, VOCAB, policy)
                    self.assertIs(native.try_validate(rows, cfg, VOCAB, policy), True)
                    self.assertIs(native.try_validate(tuple(rows), cfg, VOCAB, policy), True)
        self.assertIs(native.try_validate([], CFG, VOCAB, False), True)

    def change(self, changes):
        raw = bytearray(self.raw)
        start = np.frombuffer(self.raw, dtype=np.uint8).ctypes.data
        for field, index, value in changes:
            array = self.rows[0][field]
            offset = array.ctypes.data - start + index * array.itemsize
            raw[offset:offset + array.itemsize] = np.asarray(value, dtype=array.dtype).tobytes()
        return parse(bytes(raw), CFG, True)

    def test_boundaries_and_unchecked_values(self):
        changes = [("deck", 0, VOCAB), ("tok_comp_roles", 0, 7), ("tok_zone", 0, 8),
                   ("tok_slot", 0, 255), ("act_info", 0, 11), ("act_info", 1, 3),
                   ("act_info", 2, -32768), ("act_info", 3, 32767), ("act_info", 4, -32768),
                   ("dense", 0, np.nan), ("ev_delta", 0, np.inf)]
        changes += [("ev_meta", i, value) for i, value in enumerate((15, 1, 6, 15, 63))]
        rows = self.change(changes)
        python_validate(rows, CFG, VOCAB, True)
        self.assertIs(native.try_validate(rows, CFG, VOCAB, True), True)

    def test_matches_python_errors(self):
        card_fields = ("deck", "played", "tok_ids", "ev_src", "ev_tgt", "tok_comp_ids", "act_ids")
        cases = [(field, -1, value, "Card ID outside") for field in card_fields
                 for value in (-2147483648, -1, VOCAB + 1, 2147483647)]
        cases += [("ev_meta", col, value, "Invalid event metadata")
                  for col, value in enumerate((16, 2, 7, 16, 64))]
        cases += [
            ("tok_comp_roles", -1, 8, "Invalid token component role"),
            ("tok_zone", -1, 9, "Invalid entity zone"),
            ("tok_slot", -1, 255, "Invalid entity slot"),
            ("act_info", 0, -1, "Invalid action type or entity pointer"),
            ("act_info", 0, 12, "Invalid action type or entity pointer"),
            ("act_info", 1, 4, "Invalid action type or entity pointer"),
            ("act_info", 2, 4, "Invalid action type or entity pointer"),
        ]
        for field, index, value, message in cases:
            with self.subTest(field=field, index=index, value=value):
                if index == -1:
                    index = self.rows[0][field].size - 1
                rows = self.rows + self.change([(field, index, value)])
                slots = 255 if field == "tok_slot" else 256
                for fn in (python_validate, native.try_validate):
                    with self.assertRaisesRegex(ValueError, message):
                        fn(rows, CFG, VOCAB, True, slots)

    def test_unsupported_shapes_types_and_backing(self):
        row = self.rows[0]
        mutable = np.frombuffer(bytearray(row["deck"].tobytes()), dtype="<i4")
        mutable.flags.writeable = False
        unsafe = np.lib.stride_tricks.as_strided(
            row["deck"], shape=(row["deck"].size + 20,), strides=(4,), writeable=False)
        cases = [
            {"deck": row["deck"].copy()}, {"deck": mutable}, {"deck": unsafe},
            {"deck": row["deck"][::-1]}, {"deck": row["deck"].view(np.recarray)},
            {"deck": row["deck"].view(">i4")}, {"act_info": row["act_info"].view(">i2")},
            {"dense": row["dense"].view(">f4")}, {"tok_zone": row["tok_zone"].view("i1")},
            {"deck_counts": row["deck_counts"][:-1]}, {"tok_slot": row["tok_slot"][:-1]},
            {"tok_attrs": row["tok_attrs"][:, :-1]}, {"tok_comp_ids": row["tok_comp_ids"].ravel()},
            {"ev_tgt": row["ev_tgt"][:-1]}, {"ev_meta": row["ev_meta"].reshape(5, 3)},
            {"ev_delta": row["ev_delta"][:-1]}, {"act_info": row["act_info"].reshape(5, 4)},
            {"act_ids": row["act_ids"][:-1]}, {"act_flags": row["act_flags"][:-1]},
            {"tok_ids": np.frombuffer(bytes(32768 * 4), dtype="<i4")},
            {"ev_src": np.frombuffer(bytes(257 * 4), dtype="<i4")},
        ]
        for replacement in cases:
            with self.subTest(field=next(iter(replacement))):
                self.assertIs(native.try_validate(self.rows + [row | replacement], CFG, VOCAB, True),
                              NotImplemented)

        class DictSubclass(dict):
            pass

        class StringSubclass(str):
            pass

        uncommon_key = row.copy()
        uncommon_key[StringSubclass("dense")] = uncommon_key.pop("dense")
        for unsupported in (DictSubclass(row), uncommon_key, row | {"extra": None},
                            {key: value for key, value in row.items() if key != "dense"}):
            self.assertIs(native.try_validate([unsupported], CFG, VOCAB, True), NotImplemented)
        self.assertIs(native.try_validate(iter(self.rows), CFG, VOCAB, True), NotImplemented)
        self.assertIs(native.try_validate(self.rows, CFG, VOCAB, np.bool_(True)), NotImplemented)

    def test_configured_limits(self):
        cfg = SimpleNamespace(**vars(CFG))
        cfg.ev_type_vocab = 1
        rows = self.change([("ev_meta", 0, 1)])
        for fn in (python_validate, native.try_validate):
            with self.assertRaisesRegex(ValueError, "Invalid event metadata"):
                fn(rows, cfg, VOCAB, True)
        cfg.ev_type_vocab = 0
        self.assertIs(native.try_validate(self.rows, cfg, VOCAB, True), NotImplemented)
        self.assertIs(native.try_validate(self.rows, CFG, VOCAB, True, 0), NotImplemented)
        self.assertIs(native.try_validate(self.rows, CFG, 2**100, True), NotImplemented)


@unittest.skipIf(native._native is None, "Build the optional extension with --build")
class NativePackTests(unittest.TestCase):
    def setUp(self):
        self.cfg = NO_HISTORY
        self.shape = (4, 32, 32, 32)
        self.graph = cpu_graph(self.cfg, self.shape)
        self.rows = parse(payload(self.cfg, True, [(3, 7, 4, 2, 2)]), self.cfg, True)

    def test_frame_reader_byte_parity(self):
        shapes = [(0, 0, 0, 0, 0), (3, 7, 4, 2, 0), (32, 256, 32, 32, 32)]
        odd_dense = SimpleNamespace(**(vars(NO_HISTORY) | {"dense_dim": 127}))
        for base in (NO_HISTORY, replace(LEGACY, history_mode="none"), odd_dense):
            for policy in (False, True):
                with self.subTest(comp=base.max_comp, dense=base.dense_dim, policy=policy):
                    raw = payload(base, policy, shapes)
                    rows = parse(raw, base, policy)
                    changed = bytearray(raw)
                    start = np.frombuffer(raw, dtype=np.uint8).ctypes.data
                    float_fields = ["dense", "tok_attrs", "deck_counts", "played_counts"]
                    if policy:
                        float_fields.append("act_flags")
                    for key in float_fields:
                        offset = rows[2][key].ctypes.data - start
                        struct.pack_into("<5I", changed, offset, 0x80000000, 0x7F800000,
                                         0x7FC12345, 0x7F812345, 0x00000001)
                    if policy:
                        offset = rows[1]["act_info"].ctypes.data - start
                        struct.pack_into("<2h", changed, offset + 6, -32768, 32767)
                    rows = parse(bytes(changed), base, policy)
                    python_validate(rows, base, VOCAB, policy)
                    shape = (4, 32, 32, 32 if policy else 0)
                    graph = cpu_graph(base, shape)
                    for batch in (rows, tuple(rows[1:2]), []):
                        expected = python_pack(graph, batch)
                        graph.host_bytes.fill(0xA5)
                        self.assertIs(native.try_pack(batch, base, shape, graph.host_bytes,
                                                      graph.views), True)
                        self.assertEqual(graph.host_bytes.tobytes(), expected)
                        graph.host_bytes.fill(0x5A)
                        with patch.object(fast, "try_pack", wraps=native.try_pack) as attempt:
                            graph.pack(batch)
                        attempt.assert_called_once()
                        self.assertEqual(graph.host_bytes.tobytes(), expected)

    def test_stable_frame_reader_byte_parity(self):
        shapes = [(64, 7, 64, 64, 64), (3, 0, 4, 33, 0)]
        for policy in (False, True):
            with self.subTest(policy=policy):
                rows = parse(payload(self.cfg, policy, shapes), self.cfg, policy)
                shape = fast._stable_shape(rows[0], policy, self.cfg)
                self.assertEqual(shape, (16, 64, 64, 64 if policy else 0))
                graph = cpu_graph(self.cfg, shape)
                expected = python_pack(graph, rows)
                graph.host_bytes.fill(0xA5)
                self.assertIs(native.try_pack(rows, self.cfg, shape, graph.host_bytes, graph.views),
                              True)
                self.assertEqual(graph.host_bytes.tobytes(), expected)

    def test_slim_512_pack_matches_python(self):
        shape = (512, 32, 28, 16)
        graph = cpu_graph(self.cfg, shape)
        row, = parse(payload(self.cfg, True, [(24, 0, 12, 18, 9)]), self.cfg, True)
        rows = [dict(row, _premasked=True, _is_own_eot=False)] * 512
        self.assertIs(native.try_validate(rows, self.cfg, VOCAB, True), True)
        expected = python_pack(graph, rows)
        graph.host_bytes.fill(0xA5)
        self.assertIs(native.try_pack(rows, self.cfg, shape, graph.host_bytes, graph.views), True)
        self.assertEqual(graph.host_bytes.tobytes(), expected)

    def test_rejects_overwide_cards_before_writing(self):
        shape = fast._stable_shape(self.rows[0], True, self.cfg)
        wide_shape = (shape[0], 65, *shape[2:])
        graph = cpu_graph(self.cfg, shape)
        wide_graph = cpu_graph(self.cfg, wide_shape)
        oversized = [(3, 7, 4, 65, 2), (3, 7, 4, 2, 65)]
        wide_rows = parse(payload(self.cfg, True, oversized), self.cfg, True)
        cases = (
            ("deck", self.rows + wide_rows[:1], shape, graph),
            ("played", self.rows + wide_rows[1:], shape, graph),
            ("card width", self.rows, wide_shape, wide_graph),
            ("target mismatch", self.rows, shape, self.graph),
        )
        for case, rows, target_shape, target in cases:
            with self.subTest(case=case):
                target.host_bytes.fill(0xA5)
                before = target.host_bytes.tobytes()
                self.assertIs(native.try_pack(rows, self.cfg, target_shape, target.host_bytes,
                                              target.views), NotImplemented)
                self.assertEqual(target.host_bytes.tobytes(), before)

    def test_rejects_sources_before_writing(self):
        row = self.rows[0]
        oversized = [(33, 0, 0, 0, 0), (0, 0, 33, 0, 0),
                     (0, 0, 0, 33, 0), (0, 0, 0, 0, 33)]
        invalid = parse(payload(self.cfg, True, oversized), self.cfg, True)
        invalid += [row | change for change in (
            {"tok_attrs": row["tok_attrs"].reshape(-1)},
            {"tok_zone": row["tok_zone"][:-1]},
            {"act_info": row["act_info"].view(">i2")},
            {"dense": row["dense"][::-1]},
            {"ev_delta": row["ev_delta"].copy()},
            {"tok_ids": np.lib.stride_tricks.as_strided(
                row["tok_ids"], shape=(128,), strides=(4,), writeable=False)},
            {"dense": np.frombuffer(bytes(self.cfg.dense_dim * 4 - 4), dtype="<f4")},
        )]
        host = self.graph.host_bytes
        host.fill(0xA5)
        before = host.tobytes()
        for rows in ([row, bad] for bad in invalid):
            with self.subTest(fields=[k for k in row if row[k] is not rows[1][k]]):
                self.assertIs(native.try_pack(rows, self.cfg, self.shape, host, self.graph.views),
                              NotImplemented)
                self.assertEqual(host.tobytes(), before)
        self.assertIs(native.try_pack(self.rows * 5, self.cfg, self.shape, host, self.graph.views),
                      NotImplemented)
        self.assertEqual(host.tobytes(), before)

    def test_rejects_invalid_targets_before_writing(self):
        host, views = self.graph.host_bytes, self.graph.views
        dense = views["dense"]
        readonly = dense.view()
        readonly.flags.writeable = False
        unaligned = np.ndarray(dense.shape, dense.dtype, buffer=bytearray(dense.nbytes + 1), offset=1)
        outside = np.lib.stride_tricks.as_strided(
            host[-4:].view(np.float32), shape=dense.shape, strides=dense.strides)
        cases = [
            (host, views | {"dense": bad}) for bad in (
                readonly, unaligned, outside, dense.ravel(), dense.copy(),
                dense.view(">f4"), dense.view(np.int32), dense[:, ::-1],
            )
        ]
        cases += [(host, views | {"deck": views["played"]}), (host, views | {"extra": dense}),
                  (host, {k: v for k, v in views.items() if k != "act_mask"})]
        cases += [(bad, views) for bad in (
            host[:-1], host.reshape(1, -1), host.view(np.int8), host[::-1], host.copy(),
            np.lib.stride_tricks.as_strided(host[:-1], shape=host.shape, strides=(1,)),
        )]
        host.fill(0xA5)
        before = host.tobytes()
        for bad_host, bad_views in cases:
            self.assertIs(native.try_pack(self.rows, self.cfg, self.shape, bad_host, bad_views),
                          NotImplemented)
            self.assertEqual(host.tobytes(), before)
        for bad_shape in ((4, 32, 32), (4, 32, 32, 32, 32), (4, 32, 64, 32),
                          (4, 32, 32, 2**100), (4, 32, np.int64(32), 32)):
            self.assertIs(native.try_pack(self.rows, self.cfg, bad_shape, host, views),
                          NotImplemented)
        self.assertIs(native.try_pack(self.rows, CFG, self.shape, host, views), NotImplemented)
        self.assertEqual(host.tobytes(), before)

    def test_graph_falls_back_for_preprocessed_rows(self):
        rows = [self.rows[0] | {"tok_attrs": self.rows[0]["tok_attrs"].copy()}]
        expected = python_pack(self.graph, rows)
        self.graph.host_bytes.fill(0xA5)
        self.assertIs(native.try_pack(rows, self.cfg, self.shape,
                                      self.graph.host_bytes, self.graph.views), NotImplemented)
        self.graph.pack(rows)
        self.assertEqual(self.graph.host_bytes.tobytes(), expected)

    def test_rejects_host_overlapping_immutable_wire_storage(self):
        size = self.graph.host_bytes.size
        frame = payload(self.cfg, True, [(3, 7, 4, 2, 2)])
        wire = frame.ljust(size, b"\xa5")
        rows = parse(frame, self.cfg, True)
        # Torch can export a writable NumPy view even over immutable bytes.
        with catch_warnings():
            filterwarnings("ignore", message="The given buffer is not writable", category=UserWarning)
            host = torch.frombuffer(wire, dtype=torch.uint8, count=size).numpy()
        start = self.graph.host_bytes.ctypes.data
        views = {
            key: np.ndarray(view.shape, view.dtype, buffer=host,
                            offset=view.ctypes.data - start if view.size else 0)
            for key, view in self.graph.views.items()
        }
        row = rows[0] | {"dense": np.frombuffer(wire, dtype="<f4", count=self.cfg.dense_dim,
                                               offset=REQUEST_HEADER.size)}
        before = host.tobytes()
        self.assertIs(native.try_pack([row], self.cfg, self.shape, host, views), NotImplemented)
        self.assertEqual(host.tobytes(), before)


def benchmark():
    if native._native is None:
        raise SystemExit("Build the optional extension with --build before benchmarking.")
    print("mode    rows     Python us     native us    speedup")
    for policy in (False, True):
        for count in (1, 16, 64, 256):
            shapes = [(25 + i % 22, 33 + i % 96, 11 + i % 27, 24, 16) for i in range(count)]
            rows = parse(payload(CFG, policy, shapes), CFG, policy)
            python = partial(_validate, rows, CFG, VOCAB, policy)
            compiled = partial(native.try_validate, rows, CFG, VOCAB, policy)
            assert compiled() is True
            loops = max(24, 1024 // count)
            with patch.object(native, "_native", None):
                python()
                python_us = median(repeat(python, number=loops, repeat=5)) * 1e6 / loops
            native_us = median(repeat(compiled, number=loops * 8, repeat=5)) * 1e6 / (loops * 8)
            mode = "policy" if policy else "value"
            print(f"{mode:6s}  {count:4d}  {python_us:12.2f}  {native_us:12.2f}  {python_us / native_us:8.1f}x")


def benchmark_pack():
    if native._native is None:
        raise SystemExit("Build the optional extension with --build before benchmarking.")
    print("mode    rows     Python us     native us    speedup")
    for policy in (False, True):
        for count in (1, 16, 64):
            shapes = [(25 + i % 22, 33 + i % 96, 11 + i % 27, 24, 16) for i in range(count)]
            rows = parse(payload(NO_HISTORY, policy, shapes), NO_HISTORY, policy)
            shape = fast._shape(rows, policy)
            graph = cpu_graph(NO_HISTORY, shape)
            assert native.try_pack(rows, NO_HISTORY, shape, graph.host_bytes, graph.views) is True
            pack = partial(graph.pack, rows)
            loops = max(64, 2048 // count)
            with patch.object(graph, "native_pack", None):
                python_us = median(repeat(pack, number=loops, repeat=5)) * 1e6 / loops
            native_us = median(repeat(pack, number=loops, repeat=5)) * 1e6 / loops
            mode = "policy" if policy else "value"
            print(f"{mode:6s}  {count:4d}  {python_us:12.2f}  {native_us:12.2f}  {python_us / native_us:8.2f}x")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    elif sys.argv[1:] == ["--benchmark-pack"]:
        benchmark_pack()
    else:
        unittest.main()
