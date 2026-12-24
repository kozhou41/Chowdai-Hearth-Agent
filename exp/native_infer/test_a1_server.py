"""Black-box CUDA and Windows IPC tests. Run python -B test_a1_server.py."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.dont_write_bytecode = True
from a0_fixtures import EXP, GOAL, Shard, encode
from verify_a0_parity import ABS_LIMIT, CHECKPOINTS, TARGET
from autostone_fast_inference import prepare_policy_rows, prepare_value_rows
from autostone_gpu_server import REQUEST_HEADER, SLIM_HEADER, control_rpc, frame, read_frame
import autostone_shm as shm
from test_autostone_shm import Client, assert_names_released
from test_autostone_tensor_shm import tensor_frame
from train_autostone import AutoConfig, DEFAULT_DOTNET, encode_events, gpu_server, load_checkpoint, save_checkpoint

EXE = TARGET / "release/autostone_server.exe"
WORKER = EXP / "bin/Release/net10.0/Experiment.dll"
BASE, SECOND, NEW = (CHECKPOINTS[name] for name in ("r12a-mild", "propB_v4_16x", "propA_16x_s44"))
TELEMETRY = """
    snapshot_ms validate_ms pack_ms queue_wait_ms batch_formation_ms gpu_submit_ms
    h2d_event_ms forward_event_ms d2h_event_ms host_completion_wait_ms mean_batch_rows
    p95_batch_rows fp32_retry_rows fp32_retry_batches nonfinite_rows eager_fallback_rows
    cuda_reserved_bytes cuda_allocated_bytes reload_ms
""".split()


def environment():
    return dict(
        PYTHONDONTWRITEBYTECODE="1", DOTNET_ROOT=str(DEFAULT_DOTNET.parent),
        TORCH_ROOT=os.getenv("TORCH_ROOT", str(Path(torch.__file__).parent)),
        CUDA_BIN=os.getenv("CUDA_BIN", str(Path(sys.prefix).parent / "hearthpilot_cu128_dev/Library/bin")),
    )


@contextmanager
def launched(*, native, fast=True):
    """Exercise the real training launcher and verify the child (including its exit)."""
    args = SimpleNamespace(port=0, device="cuda", bf16=False, compile=False, ipc="shm", shm_slots=4)
    if fast:
        vars(args).update(async_batch=True, padded_coarse=True, fast_dtype="fp16", fast_batch=1024,
                          fast_coalesce_us=100_000)
    original = subprocess.Popen
    children = []

    def observe(*a, **kw):
        children.append(original(*a, **kw))
        return children[-1]

    with ExitStack() as stack:
        with patch.dict(os.environ, environment()), patch.object(subprocess, "Popen", observe):
            if native:
                os.environ.pop("AUTOSTONE_NATIVE_SERVER", None)
            else:
                os.environ["AUTOSTONE_NATIVE_SERVER"] = "0"
            port = stack.enter_context(gpu_server(args, BASE, SECOND))
        child, = children
        prefix = [str(EXE)] if native else [sys.executable, "-u", str(EXP / "autostone_gpu_server.py")]
        assert list(map(str, child.args[:len(prefix)])) == prefix, child.args
        yield port, child.args[len(prefix):]
    assert child.returncode == 0, child.returncode


@contextmanager
def static_server(*flags, cache=TARGET / "export_cache", python=sys.executable):
    env = os.environ | environment()
    env["PATH"] = os.pathsep.join((str(Path(env["TORCH_ROOT"]) / "lib"), env["CUDA_BIN"], env["PATH"]))
    cmd = [EXE, "--port", "0", "--device", "cuda", "--ckpt0", BASE, "--static-weights", "--enable-shm",
           "--tie-margin", "0.00025", "--python-bin", python, "--export-cache-dir", cache, *flags]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, env=env) as child, ThreadPoolExecutor(1) as pool:
        try:
            ready = pool.submit(child.stdout.readline).result(timeout=120)
            assert re.fullmatch(rb"READY [1-9][0-9]*\r?\n", ready), ready
            port = int(ready.split()[1])
            yield port
            assert control_rpc(port, "shutdown") == {"ok": True}
            assert child.wait(timeout=10) == 0
        finally:
            if child.poll() is None:
                child.kill()


def tcp(port, payload):
    with socket.create_connection(("127.0.0.1", port), timeout=60) as sock, sock.makefile("rb") as reader:
        sock.sendall(frame(payload))
        return read_frame(reader)


def ring(port, slot=0, *, tensor=True):
    rpc = SimpleNamespace(server_address=("127.0.0.1", port))
    return closing(Client(rpc, slot, tensor=tensor, slots=4))


def wire_row(row, slim):
    buf = bytearray()

    def fields(*names):
        buf.extend(struct.pack("<i", len(row[names[0]])))
        for key in names:
            dtype = ("u1" if key in ("tok_zone", "tok_slot", "tok_comp_roles", "ev_meta") else
                     "<i2" if key == "act_info" else
                     "<f4" if key.endswith(("_counts", "_attrs", "_delta", "_flags")) else "<i4")
            buf.extend(np.asarray(row[key], dtype).tobytes())

    if slim:
        buf.append(3 if own_eot(row) else 1)
    buf.extend(row["dense"].tobytes())
    fields("deck", "deck_counts")
    fields("played", "played_counts")
    fields("tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles")
    if not slim:
        fields("ev_src", "ev_tgt", "ev_meta", "ev_delta")
    if "act_info" in row:
        fields("act_info", "act_ids", "act_flags")
    return buf


def own_eot(row):
    meta = row["ev_meta"]
    return len(meta) and tuple(meta[-1][:2]) == (6, 1)


def row_config(config):
    return AutoConfig(history_mode="none", eot_mask_version=config["eot_mask_version"],
                      mask_eot_dead_features=config["mask_eot_dead_features"])


def value_groups(vocab, cfg, count):
    groups = []
    with Shard(GOAL / "val_fair_part00.bin", privileged=False) as shard:
        for i in range(count):
            sample = shard.training_record(i)
            group = [encode({"State": sample["RootState"]}, vocab, cfg) |
                     encode_events(sample["RootEvents"][-256:], vocab)]
            group.extend(encode({"State": c["EndpointState"]}, vocab, cfg) |
                         encode_events(c["DeltaEvents"][-256:], vocab) for c in sample["Candidates"])
            groups.append(group)
    return groups


def real_inputs(config, slot=0):
    vocab = config["vocab"]
    cfg = row_config(config)
    fingerprint = config["slim_config_id"]

    def packet(op, rows):
        count = 0 if op in (1, 11) else len(rows) - int(op == 4)
        header = REQUEST_HEADER.pack(op, slot, count)
        if op > 10:
            header += SLIM_HEADER.pack(cfg.eot_mask_version, cfg.mask_eot_dead_features, fingerprint)
        return header + b"".join(wire_row(r, op > 10) for r in rows)

    with Shard(EXP / "runs/leap6/rollout256.bin", privileged=False) as shard:
        counts = shard.tables["Steps"]["Actions"][:, 1]
        eligible = np.flatnonzero((counts >= 2) & (counts <= 64))

        def step(index):
            return encode(shard._row("Steps", int(index), mapped=True), vocab, cfg, policy=True) | shm.EMPTY_HISTORY

        policy = [step(i) for i in eligible[np.linspace(0, len(eligible) - 1, 48, dtype=int)]]
        wide = step(counts.argmax())
        assert len(wide["act_info"]) > 64
    groups = value_groups(vocab, cfg, 12)
    delta = packet(4, groups[0])
    values = [row for group in groups for row in group]
    assert any(map(own_eot, values)) and not all(map(own_eot, values))
    ids = frozenset(config["global_strip_ids"])
    slim_p = prepare_policy_rows(policy, cfg, ids)
    slim_v = prepare_value_rows(values, cfg, config["tag406_id"], global_strip_ids=ids,
                                eot_strip_ids=frozenset(config["eot_strip_ids"]))
    tensor_p, offsets = tensor_frame(slim_p, cfg, fingerprint=fingerprint, slot=slot)
    tensor_v, indices = tensor_frame(slim_v, cfg, fingerprint=fingerprint, slot=slot)
    for i, row in enumerate(slim_v):
        tensor_v[indices["dense_meta"] + i] = 3 if own_eot(row) else 1
    packets = {1: packet(1, policy[:1]), 2: packet(2, values), 3: packet(3, policy), 4: delta,
               11: packet(11, slim_p[:1]), 12: packet(12, slim_v), 13: packet(13, slim_p),
               22: bytes(tensor_v), 23: bytes(tensor_p), "wide": packet(3, [wide])}
    # Extend a pre-masked real row to exercise each other wide dimension independently.
    for prefix in ("deck", "tok_"):
        row = {k: np.resize(v, (65, *v.shape[1:])) if k.startswith(prefix) else v for k, v in slim_p[0].items()}
        packets[prefix.rstrip("_") + "65"] = packet(13, [row])
    return packets, offsets


def predictions(port, packets, *, shared=False):
    """Use both ring sizes, or TCP for every non-tensor opcode."""
    outputs = {}
    with ExitStack() as stack:
        for tensor in (False, True):
            seq = 0
            client = None
            for op, payload in packets.items():
                if (op in (22, 23)) != tensor:
                    continue
                if shared or tensor:
                    if client is None:
                        client = stack.enter_context(ring(port, payload[1], tensor=tensor))
                    seq += 1
                    client.write(seq, payload)
                    result = client.read(seq)
                else:
                    result = tcp(port, payload)
                assert result and result[0] == (op if op in (4, 5) else 0), (op, result[:300])
                outputs[op] = result
    return outputs


def scores(payload, response):
    """Decode only the valid columns, including all actions of wide rows."""
    raw, _, n = REQUEST_HEADER.unpack_from(payload)
    op = raw % 10
    if op in (4, 5):
        assert response[0] == op, response[:300]
        assert len(response) == 1 + 8 * n + (12 * (n + 1) if op == 5 else 0)
        return np.frombuffer(response, "<f4", offset=1), []
    pos = 1
    if op != 1:
        assert struct.unpack_from("<i", response, 1) == (n,)
        pos = 5
    if op == 2:
        assert len(response) == pos + 4 * n
        return np.frombuffer(response, "<f4", offset=pos), []
    results, top = [], []
    for _ in range(n or 1):
        value, width = struct.unpack_from("<fi", response, pos)
        assert width > 0
        logits = np.frombuffer(response, "<f4", width, pos + 8)
        results.append(value)
        results.extend(logits)
        top.append((width, logits.argmax()))
        pos += 8 + width * 4
    assert pos == len(response)
    return np.asarray(results), top


def compare(label, packets, expected, actual):
    errors = {}
    hits = 0
    for key, payload in packets.items():
        ref, top = scores(payload, expected[key])
        got, predicted = scores(payload, actual[key])
        assert top == predicted, (label, key, top, predicted)
        if key == "wide":
            assert predicted[0][0] > 64
        hits += len(top)
        np.testing.assert_allclose(got, ref, rtol=0, atol=ABS_LIMIT, equal_nan=False, err_msg=f"{label} {key}")
        errors[str(key)] = float(np.max(np.abs(got - ref)))
        assert np.isfinite(errors[str(key)])
    top1 = f" top1={hits}/{hits}" if hits else ""
    print(f"{label}{top1} max_abs={json.dumps(errors)}", flush=True)


def paired_graphs(port, config, op, *, slot=0, oracle=None):
    """Four in-flight requests share one graph batch. Each has its own root and endpoint count."""
    groups = value_groups(config["vocab"], row_config(config), 4)
    packets = {}
    for n, group in enumerate(groups, 1):
        assert len(group) > n
        packets[n] = REQUEST_HEADER.pack(op, slot, n) + b"".join(wire_row(r, False) for r in group[:n + 1])
    control_rpc(port, "fast_sampling_stats", reset=True)
    with ring(port, slot, tensor=False) as client:
        for seq, packet in packets.items():
            client.write(seq, packet, signal=seq == len(packets))
        actual = {seq: client.read(seq) for seq in packets}
    stats = control_rpc(port, "fast_sampling_stats")[str(op)]
    assert stats["batch_sizes"] == {"10": 1}, stats
    assert stats["graph_batches"] == 1 and stats["graph_replays"] > 0 and stats["eager_batches"] == 0, stats
    assert stats["nonfinite_rows"] == stats["errors"] == 0, stats
    for seq, packet in packets.items():
        assert np.isfinite(scores(packet, actual[seq])[0]).all()
    if oracle is not None:
        # Independent Python requests catch misordered endpoints and cross-root clock metrics.
        expected = {seq: tcp(oracle, packet) for seq, packet in packets.items()}
        compare(f"merged op={op}", packets, expected, actual)


def csharp(port, tensor):
    control_rpc(port, "stats", reset=True)
    cmd = [DEFAULT_DOTNET, WORKER, "autostone-wire-verify", f"gpu:127.0.0.1:{port}/0"]
    if tensor:
        cmd.append("tensor")
    print(subprocess.list2cmdline(cmd), flush=True)
    started = monotonic()
    result = subprocess.run(cmd, capture_output=True, encoding="utf8", errors="replace",
                            env=os.environ | environment(), timeout=120)
    elapsed = monotonic() - started
    assert result.returncode == 0, (result.stderr, result.stdout)
    assert json.loads(result.stdout) == {"states": 36, "passed": True}
    stats = control_rpc(port, "stats", reset=True)
    counts = {int(k): v["calls"] for k, v in stats.items()}
    expected = {11: 1, 12: 1, 13: 1, 22: 1, 23: 2} if tensor else dict.fromkeys((1, 2, 3, 11, 12, 13), 1)
    assert counts == expected, counts
    assert all(v["mean_ms"] > 0 and v["p95_ms"] > 0 for v in stats.values())
    assert control_rpc(port, "stats") == {}
    print(f"C# tensor={tensor} {result.stdout.strip()} calls={counts} elapsed={elapsed:.3f}s", flush=True)


class SamplingServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.python, args = cls.enterClassContext(launched(native=False))
        cls.native, actual = cls.enterClassContext(launched(native=True))
        assert actual == args
        cls.config = control_rpc(cls.python, "vocab")
        cls.packets, cls.offsets = real_inputs(cls.config)

    def test_csharp_tensor(self):
        csharp(self.native, True)

    def test_multi_root_delta_graph(self):
        paired_graphs(self.native, self.config, 4, oracle=self.python)

    def test_empty_delta_graph(self):
        # Dense features followed by four zero counts (deck, played, tokens, events).
        empty = bytes(528)
        payload = REQUEST_HEADER.pack(4, 0, 1) + empty * 2
        group, = value_groups(self.config["vocab"], row_config(self.config), 1)
        # The second split has no tokens, but still needs the original cross-attention path.
        mixed = REQUEST_HEADER.pack(4, 0, 513) + empty + wire_row(group[1], False) + empty * 512
        packets = {"empty": payload, "mixed": mixed}
        control_rpc(self.native, "fast_sampling_stats", reset=True)
        ref, got = ({k: tcp(port, v) for k, v in packets.items()} for port in (self.python, self.native))
        compare("empty delta", packets, ref, got)
        stats = control_rpc(self.native, "fast_sampling_stats")["4"]
        self.assertEqual((stats["graph_batches"], stats["eager_batches"]), (3, 0))

    def test_reuse_delta_graph_slots(self):
        # Four full batches target the same tile. Change the root and rotate
        # the endpoints so overwriting either device buffer changes the reply.
        group, = value_groups(self.config["vocab"], row_config(self.config), 1)
        root, *ends = [wire_row(row, False) for row in group]
        packets = {}
        for seq in range(1, 5):
            struct.pack_into("<f", root, 0, seq * 0.25)
            packets[seq] = REQUEST_HEADER.pack(4, 0, 512) + root + b"".join(
                ends[(i + seq) % 2] for i in range(512))
        expected = {seq: tcp(self.python, packet) for seq, packet in packets.items()}
        control_rpc(self.native, "fast_sampling_stats", reset=True)
        with ring(self.native, tensor=False) as client:
            for seq, packet in packets.items():
                client.write(seq, packet, signal=seq == 4)
            actual = {seq: client.read(seq) for seq in (4, 2, 1, 3)}
        compare("reused delta slots", packets, expected, actual)
        stats = control_rpc(self.native, "fast_sampling_stats")["4"]
        self.assertEqual(stats["batch_sizes"], {"512": 4})
        self.assertEqual((stats["graph_batches"], stats["eager_batches"], stats["nonfinite_rows"]), (4, 0, 0))

    def test_differential_and_reload(self):
        control_rpc(self.native, "fast_sampling_stats", reset=True)
        for name, path in CHECKPOINTS.items():
            slot = int(path == SECOND)
            if path == NEW:
                for port in (self.python, self.native):
                    self.assertEqual(control_rpc(port, "reload", slot=0, path=str(NEW),
                                                 eot_mask_version=3, mask_eot_dead_features=True), {"ok": True})
                    self.addCleanup(control_rpc, port, "reload", slot=0, ckpt=str(BASE))
            wire = control_rpc(self.python, "vocab", slot=slot)
            info = control_rpc(self.native, "vocab", slot=slot)
            for key, value in wire.items():
                self.assertEqual(info[key], value, key)
            self.assertEqual(info["vocab_size"], len(wire["vocab"]))
            self.assertEqual((info["use_delta_head"], info["use_clock_head"], info["delta_arch"]), (True, False, 2))
            self.assertTrue(info["capabilities"]["tensor"])
            packets, _ = real_inputs(wire, slot)
            expected = predictions(self.python, packets)
            actual = predictions(self.native, packets)
            compare(name, packets, expected, actual)
            if path == BASE:
                self.assertEqual(actual, predictions(self.native, packets, shared=True))
        stats = control_rpc(self.native, "fast_sampling_stats", reset=True)
        for key in ("2", "3"):
            entry = stats[key]
            for field in TELEMETRY:
                self.assertTrue(np.isfinite(entry[field]) and entry[field] >= 0, field)
            for field in ("rows", "batches", "tensor_rows", "cuda_allocated_bytes", "forward_event_ms"):
                self.assertGreater(entry[field], 0, field)
            self.assertEqual(entry["errors"], 0)
        self.assertGreaterEqual(stats["3"]["eager_fallback_rows"], 3)
        self.assertEqual(control_rpc(self.native, "fast_sampling_stats"), {})

    def test_clock_and_bad_reload_preserve_old_generation(self):
        clock = b"\x05" + self.packets[4][1:]
        error = tcp(self.native, clock)
        self.assertIn(b"clock", error[1:].lower())
        self.assertEqual(error[:1], b"\x01")
        before = tcp(self.native, self.packets[1])
        with TemporaryDirectory(dir=TARGET) as tmp:
            path = Path(tmp) / "clock.pt"
            with self.assertRaises(RuntimeError):
                control_rpc(self.native, "reload", path=str(path))
            with self.assertRaises(RuntimeError):
                control_rpc(self.native, "reload", ckpt=str(BASE), eot_mask_version=2)
            # A valid checkpoint with an incompatible protocol must also fail on a populated slot.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(1234)
                model, vocab = load_checkpoint(BASE, "cpu", attach_clock_head=True)
                save_checkpoint(path, model, vocab)
            with self.assertRaises(RuntimeError):
                control_rpc(self.native, "reload", path=str(path))
            self.assertEqual(tcp(self.native, self.packets[1]), before)
            self.assertEqual(control_rpc(self.native, "vocab")["checkpoint_sha256"], self.config["checkpoint_sha256"])
            for port in (self.python, self.native):
                self.assertEqual(control_rpc(port, "reload", slot=2, ckpt=str(path)), {"ok": True})
            paired_graphs(self.native, self.config, 5, slot=2, oracle=self.python)
            # A split clock response must include each of the three root metrics only once.
            group, = value_groups(self.config["vocab"], row_config(self.config), 1)
            root, *endpoints = [wire_row(r, False) for r in group]
            count = 513
            payload = REQUEST_HEADER.pack(5, 2, count) + root + b"".join(
                endpoints[i % len(endpoints)] for i in range(count))
            control_rpc(self.native, "fast_sampling_stats", reset=True)
            packets = {5: payload}
            compare("split clock", packets, predictions(self.python, packets), predictions(self.native, packets))
            stats = control_rpc(self.native, "fast_sampling_stats")["5"]
            self.assertEqual(stats["batch_sizes"], {"512": 1, "1": 1})
            self.assertEqual((stats["graph_batches"], stats["eager_batches"]), (2, 0))

    def test_handshake_and_framing(self):
        for invalid in (dict(slot=True), dict(slot=255), dict(version=2), dict(slots=1), dict(slots=5), dict(tensor=1)):
            with self.assertRaises(RuntimeError):
                control_rpc(self.native, "shm_open", **invalid)
        for n in (2, 3, 4):
            info = control_rpc(self.native, "shm_open", slots=n, tensor=True)
            self.assertEqual(info["slots"], n)
            self.assertRegex(info["name"], r"^Local\\HearthPilot_\d+_[0-9a-f]{32}$")
        for size in (0, 64 * 1024 * 1024 + 1):
            with socket.create_connection(("127.0.0.1", self.native), timeout=3) as sock:
                sock.sendall(struct.pack(">I", size))
                self.assertEqual(sock.recv(1), b"")
        for bad in (self.packets[23], self.packets[1][:-1], self.packets[12] + b"x"):
            self.assertEqual(tcp(self.native, bad)[:1], b"\x01")

    def test_nonfinite_fp16_recovery(self):
        # Finite on the wire. One action overflows in half precision.
        payload = bytearray(self.packets[23])
        struct.pack_into("<f", payload, self.offsets["act_flags"], 1e6)
        control_rpc(self.native, "fast_sampling_stats", reset=True)
        expected, actual = (scores(payload, predictions(port, {23: payload})[23])
                            for port in (self.python, self.native))
        self.assertEqual(actual[1], expected[1])
        np.testing.assert_allclose(actual[0], expected[0], atol=ABS_LIMIT, rtol=1e-5, equal_nan=False)
        stats = control_rpc(self.native, "fast_sampling_stats")["3"]
        self.assertEqual(stats["nonfinite_rows"], 1)
        self.assertGreaterEqual(stats["fp32_retry_rows"], 1)
        self.assertGreaterEqual(stats["fp32_retry_batches"], 1)

    def test_oversize_slim_request(self):
        # One RPC spans two GPU submissions. Check the complete ordered response.
        source = self.packets[12]
        op, slot, count = REQUEST_HEADER.unpack_from(source)
        repeat = 1 + 1024 // count
        start = REQUEST_HEADER.size + SLIM_HEADER.size
        payload = (REQUEST_HEADER.pack(op, slot, repeat * count) +
                   source[REQUEST_HEADER.size:start] + source[start:] * repeat)
        control_rpc(self.native, "fast_sampling_stats", reset=True)
        packets = {op: payload}
        compare(f"split {repeat * count} rows", packets, predictions(self.python, packets),
                predictions(self.native, packets))
        sizes = control_rpc(self.native, "fast_sampling_stats")["2"]["batch_sizes"]
        self.assertEqual(sizes, {"1024": 1, str(repeat * count - 1024): 1})

    def test_largest_tensor_frame(self):
        cfg = AutoConfig(history_mode="none", eot_mask_version=3, mask_eot_dead_features=True)
        fingerprint = self.config["slim_config_id"]
        original = shm.decode_tensor(self.packets[23], cfg, len(self.config["vocab"]), fingerprint)
        # One maximum-width row makes the whole frame exceed the normal 16 MiB ring.
        widest = dict(original[0])
        for key, column in original[0].items():
            if key.startswith(("deck", "played", "tok_", "act_")):
                widest[key] = np.resize(column, (64, *column.shape[1:]))
        rows = [original[i % len(original)] for i in range(1023)] + [widest]
        frame, _ = tensor_frame(rows, cfg, fingerprint=fingerprint)
        self.assertEqual(len(frame), 24 + 1024 * (517 + 64 * (16 + 213 + 35)))
        self.assertGreater(len(frame), shm.CAPACITY)
        packets = {23: frame}
        compare(f"HPT1 {len(frame)} bytes", packets, predictions(self.python, packets),
                predictions(self.native, packets))

    def send_and_wait_for_snapshot(self, client, payload, seq=1):
        def snapshots():
            return control_rpc(self.native, "stats", snapshots=True)["snapshots"]

        start = snapshots()
        client.write(seq, payload)
        deadline = monotonic() + 2
        while snapshots() == start:
            self.assertLess(monotonic(), deadline)
        # The copy is complete but the coalescing deadline has not elapsed.
        start = (seq - 1) * client.cell_size
        self.assertEqual(client.mem[start:start+4], shm.REQUEST)

    def test_reload_on_live_lease(self):
        payload = self.packets[23]
        old = predictions(self.native, {23: payload})[23]
        # Slot 1 was initialized from SECOND, which shares slot 0's wire profile.
        new = predictions(self.native, {23: b"\x17\x01" + payload[2:]})[23]
        self.assertNotEqual(old, new)
        with ring(self.native) as client:
            self.send_and_wait_for_snapshot(client, payload)
            self.assertEqual(control_rpc(self.native, "reload", slot=0, path=str(SECOND)), {"ok": True})
            self.addCleanup(control_rpc, self.native, "reload", slot=0, path=str(BASE))
            client.write(2, payload)
            self.assertEqual(client.read(1), old)
            self.assertEqual(client.read(2), new)

    def test_snapshot_and_disconnect(self):
        payload = self.packets[23]
        expected = predictions(self.native, {23: payload})[23]
        with ring(self.native) as client:
            self.send_and_wait_for_snapshot(client, payload)
            struct.pack_into("<f", client.mem, shm.HEADER.size + self.offsets["dense"], np.nan)
            self.assertEqual(client.read(1), expected)
            self.send_and_wait_for_snapshot(client, payload, seq=2)
            client.lease.close()
        deadline = monotonic() + 3
        while True:
            try:
                shm._WinEvent(client.name + "_req", create=False).close()
            except OSError:
                break
            self.assertLess(monotonic(), deadline)
            sleep(.01)
        assert_names_released(client.name)
        self.assertEqual(predictions(self.native, {23: payload})[23], expected)

    def test_invalid_tensor_and_ring(self):
        raw, offsets = self.packets[23], self.offsets
        bad = [raw[:8], raw[:-1], raw + b"x"]
        for pos, fmt, x in (
            (1, "B", 1), (2, "H", 0), (2, "H", 1025), (6, "Q", 42), (16, "H", 65), (20, "4s", b"BAD!"),
            ("lengths", "B", 65), ("dense_meta", "B", 2), ("dense", "f", np.nan), ("deck", "i", -1),
            ("played_counts", "f", 1), ("tok_ids", "i", len(self.config["vocab"]) + 1), ("tok_zone", "B", 9),
            ("tok_comp_roles", "B", 8), ("act_mask", "B", 0), ("tok_mask", "B", 2), ("act_info", "h", 12),
            (offsets["act_info"] + 2, "h", 65), (offsets["act_flags"] + 16 * 2, "f", np.nan),
        ):
            data = bytearray(raw)
            struct.pack_into("<" + fmt, data, offsets.get(pos, pos), x)
            bad.append(data)
        with ring(self.native) as client:
            for seq, data in enumerate(bad, 1):
                client.write(seq, data)
                reply = client.read(seq)
                self.assertEqual(reply[:1], b"\x01", seq)
                self.assertTrue(reply[1:].decode())
            client.write(seq + 1, raw)
            self.assertEqual(client.read(seq + 1)[:1], b"\0")
        for invalid in (dict(size=0), dict(size=shm.TENSOR_CAPACITY + 1), dict(wire_seq=0)):
            with ring(self.native) as client:
                client.write(1, raw, **invalid)
                self.assertEqual(client.read(1)[:1], b"\x01")

    def test_cross_client_coalescing_reverse_reads(self):
        cfg = AutoConfig(history_mode="none", eot_mask_version=3, mask_eot_dead_features=True)
        fingerprint = self.config["slim_config_id"]
        rows = {op: shm.decode_tensor(self.packets[op], cfg, len(self.config["vocab"]), fingerprint)
                for op in (22, 23)}
        clients = 4
        ready = Barrier(clients)
        control_rpc(self.native, "fast_sampling_stats", reset=True)

        def tensor(op, indices):
            return tensor_frame([rows[op][index] for index in indices], cfg, fingerprint=fingerprint)[0]

        def run(i):
            # Each request has a distinct response. One event must drain all four cells.
            with ring(self.native) as client:
                ready.wait(timeout=10)
                for j in range(4):
                    client.write(j + 1, tensor(22 + j % 2, [i * 4 + j]), signal=j == 3)
                return {seq: client.read(seq) for seq in (4, 2, 3, 1)}

        with ThreadPoolExecutor(clients) as pool:
            results = list(pool.map(run, range(clients)))
        # Match FP16 graph shapes in the oracle by sending the same merged batches.
        packets, actual = {}, {}
        for op in (22, 23):
            indices = range(op - 22, 4 * clients, 2)
            packets[op] = tensor(op, indices)
            pieces = [results[i // 4][1 + i % 4] for i in indices]
            self.assertTrue(all(piece.startswith(struct.pack("<Bi", 0, 1)) for piece in pieces))
            actual[op] = struct.pack("<Bi", 0, len(pieces)) + b"".join(piece[5:] for piece in pieces)
        compare("concurrent", packets, predictions(self.python, packets), actual)
        stats = control_rpc(self.native, "fast_sampling_stats")
        for op in ("2", "3"):
            self.assertEqual(stats[op]["tensor_rows"], 2 * clients)
            self.assertGreater(stats[op]["mean_batch_rows"], 1)


class EagerServer(unittest.TestCase):
    def test_overlap_streams_delta_reuse(self):
        results = {}
        for overlap in (0, 1):
            with static_server("--fast-sampling", "--fast-batch=32", "--shm-slots=4",
                               "--overlap-streams", str(overlap)) as port:
                config = control_rpc(port, "vocab")
                group, = value_groups(config["vocab"], row_config(config), 1)
                root, a, b = [wire_row(row, False) for row in group[:3]]
                # Four full batches reuse one tile. Vary the endpoint order in each batch.
                ends = b"".join(b if (i + shift) % 4 == 0 else a for shift in range(4) for i in range(32))
                packets = {4: REQUEST_HEADER.pack(4, 0, 128) + root + ends}
                results[overlap] = predictions(port, packets, shared=True)
                stats = control_rpc(port, "fast_sampling_stats")["4"]
                self.assertEqual(stats["batch_sizes"], {"32": 4})
                self.assertEqual(stats["graph_replays"], 4)
                self.assertIn(stats["captures"], range(1, 2 + overlap))
        compare("overlap-streams 0 vs 1", packets, results[0], results[1])

    def test_fp16_delta_graph(self):
        with static_server("--fast-sampling", "--fast-delta-dtype", "fp16",
                           "--shm-slots=4", "--fast-coalesce-us=100000") as port:
            paired_graphs(port, control_rpc(port, "vocab"), 4)

    def test_export_cache_policy_cache_and_shutdown_drain(self):
        with TemporaryDirectory(dir=TARGET) as cache:
            flags = ("--fast-sampling", "--fast-dtype=fp32", "--fast-batch=32", "--policy-cache",
                     "--shm-slots=4", "--fast-coalesce-us=50000", "--eot-mask-version=3")
            with static_server(*flags, cache=cache) as port:
                wire = control_rpc(port, "vocab")
                frames, _ = real_inputs(wire)
                self.assertFalse(control_rpc(port, "shm_open", tensor=True)["tensor"])
                header = REQUEST_HEADER.size + SLIM_HEADER.size
                row = frames[11]
                pair = REQUEST_HEADER.pack(13, 0, 2) + row[REQUEST_HEADER.size:header] + row[header:] * 2
                batch = tcp(port, pair)
                single = tcp(port, row)
                self.assertEqual(single[0], 0)
                self.assertEqual(batch, struct.pack("<Bi", 0, 2) + single[1:] * 2)
                stats = control_rpc(port, "fast_sampling_stats")["3"]
                self.assertEqual((stats["policy_cache_within"], stats["policy_cache_hits"],
                                  stats["policy_cache_full_batches"]), (1, 1, 1))
                expected = tcp(port, frames[12])
            # A cache hit requires neither a Python startup nor the original exporter process.
            with static_server(*flags, cache=cache, python=Path(cache) / "absent.exe") as port:
                self.assertEqual(wire, control_rpc(port, "vocab"))
                client = self.enterContext(ring(port, tensor=False))
                idle = self.enterContext(socket.create_connection(("127.0.0.1", port), timeout=5))
                idle.sendall(b"\0\0")
                client.write(1, frames[12])
            self.assertEqual(client.read(1), expected)
            self.assertEqual(client.lease.recv(1), b"")
            self.assertEqual(idle.recv(1), b"")

    def test_static_eager_differential_shutdown(self):
        with launched(native=False, fast=False) as (python, _):
            frames, _ = real_inputs(control_rpc(python, "vocab"))
            packets = {k: v for k, v in frames.items() if k not in (22, 23)}
            expected = predictions(python, packets)
        with static_server() as port:
            self.assertTrue(control_rpc(port, "vocab")["static_weights"])
            with self.assertRaisesRegex(RuntimeError, "static-weights"):
                control_rpc(port, "reload", ckpt=str(NEW))
            info = control_rpc(port, "shm_open", tensor=True)
            self.assertEqual((info["capacity"], info["tensor"]), (shm.CAPACITY, False))
            compare("eager r12a-mild", packets, expected, predictions(port, packets))
            csharp(port, False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
