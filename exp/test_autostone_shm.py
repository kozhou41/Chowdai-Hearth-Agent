"""SHM transport, strict wire validation and native packed-row parity."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
import socket
import struct
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np
import pytest
import torch

import autostone_fast_inference as fast
import autostone_gpu_server as server
import autostone_native_validate as native
import autostone_shm as shm
from test_autostone_native_validate import VOCAB, NO_HISTORY, cpu_graph, payload as make_frame, python_pack
from test_autostone_slim_wire import make_slot, slim_row
from test_autostone_fast_inference import CUDA_BF16


windows = pytest.mark.skipif(os.name != "nt", reason="Win32 named shared memory")
packed = pytest.mark.skipif(not hasattr(native._native, "decode_slim"), reason="Build native validator v5")


@packed
@pytest.mark.parametrize("policy", [True, False])
def test_packed_rows_match_frame_reader_and_pinned_layout(policy):
    _, vocab, cfg, *_ = make_slot()
    tail = {} if policy else {"actions": b"", "action_flags": b""}
    payload = b"abc" + slim_row(**tail) + slim_row(flags=b"\x03", deck=bytes(4), **tail)
    rows = shm.decode_slim(payload, 3, 2, policy, cfg, len(vocab))
    reader = server.FrameReader(payload, 3, policy_keys=policy, slim=True)
    reference = []
    for i, row in enumerate(rows):
        ref = reader.state(cfg.dense_dim, cfg.tok_attr_dim, cfg.max_comp)
        if policy:
            reader.actions(ref)
            assert row.policy_key == reader.policy_keys[i]
        reference.append(ref)
        assert row.widths == (1 - i, 1, 1, int(policy))
        assert row.get("missing", 42) == 42
        for key, value in ref.items():
            if key.startswith("_"):
                assert row[key] is value
            else:
                view = row[key]
                assert view.dtype == value.dtype and view.shape == value.shape
                assert view.tobytes() == value.tobytes() and view.base is payload
                with pytest.raises(ValueError):
                    view.setflags(write=True)
    shape = (4, 32, 32, 32 if policy else 0)
    graph = cpu_graph(cfg, shape)
    expected = python_pack(graph, reference)
    for mixed in (rows, [rows[0], reference[1]]):
        graph.host_bytes.fill(0xFA)
        assert native.try_validate(mixed, cfg, len(vocab), policy) is True
        assert native.try_pack(mixed, cfg, shape, graph.host_bytes, graph.views) is True
        assert graph.host_bytes.tobytes() == expected
    with pytest.raises(ValueError, match="vocabulary"):
        native.try_validate(rows, cfg, len(vocab) - 1, policy)
    with pytest.raises(ValueError, match="slot"):
        native.try_validate(rows, cfg, len(vocab), policy, 255)
    with pytest.raises(ValueError):
        shm.decode_slim(bytearray(payload), 3, 2, policy, cfg, len(vocab))


@packed
def test_512_packed_policy_rows_unaligned_and_short_frames():
    cfg = NO_HISTORY
    raw = make_frame(cfg, True, [(24, 0, 12, 18, 9), (0, 0, 0, 0, 0), (28, 0, 16, 32, 32)])
    reader = server.FrameReader(raw, 4)
    reference, bodies = [], []
    for i in range(3):
        start = reader.offset
        row = reader.state(cfg.dense_dim, cfg.tok_attr_dim, cfg.max_comp)
        actions = reader.offset
        reader.actions(row)
        reference.append(row)
        bodies.append(b"\x01" + raw[start:actions - 4] + raw[actions:reader.offset])
    payload = b"".join((bodies * 171)[:512])
    rows = shm.decode_slim(payload, 0, 512, True, cfg, VOCAB)
    shape = (512, 32, 28, 16)
    graph = cpu_graph(cfg, shape)
    expected = python_pack(graph, (reference * 171)[:512])
    graph.host_bytes.fill(0xFA)
    assert native.try_pack(rows, cfg, shape, graph.host_bytes, graph.views) is True
    assert graph.host_bytes.tobytes() == expected
    assert not rows[0]["dense"].flags.aligned
    for end in range(len(bodies[0])):
        with pytest.raises(ValueError):
            shm.decode_slim(bodies[0][:end], 0, 1, True, cfg, VOCAB)


@packed
def test_cpu_forward_and_policy_cache_match_tcp():
    worker = server.InferenceWorker("cpu", False, False, fast_sampling=True, policy_cache=True)
    worker.slots[0] = make_slot()
    try:
        with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
            handler = object.__new__(server.Handler)
            handler.server = rpc
            policy = header(rpc, 0) + slim_row()
            single = header(rpc, 0, 11, 0) + slim_row()
            value = header(rpc, 0, 12) + slim_row(actions=b"", action_flags=b"")
            with patch.object(server.FrameReader, "state", side_effect=AssertionError):
                packed_policy = handler.infer(policy, shm=True).result()
                assert handler.infer(single, shm=True).result() == b"\x00" + packed_policy[5:]
                packed_value = handler.infer(value, shm=True).result()
            assert handler.infer(policy) == packed_policy
            assert handler.infer(value) == packed_value
            assert worker.sampling_stats(detailed=True)[3]["policy_cache_hits"] == 1
    finally:
        worker.close()


class Client:
    """A second implementation of the C# client's cell ownership rules."""

    def __init__(self, rpc, slot, *, tensor=False, slots=2):
        with ExitStack() as stack:
            self.lease = stack.enter_context(socket.create_connection(rpc.server_address, timeout=5))
            request = {"op": "shm_open", "slot": slot, "version": 1}
            if tensor:
                request["tensor"] = True
            self.lease.sendall(server.frame(b"\x00" + json.dumps(request).encode()))
            with self.lease.makefile("rb") as stream:
                info = json.loads(server.read_frame(stream)[1:])
            assert "error" not in info, info
            self.capacity = shm.TENSOR_CAPACITY if tensor else shm.CAPACITY
            self.slots = slots
            self.cell_size = shm.HEADER.size + self.capacity
            assert info["version"] == 1 and info["capacity"] == self.capacity
            assert info["slots"] == slots and info["tensor"] == tensor
            self.name = info["name"]
            self.mem = stack.enter_context(mmap.mmap(-1, slots * self.cell_size, tagname=self.name))
            self.req = shm._WinEvent(self.name + "_req", create=False)
            stack.callback(self.req.close)
            self.resp = shm._WinEvent(self.name + "_resp", create=False)
            stack.callback(self.resp.close)
            self.close = stack.pop_all().close

    def write(self, seq, payload, *, magic=shm.REQUEST, size=None, wire_seq=None, signal=True):
        offset = ((seq - 1) % self.slots) * self.cell_size
        assert self.mem[offset:offset + 4] == shm.EMPTY
        body = offset + shm.HEADER.size
        self.mem[body:body + len(payload)] = payload
        struct.pack_into("<QI", self.mem, offset + 4, seq if wire_seq is None else wire_seq,
                         len(payload) if size is None else size)
        self.mem[offset:offset + 4] = magic
        if signal:
            self.req.signal()

    def read(self, seq):
        offset = ((seq - 1) % self.slots) * self.cell_size
        deadline = monotonic() + 5
        while self.mem[offset:offset + 4] != shm.RESPONSE:
            assert monotonic() < deadline, f"response timeout seq={seq}"
            self.resp.wait(100)
        _, incoming, size = shm.HEADER.unpack_from(self.mem, offset)
        assert incoming == seq and 0 < size <= self.capacity
        body = offset + shm.HEADER.size
        result = self.mem[body:body + size]
        self.mem[offset:offset + 4] = shm.EMPTY
        return result


@pytest.fixture
def rpc():
    worker = server.InferenceWorker("cpu", False, False, fast_sampling=True)
    worker.slots.update({0: make_slot(), 1: make_slot(version=2)})

    def fixed(self, model, vocab_size, cfg, opcode, original, rows, *args, **kwargs):
        values = [row["dense"][0] + cfg.eot_mask_version for row in rows]
        return (values if opcode == 2 else
                [(value, np.full(len(row["act_info"]), -value, np.float32))
                 for row, value in zip(rows, values)])

    try:
        with patch.object(server.InferenceWorker, "_predict_prepared", side_effect=fixed), \
                server.AutoServer(("127.0.0.1", 0), worker, enable_shm=True) as rpc:
            thread = Thread(target=rpc.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                yield rpc
            finally:
                rpc.shutdown()
                thread.join()
    finally:
        worker.close()


def header(rpc, slot, op=13, count=1):
    cfg = rpc.control({"op": "vocab", "slot": slot})
    return server.REQUEST_HEADER.pack(op, slot, count) + server.SLIM_HEADER.pack(
        cfg["eot_mask_version"], cfg["mask_eot_dead_features"], cfg["slim_config_id"])


@CUDA_BF16
def test_shm_and_tcp_exclusive_double_buffer_staging(monkeypatch):
    worker = server.InferenceWorker("cuda", True, False, fast_sampling=True, fast_batch=32,
                                    async_batch=True, coarse_buckets=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model, *metadata = make_slot()
    worker.slots[0] = model.to("cuda"), *metadata
    started, release = Event(), Event()
    replay = fast._Graph.replay

    def gate(graph, tiles):
        replay(graph, tiles)
        started.set()
        assert release.wait(10)

    try:
        with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
            handler = object.__new__(server.Handler)
            handler.server = rpc
            h = header(rpc, 0, 13, 32)
            payloads = [h + slim_row(dense=np.full(128, i, dtype="<f4").tobytes()) * 32 for i in range(3)]
            reference = [bytes(handler.infer(frame)) for frame in payloads]
            assert len(set(reference)) == 3
            assert worker.sampling_stats(reset=True, detailed=True)[3]["staged_rows"] == 96
            monkeypatch.setattr(fast._Graph, "replay", gate)
            first = handler.infer(payloads[0], shm=True)
            assert started.wait(10)
            second = handler.infer(payloads[1], shm=True)
            assert worker.staging.empty()
            third = handler.infer(payloads[2], shm=True)
            release.set()
            assert [job.result() for job in (first, second, third)] == reference
            stats = worker.sampling_stats(detailed=True)[3]
            assert stats["graph_replays"] == stats["graph_syncs"] == 3
            assert stats["staged_rows"] == 64 and worker.staging.full()
    finally:
        release.set()
        worker.close()


def wait_closed(rpc):
    deadline = monotonic() + 3
    while rpc.channels:
        assert monotonic() < deadline
        sleep(.01)


def assert_names_released(name):
    for suffix in ("_req", "_resp"):
        with pytest.raises(OSError):
            shm._WinEvent(name + suffix, create=False)
    # mmap(..., tagname=...) would re-create a missing mapping. Open only.
    open_mapping = shm.kernel.OpenFileMappingW
    open_mapping.argtypes = (shm.wt.DWORD, shm.wt.BOOL, shm.wt.LPCWSTR)
    open_mapping.restype = shm.wt.HANDLE
    handle = open_mapping(4, False, name)  # FILE_MAP_READ
    if handle:
        shm.kernel.CloseHandle(handle)
        pytest.fail("Named mapping survived channel teardown")


@windows
def test_control_lease_and_invalid_handshakes(rpc):
    port = rpc.server_address[1]
    for request in ({"slot": 2}, {"slot": -1}, {"slot": True}, {"slot": 1, "version": 2}):
        with pytest.raises(RuntimeError):
            server.control_rpc(port, "shm_open", **request)
    assert not rpc.channels
    client = Client(rpc, 0)
    try:
        client.lease.close()  # A crash releases the server end, even with outstanding client mappings.
        wait_closed(rpc)
    finally:
        client.close()
    assert_names_released(client.name)
    rpc.enable_shm = False
    with pytest.raises(RuntimeError, match="enable-shm"):
        server.control_rpc(port, "shm_open")


@windows
def test_server_shutdown_releases_live_channel(rpc):
    client = Client(rpc, 1)
    try:
        rpc.shutdown()
        rpc.server_close()
        wait_closed(rpc)
        assert client.lease.recv(1) == b""
    finally:
        client.close()
    assert_names_released(client.name)


@windows
def test_second_cell_submits_before_first_finishes_and_publishes_in_order(rpc):
    queued = Event()
    futures = []

    def enqueue(*args):
        futures.append(Future())
        if len(futures) == 2:
            queued.set()
        return futures[-1]

    client = Client(rpc, 0)
    try:
        with patch.object(rpc.worker, "enqueue", side_effect=enqueue):
            row = slim_row()
            client.write(1, header(rpc, 0, 12) + row[:-38], signal=False)
            client.write(2, header(rpc, 0, 13) + row)
            assert queued.wait(3)
            futures[1].set_result([(2, np.array([3], np.float32))])
            assert not client.resp.wait(30)
            futures[0].set_result([1])
            assert client.read(1) == struct.pack("<Bif", 0, 1, 1)
            assert client.read(2) == struct.pack("<Bifif", 0, 1, 2, 1, 3)
    finally:
        client.close()


@windows
def test_two_cells_one_notification_and_concurrent_slots(rpc):
    def exercise(index):
        slot = index % 2
        client = Client(rpc, slot)
        try:
            policy = header(rpc, slot)
            value = header(rpc, slot, 12, 2)
            for seq in range(1, 50, 2):
                x = index * 100 + seq
                row = slim_row(dense=struct.pack("<f", x) + bytes(127 * 4))
                client.write(seq, policy + row, signal=False)
                client.write(seq + 1, value + row[:-38] * 2)
                result = x + 3 - slot
                assert client.read(seq) == struct.pack("<Bifif", 0, 1, result, 1, -result)
                assert client.read(seq + 1) == struct.pack("<Biff", 0, 2, result, result)
        finally:
            client.close()

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(exercise, range(6)))
    wait_closed(rpc)
    assert rpc.counts == {13: 150, 12: 150}
    assert all(not stat["errors"] for stat in rpc.worker.sampling_stats().values())


@windows
@pytest.mark.parametrize("bad", [dict(magic=b"BAD!"), dict(wire_seq=2), dict(wire_seq=0),
                                 dict(size=shm.CAPACITY + 1), dict(size=0)])
def test_bad_cell_header_terminates_channel(rpc, bad):
    client = Client(rpc, 0)
    try:
        client.write(1, header(rpc, 0) + slim_row(), **bad)
        assert client.read(1).startswith(b"\x01")
        assert not rpc.counts
        wait_closed(rpc)
    finally:
        client.close()


@windows
def test_missing_first_cell_terminates_channel(rpc):
    client = Client(rpc, 0)
    try:
        client.write(2, header(rpc, 0) + slim_row())
        wait_closed(rpc)
        assert not rpc.counts
    finally:
        client.close()


@windows
def test_legacy_wire_checks_floats_counts_and_event_bounds(rpc):
    client = Client(rpc, 0)
    base = server.REQUEST_HEADER.pack(3, 0, 1)
    event = struct.pack("<iii5B6f", 1, 1, 1, 0, 0, 0, 0, 0, *([0.] * 6))

    def legacy(history=event, **overrides):
        row = slim_row(**overrides)
        return base + row[1:-38] + history + row[-38:]

    bad = [legacy(dense=struct.pack("<f", np.inf) + bytes(127 * 4)),
           legacy(action_flags=struct.pack("<4f", 0, 0, np.nan, 0)),
           legacy(deck=struct.pack("<i", 65536)), legacy(actions=struct.pack("<i5h2i", 65536, *([0] * 7))),
           legacy(history=event[:-4] + struct.pack("<f", -np.inf)),
           legacy(history=struct.pack("<i", 257)),
           legacy(history=event[:12] + b"\xff" + event[13:]),
           legacy(history=event[:4] + struct.pack("<i", 7) + event[8:])]
    try:
        for seq, payload in enumerate(bad, 1):
            client.write(seq, payload)
            assert client.read(seq).startswith(b"\x01")
        rpc.worker._predict_prepared.assert_not_called()
        client.write(seq + 1, legacy())
        assert client.read(seq + 1).startswith(b"\x00")
    finally:
        client.close()


@windows
@pytest.mark.parametrize("use_native", [False, pytest.param(True, marks=packed)])
def test_invalid_payload_never_reaches_model_and_next_cell_recovers(rpc, use_native):
    client = Client(rpc, 0)
    valid = header(rpc, 0)
    bad_rows = [slim_row()[:-1], slim_row() + b"\x00", slim_row(flags=b"\x02"),
                slim_row(deck=struct.pack("<iif", 1, 7, 1)), slim_row(roles=b"\x09" + bytes(5)),
                slim_row(dense=struct.pack("<f", np.nan) + bytes(127 * 4)),
                slim_row(action_flags=struct.pack("<4f", 0, 1, 2, np.inf)),
                slim_row(actions=struct.pack("<i5h2i", 1, 11, 0, 2, 0, 0, 6, 0))]
    bad_rows.extend(slim_row(**{key: struct.pack("<i", count)})
                    for key, count in (("deck", -1), ("deck", 65536), ("played", 65536),
                                       ("tokens", 32768), ("actions", 65536)))
    invalid = [b"\x00", header(rpc, 1) + slim_row(), header(rpc, 0, 13, 0) + slim_row(),
               header(rpc, 0, 11, 1) + slim_row(), header(rpc, 0, 12, 65535) + slim_row(),
               valid[:6] + bytes(8) + slim_row(), *(valid + row for row in bad_rows)]
    try:
        with patch.object(native, "_native", native._native if use_native else None):
            for seq, payload in enumerate(invalid, 1):
                client.write(seq, payload)
                assert client.read(seq).startswith(b"\x01"), seq
            rpc.worker._predict_prepared.assert_not_called()
            client.write(seq + 1, valid + slim_row())
            assert client.read(seq + 1) == struct.pack("<Bifif", 0, 1, 3, 1, -3)
    finally:
        client.close()


@windows
@pytest.mark.parametrize("use_native", [False, pytest.param(True, marks=packed)])
def test_slim_shm_folds_second_half_for_legacy_slot(rpc, use_native):
    client = Client(rpc, 0)
    try:
        with patch.object(native, "_native", native._native if use_native else None):
            client.write(1, header(rpc, 0) + slim_row(roles=b"\x08" + bytes(5)))
            assert client.read(1).startswith(b"\x00")
            prepared = rpc.worker._predict_prepared.call_args.args[6]
            assert prepared[0]["tok_comp_roles"][0, 0] == 2
    finally:
        client.close()


@windows
def test_close_during_inference_releases_names_and_preserves_snapshot():
    entered = Event()
    release = Event()
    seen = []

    def delayed(payload):
        entered.set()
        release.wait(5)
        seen.append(payload)
        return b"\x00"

    channel = shm.ShmChannel(delayed, 0)
    channel.start()
    payload = server.REQUEST_HEADER.pack(3, 0, 1)
    try:
        with mmap.mmap(-1, 2 * shm.CELL_SIZE, tagname=channel.info["name"]) as mem:
            mem[:20] = shm.HEADER.pack(shm.REQUEST, 1, 4) + payload
            channel._req.signal()
            assert entered.wait(3)
            mem[16:20] = b"late"
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda _: channel.close(), range(2)))
        assert_names_released(channel.info["name"])
    finally:
        release.set()
        channel.close()
    assert seen == [payload] and not channel._thread.is_alive()
