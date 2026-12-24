"""Leap 5. Exercise both sides of HPT1 and the real sampling graph cache."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
import struct
import subprocess
from threading import Barrier, Thread
from unittest.mock import patch

import numpy as np
import pytest
import torch

import autostone_fast_inference as fast
import autostone_gpu_server as server
import autostone_native_validate as native
import autostone_shm as shm
from test_autostone_fast_inference import CFG, CUDA_BF16, VOCAB_SIZE, make_model, make_row
from test_autostone_shm import Client, assert_names_released, wait_closed, windows
from test_autostone_slim_wire import CHECKPOINT, WORKER, make_slot
from train_autostone import DEFAULT_DOTNET, EXP, pack_states

dotnet = pytest.mark.skipif(not (WORKER.is_file() and DEFAULT_DOTNET.is_file()), reason="Build Experiment first")
real = pytest.mark.skipif(not CHECKPOINT.is_file(), reason="Local r12a-mild checkpoint required")


def tensor_frame(rows, cfg=CFG, *, fingerprint=42, slot=0):
    """Construct a wire image independently of the production C# writer."""
    policy = "act_info" in rows[0]
    lens = fast._lengths(rows, policy)
    deck, played, tokens, actions = lens.max(axis=0)
    dims = len(rows), max(deck, played), tokens, actions
    payload = bytearray(shm.TENSOR_HEADER.pack(23 if policy else 22, slot, len(rows), cfg.eot_mask_version,
                                               cfg.mask_eot_dead_features, fingerprint, *dims[1:], shm.TENSOR_MAGIC))
    offsets = {}
    for name, dtype, shape in shm.tensor_fields(cfg, *dims):
        values = np.zeros(shape, dtype)
        if name == "lengths":
            values[:] = lens
        elif name == "dense_meta":
            values.fill(1)
        elif name.endswith("_mask"):
            values[:] = np.arange(shape[1]) < lens[:, 2 if name == "tok_mask" else 3, None]
        elif values.size:
            for i, row in enumerate(rows):
                values[i, :len(row[name])] = row[name]
        offsets[name] = len(payload)
        payload.extend(values.tobytes())
    return payload, offsets


@pytest.mark.parametrize("role_vocab, expected", [(8, 2), (9, 8)])
def test_tensor_second_half_role_uses_checkpoint_vocab(role_vocab, expected):
    cfg = replace(CFG, comp_role_vocab=role_vocab)
    row = make_row(3, 2)
    row["tok_comp_roles"][0, 0] = 8
    payload, offsets = tensor_frame([row], cfg)
    assert shm.decode_tensor(payload, cfg, VOCAB_SIZE, 42)[0]["tok_comp_roles"][0, 0] == expected
    assert payload[offsets["tok_comp_roles"]] == 8
    payload[offsets["tok_comp_roles"]] = 9
    with pytest.raises(ValueError, match="Invalid token component role"):
        shm.decode_tensor(payload, cfg, VOCAB_SIZE, 42)


@contextmanager
def serving(worker):
    try:
        with server.AutoServer(("127.0.0.1", 0), worker, enable_shm=True) as rpc:
            thread = Thread(target=rpc.serve_forever, args=(.02,), daemon=True)
            thread.start()
            try:
                yield rpc, f"gpu:127.0.0.1:{rpc.server_address[1]}/0"
            finally:
                rpc.shutdown()
                thread.join()
    finally:
        worker.close()


@windows
@dotnet
@pytest.mark.parametrize("version", [1, 2, 3, pytest.param(None, marks=[CUDA_BF16, real])])
def test_csharp_tensor_matches_slim_inputs_and_logits(version):
    device = "cpu" if version else "cuda"
    worker = server.InferenceWorker(device, False, False, fast_sampling=True, fast_batch=1024, async_batch=True,
                                    padded_coarse=True, fast_dtype="bf16" if version else "fp16", shm_slots=4)
    expected = {}
    predict = worker.predict

    def compare(model, vocab_size, cfg, op, rows, **kwargs):
        key = (op != 2, len(rows))
        if isinstance(rows, shm.TensorBatch):
            reference = expected.pop(key)
            for i, ref in enumerate(reference):
                assert rows.dense_meta[i] == 1 + 2 * ref["_is_own_eot"]
                row = rows[i]
                for name, array in ref.items():
                    if not name.startswith(("_", "ev_")):
                        assert row[name].astype(array.dtype).tobytes() == array.tobytes(), name
        else:
            expected[key] = rows
        return predict(model, vocab_size, cfg, op, rows, **kwargs)

    worker.predict = compare
    with serving(worker) as (rpc, url):
        if version:
            worker.slots[0] = make_slot(version)
        else:
            worker.reload(0, CHECKPOINT)
        run = subprocess.run([DEFAULT_DOTNET, WORKER, "autostone-wire-verify", url, "tensor"],
                             capture_output=True, encoding="utf8", errors="replace", timeout=100)
        assert run.returncode == 0, run.stderr
        assert json.loads(run.stdout) == {"states": 36, "passed": True}
        assert not expected and rpc.counts == {11: 1, 12: 1, 13: 1, 22: 1, 23: 2}
        if not version:
            stats = worker.sampling_stats(detailed=True)
            assert stats[2]["tensor_rows"] == 36 and stats[3]["tensor_rows"] == 37
            assert sum(d["fallback_rows"] for d in stats.values()) == 0


def test_header_lengths_bounds_masks_and_snapshot():
    raw, offsets = tensor_frame([make_row(4, 3), make_row(1, 2)])
    batch = shm.decode_tensor(raw, CFG, VOCAB_SIZE, 42)
    original = bytes(raw)
    raw[:] = bytes(len(raw))
    np.testing.assert_array_equal(batch.columns["dense"][0], make_row(4)["dense"])
    for key, fmt, value in [
        (0, "B", 21), (2, "H", 0), (2, "H", 1025), (4, "B", 2), (6, "Q", 41),
        (14, "H", 65), (16, "H", 65), (18, "H", 65), (20, "4s", b"BAD!"),
        ("dense_meta", "B", 2), ("lengths", "B", 3), ("dense", "f", np.inf),
        ("deck", "i", -1), ("played", "i", VOCAB_SIZE + 1), ("deck_counts", "f", np.nan),
        ("tok_zone", "B", 9), ("tok_ids", "i", -1), ("tok_comp_ids", "i", VOCAB_SIZE + 1),
        ("tok_comp_roles", "B", 9), ("tok_attrs", "f", np.nan), ("tok_mask", "B", 2),
        ("act_info", "h", 12), (offsets["act_info"] + 2, "h", 5), ("act_ids", "i", -1),
        ("act_flags", "f", -np.inf), ("act_mask", "B", 0),
    ]:
        raw[:] = original
        struct.pack_into("<" + fmt, raw, offsets.get(key, key), value)
        with pytest.raises(ValueError):
            shm.decode_tensor(raw, CFG, VOCAB_SIZE, 42)
    for bad in (original[:8], original[:-1], original + b"0"):
        with pytest.raises(ValueError):
            shm.decode_tensor(bad, CFG, VOCAB_SIZE, 42)
    with pytest.raises(ValueError):
        shm.decode_tensor(original, CFG, VOCAB_SIZE, 42, expected=(23, 1, 2))


def test_padded_outliers_and_stable_options():
    rows = [make_row(1, 1), make_row(65, 2), make_row(2, 65), make_row(28, 21), make_row(1, 3)]
    rows[3]["deck"] = np.ones(64, np.int32)
    rows[4]["played"] = np.ones(65, np.int32)
    assert list(fast._partitions(rows, True, None, padded_coarse=True)) == [
        ((4, 64, 64, 64), [0, 3]), (None, [1, 2, 4])]
    for options in (dict(padded_coarse=True), dict(fast_dtype="fp16")):
        with pytest.raises(ValueError, match="stable-sampling"):
            server.InferenceWorker("cuda", True, False, fast_sampling=True, stable_sampling=True, **options)


def test_merged_wire_buffers_clear_prior_padding_and_preserve_order():
    def decode(rows):
        return shm.decode_tensor(tensor_frame(rows)[0], CFG, VOCAB_SIZE, 42)

    small, wide = make_row(12, 3), make_row(44, 32)
    buffers = {}
    shm.TensorBatch.concat([decode([wide]), decode([wide])], buffers=buffers)
    for rows in ([small, wide], [wide, small], [small, small]):
        merged = shm.TensorBatch.concat([decode([row]) for row in rows], buffers=buffers)
        expected = decode(rows)
        for key, values in expected.columns.items():
            np.testing.assert_array_equal(merged.columns[key], values)


@pytest.mark.skipif(not hasattr(native._native, "try_gather"), reason="Optional v6 native extension required")
@pytest.mark.parametrize("policy", [False, True])
def test_native_gather_matches_numpy_and_rejects_unsafe_inputs(policy):
    rows = [make_row(t, a if policy else None) for t, a in [(19, 4), (39, 23)] * 64 + [(58, 51)]]
    raw, _ = tensor_frame(rows)
    empty = torch.empty
    with patch.object(torch, "empty", side_effect=lambda *a, **kw: empty(*a, **(kw | {"pin_memory": False}))):
        tiles = fast.StagingSlot()
    for payload in (bytes(raw), memoryview(raw)):
        batch = shm.decode_tensor(payload, CFG, VOCAB_SIZE, 42, staging=tiles)
        with patch.object(fast, "try_gather", return_value=NotImplemented):
            fast.stage_coarse_batch(tiles, CFG, batch, policy, True, padded_coarse=True)
        for shape, _, indices in tiles.jobs:
            tile = tiles[shape]
            expected = {key: arr.tobytes() for key, arr in tile.views.items()}
            tile.host_bytes.fill(0xff)
            args = (shape, tile.host_bytes, tile.views)
            assert native.try_gather(batch.columns, *args, [-1]) is NotImplemented
            assert native.try_gather(batch.columns, *args, [len(batch)]) is NotImplemented
            mutable = batch.columns | {"dense": batch.columns["dense"].copy()}
            assert native.try_gather(mutable, *args, indices) is NotImplemented
            assert (tile.host_bytes == 0xff).all()
            assert native.try_gather(batch.columns, *args, indices) is True
            assert {key: arr.tobytes() for key, arr in tile.views.items()} == expected


@pytest.mark.parametrize("policy", [False, True])
def test_padded_tiers_keep_dense_rows_tight_and_spill_only_overflow(policy):
    small = make_row(24, 16 if policy else None)
    middle = make_row(44, 32 if policy else None)
    wide = make_row(49, 63 if policy else None)
    spill = make_row(65, 1 if policy else None)
    rows = [small, middle] * 128 + [wide, spill]
    assert list(fast._partitions(rows, policy, None, padded_coarse=True)) == [
        ((128, 32, 24, 16 if policy else 0), list(range(0, 256, 2))),
        ((128, 32, 44, 32 if policy else 0), list(range(1, 256, 2))),
        ((4, 64, 64, 64 if policy else 0), [256]),
        (None, [257]),
    ]
    # A 256+256 split between the two narrow tiers is cheaper than
    # replaying 512 rows at T=32. Four occupied widths still use <=3 jobs.
    rows = [small, make_row(32, 9 if policy else None)] * 256
    assert [shape[2] for shape, _ in fast._partitions(rows, policy, None, padded_coarse=True)] == [24, 32]
    groups = list(fast._partitions(rows + [middle, wide], policy, None, padded_coarse=True))
    assert len(groups) <= 3
    assert sorted(i for _, indices in groups for i in indices) == list(range(514))
    # Launching twice for a small width difference in the tail is slower.
    groups = list(fast._partitions(rows[:64], policy, None, padded_coarse=True))
    assert [shape[2] for shape, _ in groups] == [32]


@CUDA_BF16
@torch.inference_mode()
def test_single_wide_row_staged_snapshot_one_wave_and_original_order(monkeypatch):
    model = make_model("cuda")
    rows = [make_row(24, 16)] * 511
    rows.insert(109, make_row(57, 58))
    raw, offsets = tensor_frame(rows)
    tiles = fast.StagingSlot()
    # Reject invalid data even in padding that a tier will discard.
    struct.pack_into("<i", raw, offsets["act_ids"] + 45 * 8, -1)
    with pytest.raises(ValueError, match="Card ID"):
        shm.decode_tensor(raw, CFG, VOCAB_SIZE, 42, staging=tiles)
    struct.pack_into("<i", raw, offsets["act_ids"] + 45 * 8, 0)
    batch = shm.decode_tensor(memoryview(raw), CFG, VOCAB_SIZE, 42, staging=tiles)
    raw[:] = bytes(len(raw))
    fast.stage_coarse_batch(tiles, CFG, batch, True, True, padded_coarse=True)
    assert list(tiles) == [(512, 32, 24, 16), (4, 64, 64, 64)]
    reference, ties = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, rows, device="cuda", bf16=False,
                                              stats=Counter(), fast_dtype="fp16", padded_coarse=True)
    sync = torch.cuda.Stream.synchronize
    calls = []

    def record(stream):
        calls.append(stream)
        sync(stream)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", record)
    stats = Counter()
    with patch.object(shm.TensorBatch, "__getitem__", side_effect=AssertionError("redundant gather")):
        results, retry = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, batch, device="cuda", bf16=False,
                                                stats=stats, fast_dtype="fp16", padded_coarse=True, staged=tiles)
    assert len(calls) == stats["graph_syncs"] == 1
    assert stats["graph_replays"] == 2 and stats["staged_rows"] == 512
    assert retry == ties
    assert results.encode() == server.Handler.encode_response(3, len(rows), reference)
    assert np.isneginf(results.data[0, 17:]).all()


@CUDA_BF16
@torch.inference_mode()
def test_maximum_ring_payload_in_one_graph():
    model = make_model("cuda")
    row = make_row(64, 64)
    for key in ("deck", "deck_counts", "played", "played_counts"):
        row[key] = np.resize(row[key], 64)
    raw, _ = tensor_frame([row] * 1024)
    assert shm.CAPACITY < len(raw) <= shm.TENSOR_CAPACITY
    batch = shm.decode_tensor(raw, CFG, VOCAB_SIZE, 42)
    tiles = fast.StagingSlot()
    fast.stage_coarse_batch(tiles, CFG, batch, True, True, padded_coarse=True)
    assert list(tiles) == [(1024, 64, 64, 64)]
    stats = Counter()
    output, _ = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, batch, device="cuda", bf16=False,
                                        stats=stats, fast_dtype="fp16", padded_coarse=True, staged=tiles)
    assert stats["graph_replays"] == stats["graph_syncs"] == 1
    assert stats["staged_rows"] == 1024 and np.isfinite(output.data).all()


@CUDA_BF16
@pytest.mark.parametrize("padded", [False, True])
@torch.inference_mode()
def test_bf16_tensor_same_as_slim_with_and_without_padding(padded):
    model = make_model("cuda")
    rows = [make_row(i % 60, i % 23) for i in range(160)]
    tensor = shm.decode_tensor(tensor_frame(rows)[0], CFG, VOCAB_SIZE, 42)
    def run(batch):
        return fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, batch, device="cuda", bf16=True,
                                       stats=Counter(), async_batch=True, padded_coarse=padded)
    reference, retry = run(rows)
    results, tensor_retry = run(tensor)
    assert not retry and not tensor_retry
    assert results.encode() == server.Handler.encode_response(3, len(rows), reference)


@windows
@pytest.mark.parametrize("slots", [2, 3, 4])
def test_multi_client_ring_rejects_invalid_frames_and_releases_leases(slots):
    clients = 4
    worker = server.InferenceWorker("cpu", False, False, fast_sampling=True, padded_coarse=True,
                                    async_batch=True, fast_batch=1024, shm_slots=slots)
    worker.slots.update({0: make_slot(), 1: make_slot(2)})
    ready = Barrier(clients)

    def predict(model, vocab_size, cfg, op, rows, **kwargs):
        assert isinstance(rows, shm.TensorBatch)
        return rows.columns["dense"][:, 0] + cfg.eot_mask_version

    worker.predict = predict
    with serving(worker) as (rpc, _):
        def exercise(index):
            slot = index % 2
            client = Client(rpc, slot, tensor=True, slots=slots)
            config = rpc.control({"op": "vocab", "slot": slot})
            try:
                row = make_row(3)
                payload, offsets = tensor_frame([row] * 32, worker.slots[slot][2], slot=slot,
                                                fingerprint=config["slim_config_id"])
                ready.wait(timeout=5)
                for base in range(1, 12 * slots, slots):
                    for i in range(slots):
                        seq = base + i
                        struct.pack_into("<f", payload, offsets["dense"], index * 1000 + seq)
                        payload[offsets["tok_mask"]] = 2 if seq % 7 == 0 else 1
                        client.write(seq, payload, signal=i == slots - 1)
                    for seq in range(base, base + slots):
                        response = client.read(seq)
                        if seq % 7 == 0:
                            assert response.startswith(b"\x01Invalid tensor mask")
                        else:
                            assert response[:9] == struct.pack("<Bif", 0, 32, index * 1000 + seq + 3 - slot)
                client.write(seq + 1, payload, wire_seq=0)
                assert client.read(seq + 1).startswith(b"\x01Invalid shared-memory header")
            finally:
                client.close()
            return client.name

        with ThreadPoolExecutor(clients) as pool:
            names = list(pool.map(exercise, range(clients)))
        wait_closed(rpc)
        for name in names:
            assert_names_released(name)
        stats = worker.sampling_stats(detailed=True)[2]
        assert stats["tensor_rows"] == clients * (12 * slots - 12 * slots // 7) * 32
        assert stats["errors"] == 0


@CUDA_BF16
@pytest.mark.parametrize("policy", [False, True])
@torch.inference_mode()
def test_one_enclosing_graph_and_padding_invariance(policy):
    model = make_model("cuda")
    rows = [make_row(t, a if policy else None) for t, a in ((3, 0), (20, 2), (38, 29), (52, 4), (7, 1))]
    rows[-1]["deck"] = np.ones(36, np.int32)
    rows[-1]["deck_counts"] = np.ones(36, np.float32)
    raw, _ = tensor_frame(rows)
    batch = shm.decode_tensor(raw, CFG, VOCAB_SIZE, 42)
    tiles = fast.StagingSlot()
    fast.stage_coarse_batch(tiles, CFG, batch, policy, True, padded_coarse=True)
    tile, = tiles.values()
    assert tile.shape == (16, 64, 64, 64 if policy else 0)
    for key, field in tile.views.items():
        assert not field[len(rows):].any(), key
    expected = model(pack_states(rows, "cuda", config=CFG))
    stats = Counter()

    def replay():
        outputs, _ = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3 if policy else 2, batch,
                                                 device="cuda", bf16=False, stats=stats, fast_dtype="fp16",
                                                 padded_coarse=True, staged=tiles)
        assert not stats["nonfinite_rows"]  # Compare raw logits before any tie retry.
        return outputs.data if policy else outputs[:, None]

    with patch.object(shm.TensorBatch, "__getitem__", side_effect=AssertionError("row conversion")):
        before = replay()
        for key, field in tile.views.items():
            if key.endswith("_mask"):
                continue
            field[len(rows):] = 1
            if key.startswith(("tok_", "act_")):
                mask = tile.views[key[:3] + "_mask"]
                field[~mask] = 1
            elif key in ("deck", "played"):
                # Counts are the card masks. Changing unused IDs must be invisible.
                field[tile.views[key + "_counts"] == 0] = 1
        after = replay()
    assert stats["graph_replays"] == stats["graph_syncs"] == 2 and stats["staged_rows"] == 10
    assert before.tobytes() == after.tobytes()
    np.testing.assert_allclose(before[:, 0], expected["value_logit"].cpu(), rtol=.01, atol=.002)
    if policy:
        logits = expected["policy_logits"].cpu().numpy()
        np.testing.assert_allclose(before[:, 1:1 + logits.shape[1]], logits, rtol=.01, atol=.002)
    assert not next(iter(fast._FP16_CACHE[model].graphs.values())).children


@CUDA_BF16
@torch.inference_mode()
def test_tensor_fp32_graph_retries_without_row_materialization():
    model = make_model("cuda")
    model.pol_head2.weight.mul_(.00001)
    rows = [make_row(6, 3), make_row(25, 4), make_row(36, 1)]
    batch = shm.decode_tensor(tensor_frame(rows)[0], CFG, VOCAB_SIZE, 42)
    with patch.object(shm.TensorBatch, "__getitem__", autospec=True, side_effect=shm.TensorBatch.__getitem__) as get:
        stats = Counter()
        results, retry = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, batch, device="cuda", bf16=True,
                                                 stats=stats, fast_dtype="fp16", async_batch=True, padded_coarse=True)
        assert not retry
        assert all(isinstance(call.args[1], list) for call in get.call_args_list)
    assert stats["tie_graph_rows"] == 2 and stats["graph_syncs"] == 2
    assert fast._FP16_CACHE[model].serving.project_components.tables[0].dtype == torch.float16
    assert fast._TIE_CACHE[model].serving.project_components.tables[0].dtype == torch.float32
    ref = model(pack_states(rows, "cuda", config=CFG))
    np.testing.assert_allclose(results.data[:2, 0], ref["value_logit"][:2].cpu(), atol=1e-5)
    assert results.encode() == server.Handler.encode_response(3, len(rows), list(results))


@CUDA_BF16
@pytest.mark.parametrize("op", [2, 3])
@torch.inference_mode()
def test_nonfinite_fp16_graph_retries_only_bad_row_in_fp32(op):
    model = make_model("cuda")
    rows = [make_row(6, 1 if op == 3 else None) for _ in range(2)]
    rows[0]["dense"][0] = 1e6  # cls_proj input exceeds FP16 range, still valid in FP32.
    batch = shm.decode_tensor(tensor_frame(rows)[0], CFG, VOCAB_SIZE, 42)
    worker = server.InferenceWorker("cuda", True, False, fast_sampling=True, sim_graph=True,
                                    padded_coarse=True, fast_dtype="fp16")
    try:
        stats = Counter()
        results = worker.predict(model, VOCAB_SIZE, CFG, op, batch, sampling=stats)
        assert stats["nonfinite_rows"] == stats["eager_rows"] == 1
        fast.validate_results(results, op == 3)
        ref = model(pack_states(rows[:1], "cuda", config=CFG))
        np.testing.assert_allclose(results[0][0] if op == 3 else results[0], ref["value_logit"][0].cpu(), atol=1e-5)
    finally:
        worker.close()


@windows
@dotnet
@CUDA_BF16
@real
@torch.inference_mode()
def test_real_rollout_fp16_calibration(tmp_path):
    """Collect live policy rows. This needs no recorded shards or cached logits."""
    worker = server.InferenceWorker("cuda", False, False, fast_sampling=True, fast_batch=1024,
                                    async_batch=True, padded_coarse=True, fast_dtype="fp16")
    predict = worker.predict
    samples = []
    remaining = 4096

    def collect(model, vocab_size, cfg, op, rows, **options):
        nonlocal remaining
        if remaining and op == 3 and isinstance(rows, shm.TensorBatch):
            # Advanced indexing detaches the sample before the pinned slot is reused.
            sample = rows[np.arange(min(remaining, len(rows)))]
            samples.append(sample)
            remaining -= len(sample)
        return predict(model, vocab_size, cfg, op, rows, **options)

    worker.predict = collect
    with serving(worker) as (rpc, url):
        worker.reload(0, CHECKPOINT)
        model, vocab, cfg, *_ = worker.slots[0]
        proc = subprocess.run([DEFAULT_DOTNET, WORKER, "autostone-rollout", f"model={url}", "opp_model=self",
                               f"decks={EXP / 'standard-decks-v3722.json'}", "first=6898100", "seeds=2",
                               "workers=4", "rollout_k=16", "search_mode=gumbel", "deterministic_search=1",
                               "slim_wire=1", "nn_dedup=1", "async_batch=1", "ipc=shm", "wire_layout=tensor",
                               "async_games=512", "target_batch=512", f"out={tmp_path / 'calibrate.jsonl'}"],
                              capture_output=True, encoding="utf8", errors="replace", timeout=180)
        assert proc.returncode == 0, proc.stderr
        summary = json.loads(proc.stdout)
        assert summary["errors"] == summary["v5_hits"] == 0 and rpc.counts[23] > 0

    batch = shm.TensorBatch.concat(samples)
    stats = Counter()
    matches = count = 0
    max_error = max_value_error = 0.
    for start in range(0, len(batch), 128):
        rows = batch[start:start + 128]
        actual, retry = fast.predict_fast_batch(model, len(vocab), cfg, 3, rows, device="cuda", bf16=False,
                                                stats=stats, async_batch=True, padded_coarse=True, fast_dtype="fp16")
        assert not retry
        fast.validate_results(actual, True)
        ref = model(pack_states(list(rows), "cuda", config=cfg))
        logits = ref["policy_logits"].cpu().numpy()
        scores = actual.data[:, 1:1 + logits.shape[1]]
        valid = np.arange(logits.shape[1]) < actual.lengths[:, None]
        nonempty = valid.any(1)
        matches += int((scores[nonempty].argmax(1) == logits[nonempty].argmax(1)).sum())
        count += int(nonempty.sum())
        max_error = max(max_error, np.abs(scores[valid] - logits[valid]).max(initial=0))
        max_value_error = max(max_value_error, np.abs(actual.data[:, 0] - ref["value_logit"].cpu().numpy()).max())
    main_batches = stats["graph_syncs"] - stats["tie_graph_syncs"]
    print(f"FP16 vs FP32 top1={matches}/{count} max_policy_diff={max_error:.8g} "
          f"max_value_diff={max_value_error:.8g} nonfinite={stats['nonfinite_rows']} "
          f"ties={stats['tie_rows']}/{count} retry_batches={stats['tie_graph_syncs']}/{main_batches}")
    assert count >= 2000 and matches / count >= .999
    assert stats["nonfinite_rows"] == 0 and stats["tie_graph_syncs"] / main_batches < .15

