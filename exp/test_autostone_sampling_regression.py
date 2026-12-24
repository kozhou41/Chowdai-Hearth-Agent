from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import autostone_fast_inference as fast
import autostone_gpu_server as server
from test_autostone_fast_inference import CUDA_BF16, VOCAB_SIZE, assert_outputs, eager, make_model, make_row


def test_policy_ties_require_equivalent_actions_and_a_clear_margin():
    row = make_row(2, 3)
    logits = np.array([1., 1., 0.5], dtype=np.float32)
    assert fast._needs_eager_policy(row, logits)
    row["act_info"][1] = row["act_info"][0]
    assert not fast._needs_eager_policy(row, logits)
    logits[2] = 0.9921875
    assert fast._needs_eager_policy(row, logits)


@pytest.mark.parametrize("full_fallback", [False, True])
def test_worker_fallback_validates_once_and_preserves_order(monkeypatch, full_fallback):
    rows = [make_row(2, 2) for _ in range(3)]
    graph_results = [(1., np.array(logits, dtype=np.float32))
                     for logits in ([0., 1.], [0.9921875, 1.], [1., 0.])]

    def graph(model, cfg, shape, states, policy, device, stats):
        assert shape == (4, 32, 20, 8)
        assert [id(state) for state in states] == [id(row) for row in rows]
        return NotImplemented if full_fallback else graph_results

    monkeypatch.setattr(fast, "_graph_device", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(fast, "_run_graph", graph)
    validate = Mock(wraps=server._validate)
    monkeypatch.setattr(server, "_validate", validate)
    model = make_model("cpu")
    worker = server.InferenceWorker("cpu", False, False, fast_sampling=True)
    rpc = server.AutoServer(("127.0.0.1", 0), worker)
    seen = []
    pack = server.pack_states

    def record(states, *args, **kw):
        seen.extend(states)
        return pack(states, *args, **kw)

    monkeypatch.setattr(server, "pack_states", record)
    try:
        result = worker.submit((model, dict.fromkeys(range(VOCAB_SIZE)), model.config, 0), 3, rows)
        assert [id(row) for row in seen] == [id(row) for row in (rows if full_fallback else rows[1:2])]
        validate.assert_called_once()
        if not full_fallback:
            np.testing.assert_array_equal(result[0][1], [0., 1.])
            np.testing.assert_array_equal(result[2][1], [1., 0.])

        stats = rpc.control({"op": "fast_sampling_stats", "reset": True})[3]
        assert stats["batch_sizes"] == {3: 1}
        assert stats["fallback_rows"] == stats["eager_rows"] == (3 if full_fallback else 1)
        assert stats["graph_rows"] == (0 if full_fallback else 2)
        assert stats["tie_rows"] == (0 if full_fallback else 1)
        assert 0 < stats["validation_ms"] < stats["total_ms"]
        assert 0 < stats["eager_ms"] < stats["total_ms"]
        assert rpc.control({"op": "fast_sampling_stats"}) == {}
    finally:
        rpc.server_close()
        worker.close()


def test_unsupported_graph_preserves_eager_input_and_output_checks(monkeypatch):
    row = make_row(2)
    cfg = make_model("cpu").config
    model = Mock(return_value={"value_logit": torch.tensor([torch.nan])})
    worker = SimpleNamespace(device=torch.device("cpu"), bf16=False, fast_sampling=True)
    row["ev_tgt"][0] = VOCAB_SIZE + 1
    with pytest.raises(ValueError, match="Card ID"):
        server.InferenceWorker.predict(worker, model, VOCAB_SIZE, cfg, 2, [row])
    model.assert_not_called()
    row["ev_tgt"][0] = 1
    with pytest.raises(ValueError, match="Nonfinite value"):
        server.InferenceWorker.predict(worker, model, VOCAB_SIZE, cfg, 2, [row])
    model.assert_called_once()


def test_graph_admission_uses_reserved_memory_and_capture_headroom(monkeypatch):
    cache = fast._ModelCache()
    device = torch.device("cuda:0")
    stats = Counter()
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20 * 1024**3, 24 * 1024**3))
    monkeypatch.setattr(torch.cuda, "memory_reserved",
                        lambda device: fast._MAX_PROCESS_RESERVED - fast._CAPTURE_HEADROOM + 1)
    for _ in range(2):
        assert cache.predict(None, None, (4, 32, 32, 32), [], True, device, stats) is NotImplemented
    assert stats["fallback_graph_budget"] == 2
    assert stats["capture_attempts"] == stats["cache_evictions"] == 0
    assert cache.stream is None and not cache.disabled


@CUDA_BF16
def test_cuda_replay_reuses_bucket_and_selectively_verifies_near_ties():
    model = make_model("cuda")
    with torch.no_grad():
        model.pol_head2.weight.mul_(.001)
        model.pol_head2.bias.zero_()
    worker = SimpleNamespace(device=torch.device("cuda"), bf16=True, fast_sampling=True)
    near = make_row(4, 4)
    identical = make_row(7, 2)
    identical["act_info"][1] = identical["act_info"][0]
    rows = [make_row(2, 1), near, identical]
    stats = Counter()
    actual = server.InferenceWorker.predict(worker, model, VOCAB_SIZE, model.config, 3, rows, sampling=stats)
    assert stats["captures"] == 1
    assert stats["tie_rows"] == stats["eager_rows"] == 1
    np.testing.assert_array_equal(actual[1][1], eager(model, 3, [near])[0][1])
    assert_outputs(actual, eager(model, 3, rows), 3)

    rows = [make_row(0, 0), make_row(8, 1), make_row(16, 1), make_row(15, 2)]
    stats = Counter()
    actual = server.InferenceWorker.predict(worker, model, VOCAB_SIZE, model.config, 3, rows, sampling=stats)
    assert stats["captures"] == 0
    assert stats["cache_hits"] == 1
    assert stats["replay_ms"] > 0
    assert_outputs(actual, eager(model, 3, rows), 3)
