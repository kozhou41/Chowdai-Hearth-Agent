"""Exercise phase counters and wire negotiation through the Release rollout worker."""

import json
import subprocess
from threading import Lock, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from autostone_gpu_server import AutoServer
from train_autostone import AutoConfig, DEFAULT_DOTNET, EXP


WORKER = EXP / "bin/Release/net10.0/Experiment.dll"
pytestmark = pytest.mark.skipif(not (WORKER.is_file() and DEFAULT_DOTNET.is_file()),
                                reason="Requires the Release build of Experiment.dll and .NET")


def rollout(*args):
    return subprocess.run([DEFAULT_DOTNET, WORKER, "autostone-rollout", *args], cwd=EXP, timeout=120,
                          capture_output=True, encoding="utf-8", errors="replace")


@pytest.mark.parametrize("name", ["profile_phases", "slim_wire"])
def test_rollout_flags_reject_invalid_values(name):
    result = rollout(f"{name}=2")
    assert result.returncode != 0 and f"{name}=0 or 1" in result.stderr


def test_profile_matches_inference_requests_and_preserves_legacy_wire(tmp_path):
    def submit(slot, opcode, rows):
        if opcode == 2:
            return [0.0] * len(rows)
        return [(0.0, np.zeros(len(row["act_info"]), dtype=np.float32)) for row in rows]

    slot = (None, {}, AutoConfig(history_mode="none"), 0)
    worker = SimpleNamespace(lock=Lock(), slots={0: slot, 1: slot}, policy_cache=False, submit=submit)
    with AutoServer(("127.0.0.1", 0), worker) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"gpu:127.0.0.1:{server.server_address[1]}"
            args = [f"model={endpoint}/0", f"opp_model={endpoint}/1", "first=6942100", "seeds=1",
                    "workers=2", "rollout_k=2", "gumbel_m=2", "gumbel_scale=0", "lethal_k=0",
                    "mull_draws=1", "temp=0", "reply_mode=none", "deterministic_search=1"]
            baseline = rollout(*args, f"out={tmp_path / 'default.jsonl'}")
            assert baseline.returncode == 0, baseline.stderr
            assert "PHASE_TIMING" not in baseline.stderr
            assert set(server.counts) <= {1, 2, 3}
            server.counts.clear()
            # The opponent's old slot only advertises a vocabulary. Check that the
            # two models negotiate independently even when both workers use them.
            control = server.control
            server.control = lambda request: {"vocab": {}} if request["slot"] == 1 else control(request)
            result = rollout(*args, "profile_phases=1", "slim_wire=1", f"out={tmp_path / 'profiled.jsonl'}")
            assert result.returncode == 0, result.stderr
            assert {1, 2, 11, 12} <= set(server.counts) <= {1, 2, 3, 11, 12, 13}
            expected_calls = sum(server.counts.values())
        finally:
            server.shutdown()
            thread.join()

    summary = json.loads(result.stdout)
    assert summary == json.loads(baseline.stdout)
    assert summary["games"] == 2 and summary["errors"] == 0
    line, = (line for line in result.stderr.splitlines() if line.startswith("PHASE_TIMING "))
    stats = json.loads(line.removeprefix("PHASE_TIMING "))
    assert stats["EvaluationCalls"] == expected_calls > 0
    assert 0 < stats["RpcWaitMs"] <= stats["WorkerMs"]
    assert stats["WallMs"] > 0 and stats["AllocatedBytes"] > 0 and stats["CpuMs"] > 0
    assert all(stats[key] >= 0 for key in ("Gen0", "Gen1", "Gen2", "GcPauseMs"))
    for name in ("AutoSearchTasks", "SimulationSample", "Apply"):
        phase = stats["Phases"][name]
        assert phase["Calls"] > 0 and phase["Ms"] > 0
