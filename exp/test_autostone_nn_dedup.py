"""Rollout parity and actual rows dispatched by the Release worker."""

import argparse
import json
import os
import subprocess
from collections import Counter
from contextlib import contextmanager
from itertools import count
from threading import Lock, Thread
from types import SimpleNamespace
from zlib import crc32

import numpy as np
import pytest

from autostone_gpu_server import AutoServer
from eval_autostone import add_search_options, search_options
from test_autostone_profile import WORKER, rollout
from train_autostone import AutoConfig, DEFAULT_DOTNET, EXP


pytestmark = pytest.mark.skipif(not (WORKER.is_file() and DEFAULT_DOTNET.is_file()),
                                reason="Requires the Release build of Experiment.dll and .NET")


def test_rollout_rejects_invalid_nn_dedup():
    result = rollout("nn_dedup=2")
    assert result.returncode != 0 and "nn_dedup=0 or 1" in result.stderr


def test_wrapper_only_forwards_opt_in():
    parser = argparse.ArgumentParser()
    add_search_options(parser)
    assert "nn_dedup" not in search_options(parser.parse_args([]))
    assert "nn_dedup" not in search_options(parser.parse_args(["--nn-dedup", "0"]))
    assert search_options(parser.parse_args(["--nn-dedup"]))["nn_dedup"] == 1


@contextmanager
def mock_server(cfg, submit):
    slot = (None, {}, cfg, 0)
    worker = SimpleNamespace(lock=Lock(), slots={0: slot, 1: slot}, policy_cache=False, submit=submit)
    with AutoServer(("127.0.0.1", 0), worker, enable_shm=True) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server, f"gpu:127.0.0.1:{server.server_address[1]}"
        finally:
            server.shutdown()
            thread.join()


def run_worker(mode, *args):
    result = subprocess.run([DEFAULT_DOTNET, WORKER, mode, *args], cwd=EXP, timeout=120,
                            capture_output=True, encoding="utf-8", errors="replace")
    assert result.returncode == 0, result.stderr
    return result


@pytest.mark.parametrize("slim,history", [(0, "none"), (1, "none"), (1, "full"), (1, "prev_turns")])
def test_turn_cache_isolation_and_exact_wire_keys(slim, history):
    serial = count(1)

    def submit(slot, opcode, rows):
        if opcode == 2:
            return [next(serial) for _ in rows]
        return [(next(serial), np.full(len(row["act_info"]), next(serial), np.float32)) for row in rows]

    # With masking disabled, only the explicit EOT bit distinguishes slim value rows.
    cfg = AutoConfig(history_mode=history, mask_eot_dead_features=False)
    with mock_server(cfg, submit) as (server, url):
        run = run_worker("autostone-nn-dedup-verify", f"model={url}/0", f"opp_model={url}/1",
                         f"slim_wire={slim}", "nn_dedup=1")
        negotiated = slim and history == "none"
        assert set(server.counts) == ({11, 12, 13} if negotiated else {1, 2, 3})
        assert json.loads(run.stdout) == {"passed": True, "historyDistinct": not negotiated}


@pytest.fixture
def mock_evaluator():
    submitted = Counter()
    lock = Lock()

    def submit(slot, opcode, rows):
        with lock:
            submitted[opcode] += len(rows)
        # Fixed per-state outputs, independent of batch order and EOT masking.
        scores = [(crc32(row["dense"][:64]) % 129 - 64) / 128 for row in rows]
        if opcode == 2:
            return scores
        results = []
        for score, row in zip(scores, rows):
            actions = row["act_info"]
            logits = row["act_flags"][:, 2] - (actions[:, 0] == 5)
            logits += score * np.arange(len(actions), dtype=np.float32) / 4
            results.append((score, logits))
        return results

    cfg = AutoConfig(history_mode="none", mask_eot_dead_features=True, eot_mask_version=3)
    with mock_server(cfg, submit) as (server, url):
        yield server, url, submitted


def check_profile(result, submitted):
    line, = (line for line in result.stderr.splitlines() if line.startswith("PHASE_TIMING "))
    stats = json.loads(line.removeprefix("PHASE_TIMING "))
    assert stats["NnSubmittedPolicyRows"] == submitted[1] + submitted[3]
    assert stats["NnSubmittedValueRows"] == submitted[2]
    return stats


@pytest.mark.parametrize("mode", ["autostone-duel", "autostone-fair-label"])
def test_dedup_worker_modes(mock_evaluator, tmp_path, mode):
    server, url, submitted = mock_evaluator
    if mode == "autostone-duel":
        args = [f"model={url}/0", f"opp_model={url}/1", "lethal_ms=0", "mull_draws=1"]
    else:
        args = [f"propose_model={url}/0", f"cont_model0={url}/1", "cont_k=4", "seat=1",
                "n_worlds=1", "max_candidates=2"]
    result = run_worker(mode, *args, "first=6880000", "seeds=1", "workers=1", "rollout_k=8",
                        "gumbel_m=2", "deterministic_search=1", "profile_phases=1",
                        "slim_wire=1", "nn_dedup=1", f"out={tmp_path / 'games.jsonl'}")
    assert set(server.counts) == {11, 12, 13}
    stats = check_profile(result, submitted)
    assert stats["NnTrieHits"] + stats["NnBatchDedupHits"] > 0
    assert stats["NnTurnPolicyHits"] + stats["NnTurnValueHits"] > 0


@pytest.mark.parametrize("slim", [0, 1])
def test_nn_dedup_preserves_rollout_bytes_and_accounts_for_each_row(mock_evaluator, tmp_path, slim):
    server, url, submitted = mock_evaluator

    def run(dedup):
        server.counts.clear()
        submitted.clear()
        path = tmp_path / f"rollout-{slim}-{dedup}.jsonl"
        # One worker preserves JSONL order. Repeated lanes exercise both sampling and choice coverage.
        result = run_worker("autostone-rollout", f"model={url}/0", "first=6942100", "seeds=1", "workers=1",
                            "rollout_k=8", "gumbel_m=3", "lethal_k=0", "mull_draws=1", "reply_mode=none",
                            "deterministic_search=1", "intent_search=1", "trailing_hp=1", "sibling_log=first",
                            "profile_phases=1", f"slim_wire={slim}", f"nn_dedup={dedup}", f"out={path}")
        summary = json.loads(result.stdout)
        assert summary["games"] == 2 and summary["errors"] == 0, result.stderr
        assert set(server.counts) == ({11, 12, 13} if slim else {1, 2, 3})
        return path.read_bytes(), check_profile(result, submitted), submitted.total()

    baseline, off, before = run(0)
    cached, on, after = run(1)
    assert cached == baseline
    for game in map(json.loads, baseline.splitlines()):
        assert game["EotSamples"] and game["SiblingGroups"]
        assert any(step.get("SearchQ") and step.get("SearchVisits") and "RootValueLogit" in step
                   for step in game["Steps"])
        assert all(0 <= step["ChosenIdx"] < len(step["Actions"]) for step in game["Steps"])

    hits = ("NnTrieHits", "NnBatchDedupHits", "NnTurnPolicyHits", "NnTurnValueHits")
    assert all(off[name] == 0 for name in hits)
    assert all(on[name] > 0 for name in hits)
    assert before - after == sum(on[name] for name in hits)


def test_async_batch_scheduler():
    result = run_worker("autostone-async-batch-verify")
    assert json.loads(result.stdout) == {"passed": True, "max_rows": 512, "rejected": 16}


def test_random_fair_root_batches_continuations_with_one_cpu_permit(tmp_path):
    batches = []
    continuation = (None, {}, AutoConfig(history_mode="none"), 0)

    def submit(slot, opcode, rows):
        if slot is continuation:
            batches.append(len(rows))
        if opcode == 2:
            return [0.0] * len(rows)
        return [(0.0, np.zeros(len(row["act_info"]), dtype=np.float32)) for row in rows]

    with mock_server(AutoConfig(history_mode="none"), submit) as (server, url):
        server.worker.slots[1] = continuation

        def label(*options):
            path = tmp_path / "one.jsonl"
            result = run_worker("autostone-fair-label", f"propose_model={url}/0", f"cont_model0={url}/1",
                                "first=6880000", "seeds=1", "seat=1", "workers=1", "async_games=1",
                                "max_candidates=2", "n_worlds=3", "cont_k=1", "min_turn=4",
                                f"out={path}", *options)
            summary = json.loads(result.stdout)
            assert summary["roots"] == 1 and summary["errors"] == summary["v5_hits"] == 0
            return path.read_bytes()

        serial = label("sample_turn=random")
        assert max(batches) == 1
        batches.clear()
        assert label("sample_turn=random", "async_batch=1", "coalesce_us=50000") == serial
        assert max(batches) > 1
        step = json.loads(serial)["step_index"]
        assert step > 4 and label(f"step_index={step}") == serial


def test_async_wrapper_options_are_opt_in():
    parser = argparse.ArgumentParser()
    add_search_options(parser)
    args = parser.parse_args(["--async-batch", "--async-games", "256", "--ipc", "shm", "--slim-wire",
                              "--target-batch", "512", "--coalesce-us", "500"])
    selected = dict(async_batch=1, async_games=256, ipc="shm", slim_wire=1, target_batch=512, coalesce_us=500)
    assert not set(selected).intersection(search_options(parser.parse_args([])))
    assert selected.items() <= search_options(args).items()


@pytest.mark.parametrize("mode", ["autostone-rollout", "autostone-fair-label"])
@pytest.mark.parametrize("ipc,slim", [("tcp", 0), pytest.param(
    "shm", 1, marks=pytest.mark.skipif(os.name != "nt", reason="Windows SHM"))])
def test_async_game_bytes_and_row_counts(mock_evaluator, tmp_path, mode, ipc, slim):
    server, url, submitted = mock_evaluator
    rollout_mode = mode == "autostone-rollout"
    models = ([f"model={url}/0", "mull_draws=1", "lethal_k=0", "reply_mode=none"] if rollout_mode else
              [f"propose_model={url}/0", f"cont_model0={url}/1", f"cont_model1={url}/0",
               "n_worlds=1", "max_candidates=2", "cont_k=4"])

    def run(enabled):
        path = tmp_path / f"{enabled}.jsonl"
        submitted.clear()
        server.counts.clear()
        result = run_worker(mode, *models, "first=6880000", "seeds=2", "workers=1", "rollout_k=8",
                            "gumbel_m=2", "deterministic_search=1", "nn_dedup=1", "profile_phases=1",
                            f"slim_wire={slim}", f"async_batch={enabled}", "async_games=4",
                            f"ipc={ipc if enabled else 'tcp'}", f"out={path}")
        summary = json.loads(result.stdout)
        if rollout_mode:
            assert summary["games"] == 4 and summary["errors"] == 0, result.stderr
        else:
            assert summary["roots"] > 0
        if enabled:
            assert summary["v5_hits"] == 0
            assert set(server.counts) == ({12, 13} if slim else {2, 3})
        profile = check_profile(result, submitted)
        return (path.read_bytes(), profile["NnSubmittedPolicyRows"], profile["NnSubmittedValueRows"],
                sum(server.counts.values()))

    baseline = run(0)
    batched = run(1)
    assert baseline[0] and batched[0] == baseline[0]
    assert batched[1:3] == baseline[1:3]
    assert 0 < batched[3] < baseline[3]
