"""Cross-language HPSH tests run the actual Release search worker."""
import json
import struct
from zlib import crc32

import numpy as np
import pytest
import torch

from autostone_shard_loader import Shard, _ENTRY, _HEADER, read_shard
from test_autostone_nn_dedup import mock_evaluator, run_worker
from test_autostone_profile import WORKER
from train_autostone import DEFAULT_DOTNET, encode_state, pack_states


pytestmark = pytest.mark.skipif(not (WORKER.is_file() and DEFAULT_DOTNET.is_file()),
                                reason="Requires the Release build of Experiment.dll and .NET")


def generate(path, mode, *args):
    run = run_worker("autostone-" + mode, *args, f"shard_format={path.suffix[1:]}", f"out={path}")
    summary = json.loads(run.stdout)
    assert summary["errors"] == summary["v5_hits"] == 0, run.stderr
    return summary


def records(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


@pytest.fixture(scope="module")
def fair(tmp_path_factory):
    directory = tmp_path_factory.mktemp("fair-shards")
    args = ("fixture=1", "first=6880000", "seeds=1", "n_worlds=2", "max_candidates=2",
            "workers=1", "async_batch=1", "async_games=3", "sample_turn=random")
    expected, path = directory / "fair.jsonl", directory / "fair.bin"
    generate(expected, "fair-label", *args)
    generate(path, "fair-label", *args)
    return path, records(expected)


def test_fair_lossless_crn_and_nested_prefix(fair):
    path, labels = fair
    with Shard(path) as shard:
        assert shard.record_kind == 2 and len(shard) == len(labels) == 2
        assert shard[:] == labels
        assert shard.batch([1, 0]) == labels[::-1]
        assert shard.state_batch([0], {})["act_mask"].sum().item() == 2
        assert shard.tables["FairWorlds"]["Valid"].all()
        results = shard.tables["FairOutcomes"]
        assert results["Terminal"].all() and (results["TurnsToEnd"] >= 0).all()
        assert list(zip(results["WorldIdx"], results["CandIdx"])) == [(0, 0), (0, 1), (1, 0), (1, 1)] * 2
        assert results["OutcomeY"].tolist() == [c["outcomes"][w] for root in labels
                                                for w in range(2) for c in root["candidates"]]
    for limit in (0, 1, 2, 99):
        assert list(read_shard(path, nested_limit=limit)) == labels[:limit]


def test_first_action_label(tmp_path):
    args = ("fixture=1", "first=6880000", "seat=1", "n_worlds=2", "label_mode=first_action")
    expected, path = tmp_path / "labels.jsonl", tmp_path / "labels.bin"
    generate(expected, "fair-label", *args)
    generate(path, "fair-label", *args)
    assert list(read_shard(path)) == records(expected)


def test_reject_invalid_shard(tmp_path, fair):
    path, _ = fair
    for key in ("feature_schema_hash", "vocab_hash", "checkpoint_hash"):
        with pytest.raises(ValueError, match="hash"):
            Shard(path, **{key: "f" * 64})
    blob = path.read_bytes()
    bad = tmp_path / "bad.bin"
    for length in (0, 10, 161, len(blob) - 1):
        bad.write_bytes(blob[:length])
        with pytest.raises(ValueError):
            Shard(bad)
    for offset in (0, 4, 31, 156, 201, -1):
        damaged = bytearray(blob)
        damaged[offset] ^= 1
        bad.write_bytes(damaged)
        with pytest.raises(ValueError, match="CRC32|magic"):
            Shard(bad)


@pytest.mark.parametrize("name,change,reason", [
    ("FairRoots.RootStateIdx", -1, "RootStateIdx"),
    ("FairCandidates.FirstActionIdx", -1, "FirstActionIdx"),
    ("FairOutcomes.CandIdx", 1, "outcome order"),
    ("FairOutcomes.OutcomeY", b"i", "type"),
])
def test_invalid_reference_even_with_valid_crcs(tmp_path, fair, name, change, reason):
    raw = bytearray(fair[0].read_bytes())
    end = _HEADER.size + _ENTRY.size * _HEADER.unpack_from(raw)[4]
    for offset in range(_HEADER.size, end, _ENTRY.size):
        entry = list(_ENTRY.unpack_from(raw, offset))
        if entry[0].rstrip(bytes(1)).decode() != name:
            continue
        start, size = entry[4:6]
        if isinstance(change, int):
            struct.pack_into("<i", raw, start, change)
            entry[-1] = crc32(raw[start:start+size])
        else:
            entry[1] = change
        _ENTRY.pack_into(raw, offset, *entry)
        break
    else:
        pytest.fail(name)
    struct.pack_into("<I", raw, _HEADER.size - 4, 0)
    struct.pack_into("<I", raw, _HEADER.size - 4, crc32(raw[:end]))
    path = tmp_path / "bad-index.bin"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=reason):
        Shard(path)


def test_real_rollout_lossless_and_optional_diagnostic(tmp_path, mock_evaluator):
    _, url, _ = mock_evaluator
    args = (f"model={url}/0", "first=6942100", "seeds=1", "workers=1", "async_batch=1", "async_games=2",
            "deterministic_search=1", "nn_dedup=1", "slim_wire=1", "rollout_k=8", "gumbel_m=3",
            "lethal_k=0", "mull_draws=1", "reply_mode=none", "sibling_log=first", "trailing_hp=1")
    expected, path = tmp_path / "games.jsonl", tmp_path / "games.bin"
    generate(expected, "rollout", *args)
    generate(path, "rollout", *args)
    games = records(expected)
    with Shard(path) as shard:
        assert shard.record_kind == 1 and len(shard) == len(games) == 2
        assert shard.tables["SearchQ"]["Value"].dtype == shard.tables["SiblingCandidates"]["SearchQ"].dtype == "<f8"
        assert shard.tables["Tokens"]["Attrs"].dtype == "<f4"
        assert shard.tables["Steps"]["OldLogProbValid"].any()
        assert len(shard.tables["Privileged"]["OppHandIds"]) > 0
        assert all(g["EotSamples"] and g["SiblingGroups"] and g["Turn0Samples"] for g in games)
        assert list(shard) == games
        batch = shard.state_batch([(0, 0), (1, 0)], {}, privileged=True)
        ref = pack_states([encode_state(g["Steps"][0], {}, privileged=True) for g in games], "cpu", privileged=True)
        assert batch.keys() == ref.keys() and all(torch.equal(batch[k], ref[k]) for k in batch)
        assert np.shares_memory(shard.tables["Tokens"]["Attrs"], np.frombuffer(shard._map, dtype="u1"))
    with Shard(path, privileged=False) as public:
        assert not any(t.startswith("Privileged") for t in public.tables)
        assert all("OppHandIds" not in s and "OppDeckCounts" not in s for s in public[0]["Steps"])
    assert any(g["MissedFreeDamageSeat1"] or g["MissedFreeDamageSeat2"] for g in games)
    for game in games:
        game["MissedFreeDamageSeat1"] = game["MissedFreeDamageSeat2"] = 0
    off = tmp_path / "off.bin"
    stats = generate(off, "rollout", *args, "track_missed_free_damage=0")
    assert stats["MissedFreeDamageSeat1"] == stats["MissedFreeDamageSeat2"] == 0
    assert list(read_shard(off)) == games

