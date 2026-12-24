from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import pytest
import torch

import autostone_fast_inference as fast
from autostone_gpu_server import AutoServer, InferenceWorker
from train_autostone import (AutoConfig, AutoStoneNet, eot_mask_tag_ids, load_checkpoint, pack_history, pack_states,
                             save_checkpoint)


CFG = AutoConfig(
    sem_dim=32, emb_dim=32, d_model=32, n_heads=4, ffn_dim=64,
    history_layers=1, state_layers=1, policy_hidden=32, value_hidden=32,
    history_mode="none", mask_eot_dead_features=True,
)
VOCAB_SIZE = 16
CUDA_BF16 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="CUDA BF16 device required",
)


def make_row(tokens, actions=None, *, eot=False):
    dense = np.linspace(-1, 1, CFG.dense_dim, dtype=np.float32)
    ids = np.arange(tokens, dtype=np.int32) % VOCAB_SIZE + 1
    zones = np.resize(np.array([6, 6, 1], dtype=np.uint8), tokens)
    row = dict(
        dense=dense, deck=np.array([2, 3], dtype=np.int32),
        deck_counts=np.array([1, 2], dtype=np.float32),
        played=np.array([4], dtype=np.int32), played_counts=np.array([2], dtype=np.float32),
        tok_ids=ids, tok_zone=zones, tok_slot=np.arange(tokens, dtype=np.uint8),
        tok_attrs=np.full((tokens, CFG.tok_attr_dim), .75, dtype=np.float32),
        tok_comp_ids=np.tile([4, 0, 0, 0, 0, 0], (tokens, 1)).astype(np.int32),
        tok_comp_roles=np.zeros((tokens, CFG.max_comp), dtype=np.uint8),
        ev_src=np.array([3], dtype=np.int32), ev_tgt=np.array([4], dtype=np.int32),
        ev_meta=np.array([[6 if eot else 3, 1, 0, 3, 2]], dtype=np.uint8),
        ev_delta=np.zeros((1, 6), dtype=np.float32),
    )
    if actions is not None:
        info = np.zeros((actions, 5), dtype=np.int16)
        info[:, 0] = np.arange(actions) % 12
        info[:, 1] = min(tokens, 2)
        info[:, 2] = -1
        row.update(act_info=info, act_ids=np.full((actions, 2), 5, dtype=np.int32),
                   act_flags=np.full((actions, 4), .25, dtype=np.float32))
    return row


def make_model(device, config=CFG):
    gen = torch.Generator().manual_seed(123)
    semantic = torch.randn((VOCAB_SIZE + 1, CFG.sem_dim), generator=gen)
    semantic[0].zero_()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        return AutoStoneNet(VOCAB_SIZE + 1, config, semantic.numpy()).eval().to(device)


def predict(model, opcode, rows, *, device="cuda", bf16=True):
    return fast.predict_fast(model, VOCAB_SIZE, model.config, opcode, rows, 1, device=device, bf16=bf16)


@pytest.mark.parametrize("role_vocab", [8, 9])
@pytest.mark.parametrize("premasked", [False, True])
def test_second_half_wire_role_matches_checkpoint(role_vocab, premasked):
    cfg = replace(CFG, comp_role_vocab=role_vocab)
    model = make_model("cpu", cfg)
    row = make_row(3, 2)
    row["tok_comp_roles"][0, 0] = 8
    if premasked:
        row["_premasked"] = True
    folded = {**row, "tok_comp_roles": row["tok_comp_roles"].copy()}
    if role_vocab == 8:
        folded["tok_comp_roles"][0, 0] = 2

    worker = InferenceWorker("cpu", False, False)
    try:
        for opcode in (1, 2, 3):
            expected = worker.predict(model, VOCAB_SIZE, cfg, opcode, [folded])
            actual = worker.predict(model, VOCAB_SIZE, cfg, opcode, [row])
            if opcode == 2:
                np.testing.assert_array_equal(actual, expected)
            else:
                assert actual[0][0] == expected[0][0]
                np.testing.assert_array_equal(actual[0][1], expected[0][1])
        assert row["tok_comp_roles"][0, 0] == 8
        row["tok_comp_roles"][0, 0] = 9
        with pytest.raises(ValueError, match="Invalid token component role"):
            worker.predict(model, VOCAB_SIZE, cfg, 1, [row])
    finally:
        worker.close()


def test_nine_role_serving_lookup_uses_correct_card_stride():
    table = torch.arange(27.0).reshape(-1, 1)
    lookup = fast._ServingLookup(table, None, role_vocab=9)
    torch.testing.assert_close(lookup(torch.tensor([1, 2]), torch.tensor([8, 2])), table[[17, 20]])


def eager(model, opcode, rows):
    worker = SimpleNamespace(device=torch.device("cuda"), bf16=True, fast_sampling=False)
    with torch.inference_mode():
        return InferenceWorker.predict(worker, model, VOCAB_SIZE, model.config, opcode, rows, tag406_id=1)


def assert_outputs(actual, expected, opcode):
    assert actual is not NotImplemented
    if opcode == 2:
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=.025, atol=.008)
    else:
        assert isinstance(actual, list)
        assert len(actual) == len(expected)
        for (value, policy), (expected_value, expected_policy) in zip(actual, expected):
            assert policy.dtype == np.float32
            np.testing.assert_allclose(value, expected_value, rtol=.025, atol=.008)
            np.testing.assert_allclose(policy, expected_policy, rtol=.025, atol=.008)


V2_CFG = replace(CFG, eot_mask_version=2, use_delta_head=True, delta_arch=2)
V2_TAGS = dict(tag406_id=3, global_strip_ids=frozenset({1, 2}), eot_strip_ids=frozenset({1, 2, 3, 4}))
V3_CFG = replace(V2_CFG, eot_mask_version=3, use_clock_head=True)
V3_TAGS = dict(tag406_id=3, global_strip_ids=frozenset({1, 2, 5, 6}), eot_strip_ids=frozenset(range(1, 7)))
NO_TAGS = dict(tag406_id=0, global_strip_ids=frozenset(), eot_strip_ids=frozenset())


def v2_rows():
    policy = make_row(8, 3)
    policy["tok_zone"][:] = [6, 7, 6, 7, 1, 3, 6, 8]
    policy["tok_slot"][:] = [0, 0, 1, 1, 0, 0, 2, 0]
    policy["act_info"][:, 1:3] = [[1, 8], [8, 2], [7, -1]]
    mid, opp, eot = (make_row(8, eot=own_eot) for own_eot in (False, True, True))
    opp["ev_meta"][-1, 1] = 0
    for row in (mid, opp, eot):
        for key in ("tok_zone", "tok_slot"):
            row[key][:] = policy[key]
    return policy, mid, opp, eot


def expected_v2(row, *, eot=False, policy=False):
    keep = [4, 5, 6, 7] if eot else [2, 3, 4, 5, 6, 7]
    result = row.copy()
    for key in ("tok_ids", "tok_slot", "tok_zone", "tok_attrs", "tok_comp_ids", "tok_comp_roles"):
        result[key] = row[key][keep]
    result["tok_slot"][:] = [0, 0, 0, 0] if eot else [0, 0, 0, 0, 1, 0]
    if eot:
        result["dense"] = row["dense"].copy()
        result["dense"][[76, 107]] = 0
        result["tok_attrs"][0, 11] = result["tok_attrs"][1, 2] = result["tok_attrs"][2, 9] = 0
    if policy:
        result["act_info"] = row["act_info"].copy()
        result["act_info"][:, 1:3] = [[-1, 6], [6, -1], [5, -1]]
    return result


def v3_rows():
    policy = make_row(13, 3)
    mid, opp, eot = (make_row(13, eot=own_eot) for own_eot in (False, True, True))
    opp["ev_meta"][-1, 1] = 0
    for row in (policy, mid, opp, eot):
        row["tok_zone"][:] = [6, 7, 6, 7, 6, 7, 1, 3, 6, 6, 8, 4, 7]
        row["tok_attrs"][9, 3] = 1  # Location.
    policy["act_info"][:, 1:3] = [[1, 13], [13, 6], [8, -1]]
    return policy, mid, opp, eot


def expected_v3(row, *, eot=False, policy=False, has_ids=True):
    if not has_ids:
        keep = list(range(13))
    elif eot:
        keep = list(range(6, 13))
    else:
        keep = [2, 3, *range(6, 13)]
    result = row.copy()
    for key in ("tok_ids", "tok_slot", "tok_zone", "tok_attrs", "tok_comp_ids", "tok_comp_roles"):
        result[key] = row[key][keep]
    zones = result["tok_zone"]
    result["tok_slot"][np.isin(zones, (3, 6, 7))] = 0
    result["tok_attrs"][keep.index(7), 9] = 0
    if eot:
        result["dense"] = row["dense"].copy()
        result["dense"][[76, 107]] = 0
        result["tok_attrs"][keep.index(6), 11] = result["tok_attrs"][keep.index(7), 2] = 0
        own_effects = np.isin(keep, (0, 2, 4, 8))
        result["tok_attrs"][own_effects, 9] = 0
    if policy and has_ids:
        result["act_info"] = row["act_info"].copy()
        result["act_info"][:, 1:3] = [[-1, 9], [9, -1], [4, -1]]
    return result


class VersionedFastInferenceTests(unittest.TestCase):
    def test_v1_value_slot_validation_only_runs_after_masking(self):
        row = make_row(3)
        row["tok_slot"] = np.array([0, 1, -1], dtype=np.int16)
        self.assertIs(fast.prepare_value_rows([row], CFG, 1)[0], row)
        row["ev_meta"][-1, 0] = 6
        with self.assertRaisesRegex(ValueError, "entity slot"):
            fast.prepare_value_rows([row], CFG, 1)

    def test_prepare_rows_and_post_strip_validation(self):
        policy, mid, opp, eot = v2_rows()
        rows = [policy]
        self.assertIs(fast.prepare_policy_rows(rows, V2_CFG), rows)
        clean_policy = fast.prepare_policy_rows(rows, V2_CFG, V2_TAGS["global_strip_ids"])[0]
        actual = [clean_policy, *fast.prepare_value_rows([mid, opp, eot], V2_CFG, **V2_TAGS)]
        expected = [expected_v2(policy, policy=True), expected_v2(mid), expected_v2(opp), expected_v2(eot, eot=True)]
        for a, b in zip(actual, expected):
            for key in b:
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)

        invalid = dict(policy, act_info=policy["act_info"].copy())
        invalid["act_info"][0, 2] = 9
        with self.assertRaisesRegex(ValueError, "action entity pointer"):
            fast.prepare_policy_rows([invalid], V2_CFG, V2_TAGS["global_strip_ids"])
        invalid = dict(mid, tok_slot=mid["tok_slot"].astype(np.int16))
        invalid["tok_slot"][-1] = -1
        with self.assertRaisesRegex(ValueError, "entity slot"):
            fast.prepare_value_rows([invalid], V2_CFG, **V2_TAGS)
        invalid.update(act_info=policy["act_info"])
        with self.assertRaisesRegex(ValueError, "entity slot"):
            fast.prepare_policy_rows([invalid], V2_CFG, V2_TAGS["global_strip_ids"])

    def test_eager_and_fast_worker_preprocess_all_opcodes(self):
        model = make_model("cpu", V2_CFG)
        policy, mid, opp, eot = v2_rows()
        queries = [(1, [policy], [expected_v2(policy, policy=True)]),
                   (2, [mid, opp, eot], [expected_v2(mid), expected_v2(opp), expected_v2(eot, eot=True)]),
                   (3, [policy, policy], [expected_v2(policy, policy=True)] * 2),
                   (4, [[mid, eot, opp]], [[expected_v2(mid), expected_v2(eot, eot=True),
                                           expected_v2(opp, eot=True)]])]
        eager_worker = InferenceWorker("cpu", False, False)
        fast_worker = InferenceWorker("cpu", False, False, fast_sampling=True)
        self.addCleanup(eager_worker.close)
        self.addCleanup(fast_worker.close)
        vocab = {str(i): i for i in range(1, VOCAB_SIZE + 1)}
        slot = (model, vocab, V2_CFG, *V2_TAGS.values())
        no_mask = replace(V2_CFG, eot_mask_version=1, mask_eot_dead_features=False)
        with patch.object(fast, "predict_fast_batch", wraps=fast.predict_fast_batch) as graph:
            for opcode, raw, clean in queries:
                expected = eager_worker.predict(model, VOCAB_SIZE, no_mask, opcode, clean)
                for worker in (eager_worker, fast_worker):
                    with self.subTest(opcode=opcode, fast=worker.fast_sampling):
                        actual = worker.submit(slot, opcode, raw)
                        if opcode == 2:
                            np.testing.assert_array_equal(actual, expected)
                        else:
                            for actual_pair, expected_pair in zip(actual, expected):
                                for a, b in zip(actual_pair, expected_pair):
                                    np.testing.assert_array_equal(a, b)
        self.assertEqual([call.args[3] for call in graph.call_args_list], [1, 2, 3])


@pytest.mark.parametrize("has_ids", [True, False])
def test_v3_eager_and_fast_workers_match_canonical_rows(has_ids):
    model = make_model("cpu", V3_CFG)
    policy, mid, opp, eot = v3_rows()
    rows = (policy, mid, opp, eot)
    snapshots = [{key: values.copy() for key, values in row.items()} for row in rows]
    for row in rows:
        for values in row.values():
            values.setflags(write=False)
    tags = V3_TAGS if has_ids else NO_TAGS
    clean_policy, clean_mid, clean_opp, clean_eot = (
        expected_v3(row, policy=i == 0, eot=i == 3, has_ids=has_ids) for i, row in enumerate(rows))
    actual = [*fast.prepare_policy_rows([policy], V3_CFG, tags["global_strip_ids"]),
              *fast.prepare_value_rows([mid, opp, eot], V3_CFG, **tags)]
    for row, reference in zip(actual, (clean_policy, clean_mid, clean_opp, clean_eot)):
        for key in row:
            np.testing.assert_array_equal(row[key], reference[key], err_msg=key)

    group = [mid, eot, opp]
    clean_group = [clean_mid, clean_eot, expected_v3(opp, eot=True, has_ids=has_ids)]
    eager_worker = InferenceWorker("cpu", False, False)
    fast_worker = InferenceWorker("cpu", False, False, fast_sampling=True)
    vocab = {str(i): i for i in range(1, VOCAB_SIZE + 1)}
    slot = (model, vocab, V3_CFG, *tags.values())
    unmasked = replace(V3_CFG, eot_mask_version=1, mask_eot_dead_features=False)
    try:
        for opcode, raw, clean in ((1, [policy], [clean_policy]), (2, [mid, opp, eot],
                                                                 [clean_mid, clean_opp, clean_eot]),
                                   (3, [policy, clean_policy], [clean_policy] * 2),
                                   (4, [group], [clean_group]), (5, [group], [clean_group])):
            expected = eager_worker.predict(model, VOCAB_SIZE, unmasked, opcode, clean)
            for worker in (eager_worker, fast_worker):
                result = worker.submit(slot, opcode, raw)
                if opcode == 2:
                    np.testing.assert_array_equal(result, expected)
                    np.testing.assert_array_equal(result, worker.submit(slot, opcode, [mid, opp, clean_eot]))
                else:
                    for actual_group, expected_group in zip(result, expected):
                        for a, b in zip(actual_group, expected_group):
                            np.testing.assert_array_equal(a, b)
    finally:
        eager_worker.close()
        fast_worker.close()
    for row, before in zip(rows, snapshots):
        for key in row:
            np.testing.assert_array_equal(row[key], before[key], err_msg=key)


def test_v3_eager_value_ignores_hand_aura_and_spell_counter_changes():
    model = make_model("cpu", V3_CFG)
    spell_tags = {"GLOBAL_SPELLS_PLAYED": 5, "GLOBAL_SPELL_SCHOOLS": 6}
    global_ids, eot_ids = eot_mask_tag_ids(spell_tags, V3_CFG)
    worker = InferenceWorker("cpu", False, False)
    try:
        for context, own_eot in (("mid-turn", False), ("own EOT", True)):
            base = make_row(4, eot=own_eot)
            base["tok_zone"][:] = [3, 3, 6, 6]
            base["tok_attrs"][2:, 0] = 0
            base["tok_attrs"][:2, 9] = [.2, .4]

            hand_slots = base["tok_slot"].copy()
            hand_slots[[0, 1]] = hand_slots[[1, 0]]
            hand_attrs = base["tok_attrs"].copy()
            hand_attrs[[0, 1], 9] = hand_attrs[[1, 0], 9]
            aura_slots = base["tok_slot"].copy()
            aura_slots[[2, 3]] = aura_slots[[3, 2]]
            variants = {
                "hand slots": dict(base, tok_slot=hand_slots),
                "hand attrs[9]": dict(base, tok_attrs=hand_attrs),
                "aura slots": dict(base, tok_slot=aura_slots),
            }
            for tag, tag_id in spell_tags.items():
                variant = base.copy()
                for key, values in base.items():
                    if key.startswith("tok_"):
                        variant[key] = np.concatenate((values, values[-1:]))
                variant["tok_ids"][-1] = tag_id
                variants[tag] = variant

            with torch.inference_mode():
                logits = worker.predict(model, VOCAB_SIZE, V3_CFG, 2, [base, *variants.values()],
                                        global_strip_ids=global_ids, eot_strip_ids=eot_ids)
            for name, logit in zip(variants, logits[1:]):
                np.testing.assert_array_equal(logit, logits[0], err_msg=f"{context}: {name}")
    finally:
        worker.close()


def test_v3_policy_cache_scopes_results_to_encoding():
    model = make_model("cpu", V3_CFG)
    policy, *_ = v3_rows()
    configs = [replace(V3_CFG, eot_mask_version=2), V3_CFG]
    vocab = {str(i): i for i in range(1, VOCAB_SIZE + 1)}
    worker = InferenceWorker("cpu", False, False, fast_sampling=True, policy_cache=True)
    try:
        results = []
        for cfg in configs:
            slot = (model, vocab, cfg, *NO_TAGS.values())
            expected = worker.submit(slot, 3, [policy])
            for _ in range(2):
                actual = worker.submit(slot, 3, [policy], policy_keys=[(b"same row",)])
                np.testing.assert_array_equal(actual[0][0], expected[0][0])
                np.testing.assert_array_equal(actual[0][1], expected[0][1])
            results.append(expected[0][0])
        assert results[0] != results[1]
        assert worker.sampling_stats(detailed=True)[3]["policy_cache_hits"] == 2
    finally:
        worker.close()


def test_v3_eot_uses_global_ids_without_explicit_eot_ids():
    _, _, _, eot = v3_rows()
    global_ids = V3_TAGS["global_strip_ids"]
    expected = [4, *range(7, 14)]
    row = fast.prepare_value_rows([eot], V3_CFG, V3_TAGS["tag406_id"], global_strip_ids=global_ids)[0]
    np.testing.assert_array_equal(row["tok_ids"], expected)
    row = fast.prepare_value_rows([eot], V3_CFG, global_strip_ids=global_ids, eot_strip_ids=frozenset())[0]
    np.testing.assert_array_equal(row["tok_ids"], [3, *expected])


def test_legacy_backend_accepts_loaded_v1_slot(tmp_path):
    path = tmp_path / "v1.pt"
    vocab = {"TAG_406": 1, **{str(i): i for i in range(2, VOCAB_SIZE + 1)}}
    save_checkpoint(path, make_model("cpu"), vocab)
    row = make_row(3, eot=True)

    def legacy_predict(model, vocab_size, cfg, opcode, rows, tag406_id=0, *, device, bf16):
        assert opcode == 2 and tag406_id == 1
        assert rows[0] is row
        return [0.25]

    worker = InferenceWorker("cpu", False, False, fast_sampling=True)
    try:
        worker.reload(0, path)
        assert worker.slots[0][5] == frozenset({1})
        with patch.dict("sys.modules", {"autostone_fast_inference": SimpleNamespace(predict_fast=legacy_predict)}):
            assert worker.submit(worker.slots[0], 2, [row]) == [0.25]
    finally:
        worker.close()


def test_checkpoint_hash_is_bound_to_loaded_bytes_and_not_protocol(tmp_path):
    path = tmp_path / "slot.pt"
    model = make_model("cpu")
    vocab = {str(i): i for i in range(1, VOCAB_SIZE + 1)}
    worker = InferenceWorker("cpu", False, False)
    try:
        with AutoServer(("127.0.0.1", 0), worker) as rpc:
            save_checkpoint(path, model, vocab)
            worker.reload(0, path)
            first = rpc.control({"op": "vocab"})
            assert first["checkpoint_sha256"] == sha256(path.read_bytes()).hexdigest()
            with torch.no_grad():
                model.pol_head2.bias.add_(1)
            save_checkpoint(path, model, vocab)
            assert rpc.control({"op": "vocab"}) == first
            worker.reload(0, path)
            second = rpc.control({"op": "vocab"})
            assert second["checkpoint_sha256"] == sha256(path.read_bytes()).hexdigest()
            assert first["checkpoint_sha256"] != second["checkpoint_sha256"]
            assert first["slim_config_id"] == second["slim_config_id"]
    finally:
        worker.close()


@CUDA_BF16
def test_v2_cuda_graph_matches_eager_on_supported_opcodes(monkeypatch):
    monkeypatch.setattr(fast, "_near_policy_tie", lambda logits, full_history=False: False)
    model = make_model("cuda", V2_CFG)
    worker = SimpleNamespace(device=torch.device("cuda"), bf16=True, fast_sampling=True)
    eager_worker = SimpleNamespace(device=worker.device, bf16=True, fast_sampling=False)
    policy, mid, opp, eot = v2_rows()
    for opcode, rows in ((1, [policy]), (2, [mid, opp, eot]), (3, [policy, policy]), (4, [[mid, eot, opp]])):
        expected = InferenceWorker.predict(eager_worker, model, VOCAB_SIZE, V2_CFG, opcode, rows, **V2_TAGS)
        actual = InferenceWorker.predict(worker, model, VOCAB_SIZE, V2_CFG, opcode, rows, **V2_TAGS)
        standalone = fast.predict_fast(model, VOCAB_SIZE, V2_CFG, opcode, rows,
                                       device="cuda", bf16=True, **V2_TAGS)
        if opcode == 4:
            assert standalone is NotImplemented
            for a, b in zip(actual[0], expected[0]):
                np.testing.assert_array_equal(a, b)
        else:
            assert_outputs(actual, expected, opcode)
            assert_outputs(standalone, expected, opcode)


@CUDA_BF16
@pytest.mark.parametrize("has_ids", [True, False])
def test_v3_cuda_graph_replays_with_eager_parity(monkeypatch, has_ids):
    monkeypatch.setattr(fast, "_near_policy_tie", lambda logits, full_history=False: False)
    model = make_model("cuda", V3_CFG)
    policy, mid, opp, eot = v3_rows()
    tags = V3_TAGS if has_ids else NO_TAGS
    vocab = {str(i): i for i in range(1, VOCAB_SIZE + 1)}
    slot = (model, vocab, V3_CFG, *tags.values())
    eager_worker = InferenceWorker("cuda", True, False)
    graph_worker = InferenceWorker("cuda", True, False, fast_sampling=True)
    try:
        for opcode, rows in ((1, [policy]), (2, [mid, opp, eot]), (3, [policy] * 2)):
            expected = eager_worker.submit(slot, opcode, rows)
            graph_worker.sampling_stats(reset=True)
            for _ in range(2):
                actual = graph_worker.submit(slot, opcode, rows)
                assert_outputs(np.asarray(actual) if opcode == 2 else actual, expected, opcode)
            # No-history opcodes 1 and 3 share the graph backend.
            details = graph_worker.sampling_stats(detailed=True)
            stats = next(iter(details.values()))
            assert stats["graph_batches"] == 2 and stats["eager_batches"] == 0, details
            assert stats["cache_hits"] >= 1 and stats["replay_ms"] > 0, details
            standalone = fast.predict_fast(model, VOCAB_SIZE, V3_CFG, opcode, rows,
                                           device="cuda", bf16=True, **tags)
            assert_outputs(standalone, expected, opcode)
    finally:
        eager_worker.close()
        graph_worker.close()


def test_unsupported_paths_fall_back():
    model = make_model("cpu")
    assert predict(model, 2, [], device="cpu") is NotImplemented
    assert predict(model, 4, [make_row(2)]) is NotImplemented
    assert predict(model, 2, [make_row(2)], bf16=False) is NotImplemented
    assert fast.predict_fast(model, VOCAB_SIZE, replace(CFG, history_mode="full"), 2,
                             [make_row(2)], device="cuda", bf16=True) is NotImplemented


def test_fixed_shape_buckets_and_eager_extremes():
    assert [fast._shape([make_row(5, 7)] * n, True)[0] for n in (1, 5, 17, 33, 65, 129, 257)] == [
        4, 16, 32, 64, 128, 256, 512]
    assert fast._shape([make_row(0, 0)], True) == (4, 32, 20, 8)
    assert fast._shape([make_row(21, 9)], True) == (4, 32, 28, 16)
    assert fast._shape([make_row(32, 32)], True) == (4, 32, 36, 32)
    assert fast._shape([make_row(37, 33)], True) == (4, 32, 48, 64)
    assert fast._shape([make_row(16)] * 65, False) == (128, 32, 20, 0)
    assert fast._shape([make_row(64)] * 512, False) == (512, 32, 64, 0)
    assert fast._shape([make_row(64, 64)] * 512, True) == (512, 32, 64, 64)
    assert fast._shape([make_row(4, 3)] * 513, True) is None
    assert fast._shape([make_row(65, 1)], True) is None
    assert fast._shape([make_row(4, 65)], True) is None
    row = make_row(4, 3)
    row["played"] = np.ones(33, dtype=np.int32)
    assert fast._shape([row], True) is None


def test_partitions_isolate_oversize_capture_failure_and_policy_ties(monkeypatch):
    calls = []

    def run(model, cfg, shape, rows, policy, device, stats):
        calls.append((shape, len(rows)))
        if shape[2] == 48:
            return NotImplemented
        return [(np.float32(len(row["tok_ids"])), np.zeros(len(row["act_info"]), np.float32)) for row in rows]

    monkeypatch.setattr(fast, "_graph_device", lambda *a: "cuda")
    monkeypatch.setattr(fast, "_run_graph", run)
    normal = make_row(21, 1)
    long_deck = make_row(12, 1)
    long_deck["deck"] = np.ones(33, np.int32)
    rows = [normal, make_row(8, 72), make_row(52, 1), make_row(65, 1), long_deck, make_row(37, 1),
            make_row(7, 2)] + [normal] * 514
    stats = Counter()
    results, retry = fast.predict_fast_batch(None, VOCAB_SIZE, CFG, 3, rows, device="cuda", bf16=True, stats=stats)
    assert retry == [1, 3, 4, 5, 6]
    assert [i for i, result in enumerate(results) if result is None] == [1, 3, 4, 5]
    assert [results[i][0] for i in (0, 2, 6, -1)] == [21, 52, 7, 21]
    assert calls == [((512, 32, 28, 8), 512), ((4, 32, 28, 8), 3), ((4, 32, 64, 8), 1),
                     ((4, 32, 48, 8), 1), ((4, 32, 20, 8), 1)]
    assert stats["graph_batches"] == 4 and stats["fallback_shape"] == 3


@pytest.mark.parametrize("policy", [False, True])
def test_async_partitions_coalesce_only_sparse_groups(policy):
    def row(tokens, actions):
        return make_row(tokens, actions if policy else None)

    mixed = [row(7, 3), row(37, 29), row(21, 10), row(20, 1)] * 16
    assert len(list(fast._partitions(mixed, policy, None))) == 3
    assert list(fast._partitions(mixed, policy, None, coalesce=True)) == [
        ((64, 32, 48, 32 if policy else 0), list(range(64)))]

    # Interleave sparse groups and dense ones. No oversized input may enter a graph.
    rows = [row(42, 28), row(65, 1), row(60, 57)] + [row(5, 1), row(22, 11)] * 128
    groups = list(fast._partitions(rows, policy, None, coalesce=True))
    assert groups == [
        ((128, 32, 20, 8 if policy else 0), list(range(3, len(rows), 2))),
        ((128, 32, 28, 16 if policy else 0), list(range(4, len(rows), 2))),
        ((4, 32, 64, 64 if policy else 0), [0, 2]),
        (None, [1]),
    ]


@CUDA_BF16
def test_staging_shape_changes_do_not_allocate_pinned_memory_during_capture():
    slot = fast.StagingSlot()
    batches = ([make_row(20, 8)] * 64, [make_row(64, 64)] * 512,
               [make_row(28, 16)] * 48 + [make_row(36, 32)] * 48)
    with patch.object(torch, "empty", side_effect=AssertionError("listener allocated during capture")):
        for rows in batches:
            fast.stage_coarse_batch(slot, CFG, rows, True, True)
            regions = sorted((buf.data_ptr(), buf.data_ptr() + buf.nbytes)
                             for tile in slot.values() for buf in (tile.host, tile.host_output))
            assert slot.storage.data_ptr() == regions[0][0]
            assert all(left[1] <= right[0] for left, right in zip(regions, regions[1:]))
            assert regions[-1][1] <= slot.storage.data_ptr() + slot.storage.nbytes


@CUDA_BF16
@torch.inference_mode()
def test_coarse_megabatch_bit_exact_across_r12a_shapes():
    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt"
    if not checkpoint.is_file():
        pytest.skip("Local r12a checkpoint required")
    model, vocab = load_checkpoint(checkpoint, "cuda")
    model.eval()
    shapes = [(19, 4), (21, 6), (35, 8), (38, 7), (28, 13), (31, 13), (47, 12), (51, 14),
              (20, 21), (26, 18), (29, 23), (40, 28), (32, 36), (42, 44), (47, 39), (57, 36)]
    rng = np.random.default_rng(2026)
    rows = [make_row(tokens, actions) for _ in range(32) for tokens, actions in shapes]
    for row in rows:
        for key in ("dense", "tok_attrs", "act_flags"):
            row[key][:] = rng.standard_normal(row[key].shape, dtype=np.float32)
        pointers = row["act_info"][:, 1:3]
        pointers[:] = rng.integers(0, len(row["tok_ids"]), pointers.shape)
    rows = fast.prepare_policy_rows(rows, model.config)

    def run(coarse):
        stats = Counter()
        values, retry = fast.predict_fast_batch(model, len(vocab), model.config, 3, rows, device="cuda",
                                                bf16=True, stats=stats, async_batch=True, coarse_buckets=coarse)
        assert not retry and not stats["fallback_cuda_error"]
        assert stats["graph_syncs"] == 1 + bool(stats["tie_graph_rows"])
        assert stats["graph_replays"] - stats["tie_graph_batches"] == (3 if coarse else 15)
        return [(value.tobytes(), policy.tobytes()) for value, policy in values]

    regular = run(False)
    assert run(True) == run(True) == regular


@CUDA_BF16
@torch.inference_mode()
def test_repeated_fp32_tiles_and_zero_tie_syncs(monkeypatch):
    model = make_model("cuda")
    model.pol_head2.weight.mul_(.001)
    rows = [make_row(8, 3) for _ in range(145)]
    for i, row in enumerate(rows):
        row["dense"] *= i / len(rows)
    sync = torch.cuda.Stream.synchronize
    seen = []

    def record(stream):
        seen.append(stream)
        sync(stream)

    monkeypatch.setattr(torch.cuda.Stream, "synchronize", record)

    def run(batch, expected):
        seen.clear()
        stats = Counter()
        output, retry = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, batch, device="cuda",
                                                bf16=True, stats=stats, async_batch=True, coarse_buckets=True)
        assert len(seen) == stats["graph_syncs"] == expected
        assert not retry and stats["tie_graph_syncs"] == expected - 1
        return [(v.tobytes(), p.tobytes()) for v, p in output]

    run([make_row(8, 1), make_row(24, 1), make_row(50, 1)] * 64, 1)
    expected = [result for start in range(0, len(rows), 64) for result in run(rows[start:start + 64], 2)]
    assert run(rows, 2) == expected
    assert len(fast._TIE_CACHE[model].graphs[(64, 32, 36, 16)].extra_tiles) == 1


@CUDA_BF16
@torch.inference_mode()
def test_stable_coarse_and_regular_match_with_repeated_shapes():
    model = make_model("cuda")
    rows = [make_row(17 if i % 2 else 47, 1) for i in range(129)]
    for i, row in enumerate(rows):
        row["dense"] *= i / len(rows)

    def run(coarse):
        stats = Counter()
        outputs = fast.predict_stable_batch(model, VOCAB_SIZE, CFG, 3, rows, device="cuda", bf16=True,
                                             stats=stats, eager_row=None, coarse_buckets=coarse)
        assert stats["graph_replays"] == (2 if coarse else 9)
        assert stats["graph_syncs"] == 1
        return [(value.tobytes(), logits.tobytes()) for value, logits in outputs]

    assert run(False) == run(True)


def test_async_fp32_retries_keep_missing_rows_and_input_order(monkeypatch):
    calls = []

    def run(model, cfg, shape, rows, policy, device, stats, *, fp32=False):
        calls.append((fp32, shape, len(rows)))
        if fp32 and shape[0] == 4:
            return NotImplemented
        return [(np.float32(row["index"] if fp32 else -1), np.zeros(len(row["act_info"]), np.float32))
                for row in rows]

    monkeypatch.setattr(fast, "_graph_device", lambda *a: "cuda")
    monkeypatch.setattr(fast, "_run_graph", run)
    rows = [make_row(21, 2) for _ in range(65)]
    rows.insert(1, make_row(65, 1))
    rows.insert(4, make_row(15, 65))
    rows.insert(7, dict(make_row(15, 2), played=np.ones(33, np.int32)))
    rows.insert(8, make_row(8, 1))
    for index, row in enumerate(rows):
        row["index"] = index
    stats = Counter()
    output, retry = fast.predict_fast_batch(None, VOCAB_SIZE, CFG, 3, rows, device="cuda", bf16=True,
                                            stats=stats, async_batch=True)
    assert retry == [1, 4, 7, 68]
    assert [i for i, result in enumerate(output) if result is None] == [1, 4, 7]
    assert output[8][0] == output[68][0] == -1
    assert all(item[0] == i for i, item in enumerate(output) if i not in retry and i != 8)
    assert calls[-2:] == [(True, (64, 32, 36, 16), 64), (True, (4, 32, 36, 16), 1)]
    assert stats["tie_graph_rows"] == 64 and stats["fallback_shape"] == 3


@CUDA_BF16
@torch.inference_mode()
def test_async_fp32_tie_graph_matches_fp32_eager_on_r12a():
    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt"
    if not checkpoint.is_file():
        pytest.skip("Local r12a checkpoint required")
    model, vocab = load_checkpoint(checkpoint, "cuda")
    model.eval()
    rows = [make_row(t, a) for t, a in ((5, 4), (27, 7), (45, 3), (64, 64))]
    for row in rows:
        # Near-identical, but distinguishable actions survive the true-tie filter.
        row["act_info"][:] = row["act_info"][0]
        row["act_flags"][:, 0] += np.linspace(0, .001, len(row["act_info"]))
    rows = fast.prepare_policy_rows(rows, model.config)
    eager_worker = SimpleNamespace(device=torch.device("cuda"), bf16=False, fast_sampling=False)
    expected = InferenceWorker._predict_eager(eager_worker, model, model.config, 3, rows, None)
    for _ in range(2):
        stats = Counter()
        actual, retry = fast.predict_fast_batch(model, len(vocab), model.config, 3, rows, device="cuda",
                                                bf16=True, stats=stats, async_batch=True)
        assert not retry and stats["tie_graph_rows"] == len(rows)
        assert stats["graph_batches"] == 2 and stats["tie_graph_batches"] == 1
        assert 0 < stats["peak_tie_cache_bytes"] <= 512 * 1024**2
        for (value, logits), (ref_value, ref_logits) in zip(actual, expected):
            np.testing.assert_allclose(value, ref_value, rtol=1e-5, atol=3e-5)
            np.testing.assert_allclose(logits, ref_logits, rtol=1e-5, atol=3e-5)
    assert stats["cache_hits"] == 2 and not stats["captures"]
    assert fast._TIE_CACHE[model].serving.project_components.tables[0].dtype == torch.float32
    assert fast._CACHE[model].serving.project_components.tables[0].dtype == torch.bfloat16


@CUDA_BF16
@torch.inference_mode()
def test_async_worker_retries_ties_without_eager_dispatch():
    model = make_model("cuda")
    model.pol_head2.weight.mul_(.001)
    rows = [make_row(5, 1)] + [make_row(8, 3), make_row(23, 5)] * 4
    slot = (model, dict.fromkeys(range(VOCAB_SIZE)), CFG, 0)
    worker = InferenceWorker("cuda", True, False, fast_sampling=True, async_batch=True)
    try:
        with patch.object(InferenceWorker, "_predict_eager", side_effect=AssertionError("unexpected eager")):
            output = worker.submit(slot, 3, rows)
            second = worker.submit(slot, 3, rows)
        stats = worker.sampling_stats(detailed=True)[3]
        assert stats["tie_graph_rows"] == stats["tie_rows"] == 16
        assert stats["tie_graph_batches"] == 2 and stats["graph_batches"] == 4
        assert stats["graph_rows"] == 18 and stats["eager_rows"] == stats["errors"] == 0
        assert stats["peak_tie_cache_bytes"] == sum(c.graph_bytes for c in fast._TIE_CACHE.values())
        assert_outputs(output, eager(model, 3, rows), 3)
        for first, replay in zip(output, second):
            np.testing.assert_array_equal(first[1], replay[1])
    finally:
        worker.close()


@CUDA_BF16
@torch.inference_mode()
@pytest.mark.parametrize("failure", ["capture", "budget"])
def test_async_fp32_failure_preserves_eager_retry(monkeypatch, failure):
    model = make_model("cuda")
    model.pol_head2.weight.mul_(.001)
    rows = [make_row(5, 1), make_row(8, 3)]
    capture = fast._Graph.capture

    def fail_retry(graph, *args):
        if graph.fp32:
            raise RuntimeError("operation not supported during capture")
        capture(graph, *args)

    if failure == "capture":
        monkeypatch.setattr(fast._Graph, "capture", fail_retry)
    else:
        monkeypatch.setattr(fast, "_MAX_TIE_GRAPH_BYTES", 1)
    stats = Counter()
    for _ in range(2):
        output, retry = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, rows, device="cuda",
                                                bf16=True, stats=stats, async_batch=True)
        assert retry == [1] and output[1] is not None
    assert stats["tie_graph_rows"] == 0 and not fast._TIE_CACHE[model].graphs
    if failure == "capture":
        assert stats["fallback_cuda_error"] == stats["fallback_cached_failure"] == 1
    else:
        assert stats["fallback_graph_budget"] == 2 and stats["capture_attempts"] == 1


@CUDA_BF16
@torch.inference_mode()
def test_serving_tables_bit_exact_on_r12a():
    checkpoint = Path(__file__).resolve().parents[1] / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt"
    if not checkpoint.is_file():
        pytest.skip("Local r12a checkpoint required")
    model, vocab = load_checkpoint(checkpoint, "cuda")
    model.eval()
    count = len(vocab) + 1
    generator = torch.Generator(device="cuda").manual_seed(123)
    serving, size = fast._serving_model(model, "cuda")
    comp_table = serving.project_components.tables[0]
    assert comp_table.shape == (count * 8, model.config.emb_dim) and comp_table.dtype == torch.bfloat16
    assert size == fast._serving_bytes(serving)
    # Include GEMMs with both BF16 reduction orders on Ada (3456 and 3840 components).
    for b, t, a in ((4, 20, 8), (16, 36, 64), (32, 20, 32), (128, 28, 32), (512, 64, 64)):
        graph = fast._Graph(model.config, (b, 32, t, a), "cuda")
        graph.pack([make_row(t, a)] * (b - 1))
        graph.device.copy_(graph.host)
        batch = graph.batch
        for key in ("deck", "played", "tok_ids", "tok_comp_ids", "act_ids"):
            batch[key][:-1].random_(count, generator=generator)
        batch["tok_comp_ids"][0, 0].zero_()
        batch["tok_comp_roles"][:-1].random_(8, generator=generator)
        batch["act_info"][:-1, :, 1:3].random_(-2, t + 1, generator=generator)
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            expected = model(batch, return_rep=True)
            actual = serving(batch, return_rep=True)
            for key, values in expected.items():
                assert torch.equal(actual[key].contiguous().view(torch.uint8), values.contiguous().view(torch.uint8)), key
            # Warm shapes require no per-token component projection.
            with patch.object(model.comp_proj, "forward", side_effect=AssertionError("recomputed components")):
                serving(batch)


@CUDA_BF16
@torch.inference_mode()
def test_serving_tables_apply_unknown_mapping_and_component_mask():
    model = make_model("cuda")
    model.unknown_card_id_start = 5
    serving, _ = fast._serving_model(model, "cuda")
    rows = [make_row(20, 8)] * 4
    rows[0]["tok_comp_ids"][:] = [0, 3, 4, 5, 6, 7]
    rows[0]["tok_comp_roles"][:] = [7, 2, 3, 4, 5, 6]
    batch = pack_states(rows, "cuda", config=CFG)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = serving(batch, return_rep=True)
        expected = model(batch, return_rep=True)
    for key, values in expected.items():
        assert torch.equal(actual[key], values), key


@CUDA_BF16
@pytest.mark.parametrize("opcode", [2, 3])
def test_worker_512_partial_eager_stats_and_order(opcode):
    model = make_model("cuda")
    slot = (model, dict.fromkeys(range(VOCAB_SIZE)), CFG, 0)
    worker = InferenceWorker("cuda", True, False, fast_sampling=True, fast_batch=512)
    normal = make_row(12, 1 if opcode == 3 else None)
    large = make_row(52, 1 if opcode == 3 else None)
    oversize = make_row(12, 72) if opcode == 3 else make_row(65)
    rows = [normal] * 510
    rows.insert(7, large)
    rows.insert(20, oversize)
    try:
        actual = worker.submit(slot, opcode, rows)
        assert len(actual) == 512
        for i in (0, 7, 20, 511):
            result = actual[i:i + 1]
            assert_outputs(np.asarray(result) if opcode == 2 else result, eager(model, opcode, [rows[i]]), opcode)
        stats = worker.sampling_stats(detailed=True)[opcode]
        assert stats["batch_sizes"] == {512: 1}
        assert (stats["graph_batches"], stats["graph_rows"], stats["eager_rows"]) == (2, 511, 1)
        assert stats["tie_rows"] == 0 and stats["fallback_shape"] == 1
    finally:
        worker.close()


def with_history(row, length):
    events = np.arange(length, dtype=np.int32)
    return dict(row, ev_src=events % VOCAB_SIZE + 1, ev_tgt=(events + 3) % VOCAB_SIZE + 1,
                ev_meta=np.stack((events % 16, events % 2, events % 7, events % 16, events % 64), axis=1),
                ev_delta=np.broadcast_to((events % 9).astype(np.float32)[:, None], (length, 6)).copy())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA_BF16)])
@pytest.mark.parametrize("full", [False, True])
def test_exact_eager_pack_matches_original(device, full, monkeypatch):
    cfg = replace(CFG, history_mode="full" if full else "none", max_events=5)
    rows = [with_history(make_row(3, 3), 9), with_history(make_row(0, 0), 0)] if full else [make_row(0)]
    if full:
        # The individual fields need not share a padded width in the eager packer.
        for key in ("deck_counts", "act_ids", "tok_comp_roles", "ev_delta"):
            rows[0][key] = rows[0][key][:-1]
        rows[0]["tok_attrs"] = rows[0]["tok_attrs"][::2]
    histories = [{key: row[key][-cfg.max_events:] if full else row[key][:0]
                  for key in fast.EVENT_FIELDS} for row in rows]
    expected = pack_states(rows, "cpu", config=cfg) | pack_history(histories, "cpu")
    calls = []
    original_to = torch.Tensor.to

    def record_to(tensor, dest):
        calls.append((tensor.device.type, tensor.dtype, tensor.ndim, dest))
        return original_to(tensor, dest)

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "to", record_to)
        actual = fast.pack_eager_batch(rows, histories, device, cfg)
    assert calls == [("cpu", torch.uint8, 1, device)]
    assert actual.keys() == expected.keys()
    assert len({tensor.untyped_storage().data_ptr() for tensor in actual.values()}) == 1
    for key, tensor in actual.items():
        assert tensor.device.type == device
        assert tensor.is_contiguous()
        assert tensor.data_ptr() % tensor.element_size() == 0
        torch.testing.assert_close(tensor.cpu(), expected[key], rtol=0, atol=0)


@CUDA_BF16
@pytest.mark.parametrize(("history_mode", "tie"), [("none", False), ("none", True),
                                                  ("full", False), ("full", True)])
def test_exact_eager_fallback_matches_original(history_mode, tie, monkeypatch):
    cfg = replace(CFG, history_mode=history_mode, max_events=5)
    model = make_model("cuda", cfg)
    worker = SimpleNamespace(device=torch.device("cuda"), bf16=True, fast_sampling=True)
    rows = [with_history(make_row(5, 0), 0), with_history(make_row(3, 2), 9)]
    retry_subset = history_mode == "none" and tie
    eager_rows = rows[1:] if retry_subset else rows
    expected = eager(model, 3, eager_rows)
    graph_result = [(np.float32(1), np.empty(0, dtype=np.float32)), expected[-1]]
    if retry_subset:
        expected = graph_result[:1] + expected
    monkeypatch.setattr(fast, "predict_fast_batch", lambda *a, **kw: (graph_result.copy(), [1])
                        if tie else NotImplemented)
    original_pack = fast.pack_eager_batch
    packed = []

    def record_pack(pack_rows, histories, device, config):
        assert len(pack_rows) == len(eager_rows)
        assert all(row is expected_row for row, expected_row in zip(pack_rows, eager_rows))
        for row, history in zip(pack_rows, histories):
            for key in fast.EVENT_FIELDS:
                expected_history = row[key][-cfg.max_events:] if history_mode == "full" else row[key][:0]
                np.testing.assert_array_equal(history[key], expected_history)
        packed.append(True)
        return original_pack(pack_rows, histories, device, config)

    monkeypatch.setattr(fast, "pack_eager_batch", record_pack)
    stats = Counter()
    actual = InferenceWorker.predict(worker, model, VOCAB_SIZE, cfg, 3, rows, sampling=stats)
    assert packed == [True]
    assert stats["tie_rows"] == int(tie)
    assert stats["eager_rows"] == len(eager_rows)
    assert 0 < stats["eager_pack_ms"] <= stats["eager_ms"]
    assert len(actual) == len(expected)
    for (value, policy), (expected_value, expected_policy) in zip(actual, expected):
        assert value == expected_value
        np.testing.assert_array_equal(policy, expected_policy)

    if not tie:
        monkeypatch.delattr(fast, "pack_eager_batch")
        legacy = InferenceWorker.predict(worker, model, VOCAB_SIZE, cfg, 3, rows)
        for (value, policy), (expected_value, expected_policy) in zip(legacy, expected):
            assert value == expected_value
            np.testing.assert_array_equal(policy, expected_policy)


def test_full_history_graph_shape_limits():
    short = with_history(make_row(8, 1), 21)
    long = with_history(make_row(8, 1), 290)
    assert fast._shape([short], True, 256) == (1, 32, 64, 64, 32)
    assert fast._shape([short] * 5, True, 256) == (16, 32, 64, 64, 32)
    assert fast._shape([long] * 4, True, 256) == (4, 32, 64, 64, 256)
    assert fast._shape([long] * 5, True, 256) is None
    assert fast._shape([short] * 17, True, 256) is None
    assert fast._shape([long] * 32, False, 256) == (32, 32, 64, 0, 256)
    assert fast._shape([long] * 33, False, 256) is None


@CUDA_BF16
def test_full_history_graph_truncation_padding_and_reuse():
    cfg = replace(CFG, history_mode="full", max_events=40)
    model = make_model("cuda", cfg)
    short = with_history(make_row(6, 1), 3)
    long = with_history(make_row(7, 1), 48)
    empty = with_history(make_row(3, 0), 0)
    rows = [empty, long, short]
    assert_outputs(predict(model, 3, rows), eager(model, 3, rows), 3)

    cache = fast._CACHE[model]
    graph = next(iter(cache.graphs.values()))
    assert graph.event_lengths.tolist() == [0, 40, 3, 0]
    for key in fast.EVENT_FIELDS:
        np.testing.assert_array_equal(graph.views[key][1], long[key][-40:])
        np.testing.assert_array_equal(graph.views[key][2, :3], short[key])
        assert not graph.views[key][2, 3:].any()

    stats = Counter()
    rows = [long, empty]
    with torch.inference_mode():
        for _ in range(3):
            output, retry = fast.predict_fast_batch(model, VOCAB_SIZE, cfg, 3, rows, device="cuda",
                                                    bf16=True, stats=stats)
            assert not retry
            assert_outputs(output, eager(model, 3, rows), 3)
    assert stats["cache_hits"] == 3 and stats["captures"] == stats["cache_evictions"] == 0
    assert graph.event_lengths.tolist() == [40, 0, 0, 0]
    assert_outputs(predict(model, 2, [with_history(make_row(5, eot=True), 0)]),
                   eager(model, 2, [with_history(make_row(5, eot=True), 0)]), 2)


@pytest.mark.parametrize(("key", "index", "value", "message"), [
    ("ev_src", 0, VOCAB_SIZE + 1, "Card ID"),
    ("tok_comp_ids", (0, 0), -1, "Card ID"),
    ("ev_meta", (0, 4), 64, "event metadata"),
    ("tok_zone", 0, 9, "entity zone"),
    ("tok_comp_roles", (0, 0), 8, "component role"),
    ("act_info", (0, 0), 12, "action type"),
    ("act_info", (0, 1), 3, "entity pointer"),
])
def test_validation_includes_discarded_history(key, index, value, message):
    row = make_row(2, 1)
    row[key][index] = value
    with pytest.raises(ValueError, match=message):
        fast._validate([row], CFG, VOCAB_SIZE, True, 256)


@CUDA_BF16
def test_eager_parity_variable_shapes_empty_actions_and_eot(monkeypatch):
    monkeypatch.setattr(fast, "_near_policy_tie", lambda logits, full_history=False: False)
    model = make_model("cuda")
    first = [make_row(3, 4, eot=True), make_row(0, 0), make_row(7, 2)]
    second = [make_row(4, 2), make_row(1, 1), make_row(8, 5)]
    retained = predict(model, 3, first)
    snapshot = [(value, logits.copy()) for value, logits in retained]
    assert_outputs(retained, eager(model, 3, first), 3)
    assert_outputs(predict(model, 3, second), eager(model, 3, second), 3)
    for (value, logits), (old_value, old_logits) in zip(retained, snapshot):
        assert value == old_value
        np.testing.assert_array_equal(logits, old_logits)
    for row in (make_row(7, 5), make_row(0, 0)):
        assert_outputs(predict(model, 1, [row]), eager(model, 1, [row]), 1)
    eot = make_row(6, eot=True)
    before = {key: array.copy() for key, array in eot.items()}
    value_rows = [eot, make_row(7), make_row(0)]
    assert_outputs(predict(model, 2, value_rows), eager(model, 2, value_rows), 2)
    for key, values in before.items():
        np.testing.assert_array_equal(eot[key], values)


@CUDA_BF16
def test_cache_concurrent_replay_and_model_release():
    model = make_model("cuda")
    inputs = [[make_row(n, 1)] for n in (2, 4, 8)]
    expected = [eager(model, 1, rows) for rows in inputs]
    with ThreadPoolExecutor(3) as executor:
        outputs = list(executor.map(lambda rows: predict(model, 1, rows), inputs))
    for actual, reference in zip(outputs, expected):
        assert_outputs(actual, reference, 1)
    assert len(fast._CACHE[model].graphs) == 1
    model_ref = weakref.ref(model)
    cache_ref = weakref.ref(fast._CACHE[model])
    del model
    gc.collect()
    assert model_ref() is None
    assert cache_ref() is None


@CUDA_BF16
def test_capture_failure_falls_back_once_and_cache_is_bounded(monkeypatch):
    model = make_model("cuda")
    original = fast._Graph.capture
    attempts = []

    def failing_capture(graph, model, stream, pool):
        attempts.append(graph.actions)
        raise RuntimeError("operation not supported during capture")

    monkeypatch.setattr(fast._Graph, "capture", failing_capture)
    rows = [make_row(2, 1)]
    assert predict(model, 1, rows) is NotImplemented
    assert predict(model, 1, rows) is NotImplemented
    assert len(attempts) == 1
    monkeypatch.setattr(fast._Graph, "capture", original)
    monkeypatch.setattr(fast, "_MAX_GRAPHS", 1)
    next_rows = [make_row(3)]
    for _ in range(3):
        assert_outputs(predict(model, 2, next_rows), eager(model, 2, next_rows), 2)
        assert predict(model, 1, rows) is NotImplemented
        assert predict(model, 1, [make_row(33, 1)]) is NotImplemented
    assert len(fast._CACHE[model].graphs) == 1
    assert predict(model, 1, [make_row(2, 65)]) is NotImplemented


@CUDA_BF16
def test_graph_budget_reuses_compatible_larger_bucket(monkeypatch):
    model = make_model("cuda")
    monkeypatch.setattr(fast, "_MAX_GRAPHS", 1)
    warmup = [make_row(27, 1)] * 5
    assert_outputs(predict(model, 3, warmup), eager(model, 3, warmup), 3)
    rows = [make_row(15, 1)]
    stats = Counter()
    with torch.inference_mode():
        actual, retry = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 3, rows, device="cuda",
                                                bf16=True, stats=stats)
    assert not retry and stats["cache_hits"] == 1 and stats["capture_attempts"] == 0
    assert_outputs(actual, eager(model, 3, rows), 3)
    assert predict(model, 2, [make_row(15)]) is NotImplemented
    assert predict(model, 3, [make_row(29, 1)]) is NotImplemented


@CUDA_BF16
def test_shared_pool_stabilizes_with_out_of_order_policy_and_value_replays():
    model = make_model("cuda")
    jobs = [(1, [make_row(2, 1)]), (3, [make_row(34, 1)] * 5),
            (2, [make_row(7, eot=True)] * 6), (3, [make_row(21, 1)] * 3)]
    expected = [eager(model, opcode, rows) for opcode, rows in jobs]
    device = torch.device("cuda", torch.cuda.current_device())
    stats = Counter()

    def run(i):
        opcode, rows = jobs[i]
        if opcode == 2:
            rows = fast.prepare_value_rows(rows, CFG, 1)
        with torch.inference_mode():
            outputs, retry = fast.predict_fast_batch(model, VOCAB_SIZE, CFG, opcode, rows, device=device,
                                                     bf16=True, stats=stats)
        assert not retry
        assert_outputs(outputs, expected[i], opcode)

    for i in range(len(jobs)):
        run(i)
    cache = fast._CACHE[model]
    assert len(cache.graphs) == 4
    assert {graph.graph.pool() for graph in cache.graphs.values()} == {cache.pool}
    reserved = torch.cuda.memory_reserved(device)
    for _ in range(16):
        for i in (2, 1, 3, 0):
            run(i)
    assert stats["capture_attempts"] == stats["captures"] == 4
    assert stats["cache_hits"] == 64
    assert stats["cache_evictions"] == 0
    assert torch.cuda.memory_reserved(device) == reserved


@CUDA_BF16
@pytest.mark.parametrize("pressure", ["pool", "device", "oom"])
def test_graph_budget_releases_pool_without_recapture(monkeypatch, pressure):
    model = make_model("cuda")
    rows = [make_row(2, 1)]
    first = predict(model, 1, rows)
    assert_outputs(first, eager(model, 1, rows), 1)
    cache = fast._CACHE[model]
    pool = cache.pool
    if pressure == "pool":
        monkeypatch.setattr(fast, "_MAX_GRAPH_BYTES", 1)
    elif pressure == "device":
        cache.next_pressure_check = 0
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 24 * 1024**3))
    else:
        def fail_capture(*args):
            raise torch.OutOfMemoryError("test capture OOM")

        monkeypatch.setattr(fast._Graph, "capture", fail_capture)
    stats = Counter()
    with torch.inference_mode():
        for _ in range(4):
            assert fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 1, [make_row(33, 1)],
                                           device="cuda", bf16=True, stats=stats) is NotImplemented
            assert fast.predict_fast_batch(model, VOCAB_SIZE, CFG, 1, rows,
                                           device="cuda", bf16=True, stats=stats) is NotImplemented
    assert stats["capture_attempts"] == (0 if pressure == "device" else 1)
    assert stats["cache_evictions"] == 1
    assert cache.disabled and not cache.graphs
    assert all(segment.get("segment_pool_id") != pool for segment in torch.cuda.memory_snapshot())


@CUDA_BF16
def test_near_policy_tie_uses_eager_fallback():
    model = make_model("cuda")
    row = make_row(2, 2)
    row["act_info"][1] = row["act_info"][0]
    assert predict(model, 1, [row]) is NotImplemented
    assert len(fast._CACHE[model].graphs) == 1
    assert_outputs(predict(model, 1, [make_row(2, 1)]), eager(model, 1, [make_row(2, 1)]), 1)
    assert fast._near_policy_tie(np.array([-3.78125, -3.75], dtype=np.float32))
    assert not fast._near_policy_tie(np.array([-3.8125, -3.75], dtype=np.float32))


@CUDA_BF16
@pytest.mark.parametrize(("opcode", "message"), [(1, "Nonfinite inference"), (2, "Nonfinite value")])
def test_nonfinite_output_is_rejected(opcode, message):
    model = make_model("cuda")
    row = make_row(2, 1 if opcode == 1 else None)
    row["dense"].fill(np.nan)
    with pytest.raises(ValueError, match=message):
        predict(model, opcode, [row])
