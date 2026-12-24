"""Cross-language parity and boundary checks for the history-free wire format."""

import json
import struct
import subprocess
from threading import Thread
from unittest.mock import patch

import numpy as np
import pytest
import torch

import autostone_fast_inference as fast
import autostone_gpu_server as server
import autostone_native_validate as native
from train_autostone import AutoConfig, AutoStoneNet, DEFAULT_DOTNET, EXP, eot_mask_tag_ids


WORKER = EXP / "bin/Release/net10.0/Experiment.dll"
CHECKPOINT = EXP.parent / "checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt"
VOCAB = {tag: i + 1 for i, tag in enumerate((
    "TAG_394", "TAG_418", "TAG_406", "TAG_417", "GLOBAL_SPELLS_PLAYED", "GLOBAL_SPELL_SCHOOLS"
))}


def make_slot(version=3, *, enabled=True, history="none"):
    cfg = AutoConfig(sem_dim=32, emb_dim=32, d_model=32, n_heads=4, ffn_dim=64, history_layers=1,
                     state_layers=1, policy_hidden=32, value_hidden=32, history_mode=history,
                     mask_eot_dead_features=enabled, eot_mask_version=version)
    semantic = np.zeros((len(VOCAB) + 1, cfg.sem_dim), np.float32)
    model = AutoStoneNet(len(semantic), cfg, semantic).eval()
    return model, VOCAB, cfg, VOCAB["TAG_406"], *eot_mask_tag_ids(VOCAB, cfg)


@pytest.mark.skipif(not (WORKER.is_file() and DEFAULT_DOTNET.is_file()), reason="Build Experiment in Release first")
@pytest.mark.parametrize("version,mode", [(1, "unmasked"), (1, "cpu"), (2, "cpu"), (3, "cpu"),
                                          (3, "aot_bf16"), (3, "graph_bf16")])
def test_csharp_slim_wire_logits_and_fields(version, mode):
    cuda = mode.endswith("_bf16")
    if cuda and not (CHECKPOINT.is_file() and torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("Requires r12a and CUDA BF16")
    graph = mode == "graph_bf16"
    worker = server.InferenceWorker("cuda" if cuda else "cpu", cuda, False,
                                    fast_sampling=graph, fast_batch=512 if graph else None)
    seen = {}
    submit = worker.submit

    def compare(loaded, op, rows):
        _, _, cfg, tag, global_ids, eot_ids = loaded
        if not rows[0].get("_premasked"):
            seen[op] = (fast.prepare_value_rows(rows, cfg, tag, global_strip_ids=global_ids,
                                                eot_strip_ids=eot_ids) if op == 2
                        else fast.prepare_policy_rows(rows, cfg, global_ids))
        else:
            expected = seen.pop(op)
            assert len(rows) == len(expected)
            for raw, slim in zip(expected, rows):
                meta = raw["ev_meta"]
                assert slim["_is_own_eot"] == bool(len(meta) and tuple(meta[-1, :2]) == (6, 1))
                assert not len(slim["ev_meta"])
                for key, values in raw.items():
                    if not key.startswith("ev_"):
                        assert values.shape == slim[key].shape and values.tobytes() == slim[key].tobytes(), key
        return submit(loaded, op, rows)

    worker.submit = compare
    try:
        if cuda:
            worker.reload(0, CHECKPOINT)
            if not graph:
                model, *rest = worker.slots[0]
                worker.slots[0] = (torch.compile(model, backend="aot_eager", dynamic=True), *rest)
        else:
            worker.slots[0] = make_slot(version, enabled=mode != "unmasked")
        with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
            thread = Thread(target=rpc.serve_forever, daemon=True)
            thread.start()
            try:
                run = subprocess.run([DEFAULT_DOTNET, WORKER, "autostone-wire-verify",
                                      f"gpu:127.0.0.1:{rpc.server_address[1]}/0"],
                                     capture_output=True, encoding="utf-8", errors="replace", timeout=180)
                assert run.returncode == 0, run.stderr
                assert json.loads(run.stdout) == {"states": 36, "passed": True}
                assert not seen and rpc.counts == {op: 1 for op in (1, 2, 3, 11, 12, 13)}
                if graph:
                    stats = worker.sampling_stats(detailed=True)
                    assert stats[2]["graph_rows"] == 72 and stats[3]["cache_hits"] > 0
            finally:
                rpc.shutdown()
                thread.join()
    finally:
        worker.close()


@pytest.fixture
def slim_handler():
    worker = server.InferenceWorker("cpu", False, False, fast_sampling=True)
    worker.slots[0] = make_slot()
    try:
        with server.AutoServer(("127.0.0.1", 0), worker) as rpc:
            handler = object.__new__(server.Handler)
            handler.server = rpc
            options = rpc.control({"op": "vocab"})
            assert options["global_strip_ids"] == [1, 2, 5, 6] and options["eot_strip_ids"] == list(range(1, 7))
            header = server.REQUEST_HEADER.pack(13, 0, 1) + server.SLIM_HEADER.pack(3, 1, options["slim_config_id"])
            yield handler, header
    finally:
        worker.close()


def slim_row(**overrides):
    fields = dict(flags=b"\x01", dense=bytes(128 * 4), deck=struct.pack("<iif", 1, 1, 1),
                  played=struct.pack("<iif", 1, 0, 1), tokens=struct.pack("<iiBB", 1, 6, 8, 255),
                  attrs=bytes(44 * 4), components=bytes(24), roles=bytes(6),
                  actions=struct.pack("<i5h2i", 1, 11, -7, 1, 0, 0, 6, 0), action_flags=bytes(16))
    fields.update(overrides)
    return b"".join(fields.values())


def test_slim_header_rejects_wrong_slot_configuration(slim_handler):
    handler, header = slim_handler
    worker = handler.server.worker
    with patch.object(worker, "submit") as submit:
        for offset in (4, 5, 6):
            changed = bytearray(header)
            changed[offset] ^= 1
            with pytest.raises(ValueError, match="configuration"):
                handler.infer(bytes(changed) + slim_row())
        for data in (slim_row(flags=b"\x00"), slim_row(flags=b"\x05"), slim_row() + b"\x00",
                     slim_row()[:-1], *(slim_row(**{name: struct.pack("<i", limit + 1)})
                                        for name, limit in (("deck", 65535), ("played", 65535),
                                                            ("tokens", 32767), ("actions", 65535)))):
            with pytest.raises(ValueError):
                handler.infer(header + data)
        worker.slots[0] = make_slot(history="full")
        with pytest.raises(ValueError, match="configuration"):
            handler.infer(header + slim_row())
        submit.assert_not_called()


@pytest.mark.parametrize("use_native", [False, True])
def test_slim_bounds_before_prediction(slim_handler, use_native):
    if use_native and native._native is None:
        pytest.skip("Build the optional validator first")
    handler, header = slim_handler
    worker = handler.server.worker
    invalid = (
        dict(dense=struct.pack("<f", np.nan) + bytes(127 * 4)),
        dict(deck=struct.pack("<iif", 1, -1, 1)), dict(played=struct.pack("<iif", 1, 1, np.inf)),
        dict(tokens=struct.pack("<iiBB", 1, 0, 9, 0)), dict(components=struct.pack("<i", 7) + bytes(20)),
        dict(attrs=struct.pack("<f", -np.inf) + bytes(43 * 4)), dict(roles=bytes([9]) + bytes(5)),
        dict(actions=struct.pack("<i5h2i", 1, 12, -1, 0, 0, 0, 1, 0)),
        dict(actions=struct.pack("<i5h2i", 1, 0, 2, -1, 0, 0, 1, 0)),
        dict(actions=struct.pack("<i5h2i", 1, 0, 1, -1, 0, 0, 7, 0)),
        dict(action_flags=struct.pack("<4f", 0, 0, 0, np.nan)),
    )
    with patch.object(native, "_native", native._native if use_native else None), \
            patch.object(server.InferenceWorker, "_predict_prepared") as predict:
        for fields in invalid:
            with pytest.raises(ValueError):
                handler.infer(header + slim_row(**fields))
        predict.assert_not_called()
        predict.return_value = [(0., np.zeros(1, np.float32))]
        handler.infer(header + slim_row())
        assert predict.call_args.args[5] is predict.call_args.args[6]


def test_mixed_slim_and_legacy_rows_use_one_mask_pass():
    _, vocab, cfg, tag, global_ids, eot_ids = make_slot()
    reader = server.FrameReader(slim_row(), slim=True)
    slim = reader.state(cfg.dense_dim, cfg.tok_attr_dim, cfg.max_comp)
    reader.actions(slim)
    legacy = {k: v for k, v in slim.items() if not k.startswith("_")}
    legacy["tok_zone"] = np.array([6], np.uint8)
    legacy["tok_ids"] = np.array([vocab["TAG_394"]], np.int32)
    rows = [slim, legacy, slim]
    fast._validate(rows, cfg, len(vocab), True)
    with pytest.raises(ValueError, match="slot"):
        fast._validate(rows, cfg, len(vocab), True, slot_count=255)
    policy = fast.prepare_policy_rows(rows, cfg, global_ids)
    assert policy[0] is policy[2] is slim and policy[1]["act_info"][0, 2] == -1
    values = fast.prepare_value_rows(rows, cfg, tag, global_strip_ids=global_ids, eot_strip_ids=eot_ids)
    assert values[0] is values[2] is slim and len(values[1]["tok_ids"]) == 0
