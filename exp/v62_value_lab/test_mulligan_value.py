import json

import numpy as np
import pytest
import torch

from exp.v62.encoder_v2 import V622Encoder
from exp.v62.gpu_server import load_v62
from exp.v62.model_v2 import V622Model
from exp.v62.test_v62_search_value import _make_wire_row
from . import train_mulligan_value as trainer
from .common import FROZEN
from .test_cardid_value import fixture, save_init


@pytest.fixture(autouse=True)
def cpu_pool():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("card_ids", [False, True])
def test_turn0_cpu_smoke(tmp_path, card_ids):
    tok, cfg, _ = fixture()
    model = V622Model(cfg)
    init = tmp_path / "init.pt"
    save_init(init, model, tok, legacy=True)
    enc = V622Encoder(tok, n_card_tokens=cfg.n_card_tokens, categorical=cfg.categorical)
    steps = []
    for tag_ids in ((1, 2), (2, 1)):
        row = _make_wire_row([], tag_ids=tag_ids, zones=(3, 3))
        row.update(act_ids=np.empty((0, 2), np.int32), act_info=np.empty((0, 5), np.int16),
                   act_flags=np.empty((0, 4), np.float32))
        steps.append(enc.encode_wire_row(row, ["", "B", "C"]))
    rows = [(steps[0], 1.), (steps[1], 0.)] * 2
    for name in ("train_val_buf.pt", "train_search_buf.pt", "val_buf.pt"):
        # Non-Turn0 rows must not be consumed, regardless of filename.
        torch.save(dict(turn0=rows, step=["ignore"], eot=["ignore"], oov={}), tmp_path / name)
    torch.save(dict(rows=["ignore"], oov={}), tmp_path / "search_only.pt")
    out = tmp_path / "out"
    history = trainer.main([
        "--init-ckpt", str(init), "--out-dir", str(out), "--train-bufs",
        str(tmp_path / "train_val_buf.pt"), str(tmp_path / "search_only.pt"),
        str(tmp_path / "train_search_buf.pt"), "--val-buf", str(tmp_path / "val_buf.pt"),
        "--epochs", "1", "--batch-size", "4", "--device", "cpu", "--no-bf16",
        "--lr", "0.001", "--card-id-lr", "0.002", *(["--enable-card-ids"] if card_ids else []),
    ])
    assert [row["epoch"] for row in history] == [0, 1]
    assert all(0 <= row["turn0_auc"] <= 1 and row["turn0_bce"] > 0 for row in history)
    assert [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()] == history
    for name in ("best.pt", "last.pt"):
        trained, loaded_tok = load_v62(out / name, None)
        saved = torch.load(out / name, weights_only=False, map_location="cpu")
        assert saved["vlab_meta"]["train_rows"] == 8
        assert saved["vlab_meta"]["val_rows"] == 4
        assert loaded_tok.card_tokens == tok.card_tokens
        assert (trained.card_id_delta is not None) == card_ids
        for key, old in model.state_dict().items():
            if key.startswith(FROZEN):
                assert torch.equal(trained.state_dict()[key], old), key
        if name == "last.pt":
            assert any(not torch.equal(trained.state_dict()[k], old) for k, old in model.state_dict().items()
                       if k.startswith("value_head."))
            if card_ids:
                assert torch.count_nonzero(trained.card_id_delta.weight[1:]) > 0
                assert torch.count_nonzero(trained.card_id_delta.weight[0]) == 0
        else:
            assert saved["vlab_meta"]["metrics"]["turn0_bce"] == min(row["turn0_bce"] for row in history)


def test_turn0_missing_or_invalid(tmp_path):
    tok, cfg, steps = fixture()
    path = tmp_path / "search_buf.pt"
    torch.save(dict(rows=[]), path)
    with pytest.raises(ValueError, match="No usable turn0 rows"):
        trainer.load_turn0([path], tok, cfg)
    with pytest.raises(ValueError, match="No turn0 rows in"):
        trainer.load_turn0([path], tok, cfg, require_each=True)
    torch.save(dict(turn0=[(steps[0], float("nan"))]), path)
    with pytest.raises(ValueError, match="Invalid turn0 labels"):
        trainer.load_turn0([path], tok, cfg)
