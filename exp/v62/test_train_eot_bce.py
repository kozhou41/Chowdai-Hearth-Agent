import json

import pytest
import torch

from exp.v62.encoder_v2 import CompactStep, V622Encoder, collate_steps_v2
from exp.v62.gpu_server import load_v62
from exp.v62.model_v2 import V622Config, V622Model
from exp.v62.test_sibling_fork import _eot
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_eot_bce import main, split_pairs


@pytest.mark.parametrize("scope", ["head", "last2"])
def test_eot(tmp_path, scope):
    torch.manual_seed(7)
    tok = V62Tokenizer(cards={"public": [11]})
    cfg = V622Config(d_model=32, n_heads=2, n_reader_layers=1, n_game_layers=3,
                     ffn_dim=64, ptr_dim=16, value_dropout=0, permute_pointers=False)
    model = V622Model(cfg)
    init, vocab, pairs = (tmp_path / name for name in ("init.pt", "tok.json", "pairs.jsonl"))
    tok.save(vocab)
    torch.save(dict(config=cfg, model=model.state_dict()), init)
    a, b = _eot(), _eot()
    b["State"]["Dense128"] = [0.] * 128
    row = dict(Status="ok", HasEotA=True, HasEotB=True, LastEventOwnEndA=True,
               LastEventOwnEndB=True, OwnWinA=True, OwnWinB=False, EotA=a, EotB=b)
    pairs.write_text("".join(json.dumps(dict(row, Seed=i))+"\n" for i in range(4)))
    train, val = split_pairs([pairs], V622Encoder(tok), .25)
    assert train.keys().isdisjoint(val) and len(train) == 3 and len(val) == 1
    rows = next(iter(val.values()))
    assert all(isinstance(s, CompactStep) for s, _ in rows)
    chunk = tmp_path / "5401000"
    chunk.mkdir()
    torch.save(dict(eot=rows, meta=dict(eot=[dict(turn=1)]*2)), chunk / "val_buf.pt")
    main(["--init-ckpt", str(init), "--tokenizer", str(vocab), "--pair-jsonl", str(pairs),
          "--out-dir", str(tmp_path), "--train-scope", scope, "--p1-dir", str(tmp_path),
          "--lr", ".003", "--epochs", "5"])
    history = json.loads((tmp_path / "summary.json").read_text())
    best, tok = load_v62(tmp_path / "best.pt", vocab)
    batch = collate_steps_v2([s for s, _ in rows], tok)
    logits = best(batch, value_only=True)[1].flatten()
    loss = torch.nn.BCEWithLogitsLoss()(logits, torch.tensor([1., 0.])).item()
    assert loss == pytest.approx(min(m["pair_bce"] for m in history), abs=1e-6)
    assert history[-1]["pair_bce"] < history[0]["pair_bce"]
    assert history[0]["p1_bce"] == history[0]["pair_bce"]
