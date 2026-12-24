import json

import torch

from exp.v62.encoder_v2 import V622Encoder
from exp.v62.gpu_server import load_v62
from exp.v62.model_v2 import V622Config, V622Model
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_pol_kl import main, visited_kl


def test_policy(tmp_path):
    q = torch.tensor([[0., float("nan"), 0.]])
    assert visited_kl(torch.tensor([[1., 99., 1.]]), q, q.isfinite(), 1.).item() == 0
    torch.manual_seed(7)
    tok = V62Tokenizer(cards={"A": [11]})
    cfg = V622Config(d_model=32, n_heads=2, n_reader_layers=1, n_game_layers=1,
                     ffn_dim=64, ptr_dim=16, permute_pointers=False, dueling_advantage=True)
    init, vocab = tmp_path / "init.pt", tmp_path / "tok.json"
    tok.save(vocab)
    torch.save(dict(config=cfg, model=V622Model(cfg).state_dict()), init)
    actions = [("A", "", k, 0, 0, -1, -1, [0.] * 4) for k in (0, 5, 2)]
    rows = []
    for n in (2, 3):
        step = V622Encoder(tok)._encode([0.] * 128, [], actions[:n], [], [], [])
        rows.append((step, 0, 0, None, None, None, [0., .5, float("nan")][:n], [1, 1, 0][:n]))
    for name in ("train", "val"):
        folder = tmp_path / name
        folder.mkdir()
        torch.save(dict(rows=rows), folder / "search_buf.pt")
    main(["--init-ckpt", str(init), "--tokenizer", str(vocab), "--out-dir", str(tmp_path),
          "--train-buf", str(tmp_path), "--val-buf", str(tmp_path / "val"), "--epochs", "3",
          "--lr", ".0001", "--eval-every", "1", "--max-kl-to-init", "0"])
    before, after = json.loads((tmp_path / "summary.json").read_text())
    assert before["val_kl_init"] == 0 < after["val_kl_init"]
    assert after["val_kl"] < before["val_kl"]
    assert after["step"] == 1 and (tmp_path / "final.pt").exists()
    load_v62(tmp_path / "best.pt", vocab)
