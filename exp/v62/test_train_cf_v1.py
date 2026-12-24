import gzip
import json
import math

import pytest
import torch

from exp.v62.gpu_server import load_v62
from exp.v62.model_v2 import V622Config, V622Model
from exp.v62.test_sibling_fork import _eot
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_cf_v1 import losses, main, seed_split, utility_ci


def test_seed_split():
    groups = {k: set() for k in ("train", "val", "test")}
    for seed in list(range(1000)) * 2:
        groups[seed_split(seed)].add(seed)
    assert all(groups.values())
    assert sum(map(len, groups.values())) == 1000


def test_losses():
    v = torch.tensor([[0., math.log(3.)]])
    z = torch.tensor([[0., 1.]])
    for mode in ("both", "bce"):
        outcome, contrast = losses(v, z, mode)
        assert outcome.item() == pytest.approx(-math.log(.5 * .75) / 2)
        assert contrast.item() == pytest.approx(.75**2 if mode == "both" else 0.)


def test_clustered_ci():
    u, ci = utility_ci([1, 1, 2, 2], [1, 1, 0, 0])
    assert u == .5
    assert ci == pytest.approx([-.48, 1.48])
    assert utility_ci([1, 1], [0, 1]) == (.5, None)


def test_cpu_step(tmp_path):
    cfg = V622Config(d_model=32, n_heads=2, n_reader_layers=1, n_game_layers=1,
                     ffn_dim=64, ptr_dim=16, value_dropout=0, permute_pointers=False)
    init, vocab, pairs = [tmp_path / n for n in ("init.pt", "tok.json", "pairs.jsonl")]
    V62Tokenizer(cards={"public": [11]}).save(vocab)
    torch.save(dict(config=cfg, model=V622Model(cfg).state_dict()), init)
    row = dict(HasEotA=True, HasEotB=True, OwnWinA=0, OwnWinB=1, EotA=_eot(), EotB=_eot(),
               EvProbA=.1, EvProbB=.9, DivergedDuringForceA=True, ReplannedA=True)
    row["EotB"]["State"]["Dense128"] = [0.] * 128
    seeds = [next(i for i in range(100) if seed_split(i) == k) for k in ("train", "val", "test")]
    pairs.write_text(json.dumps(dict(row, Seed=seeds[0])) + "\n" +
                     json.dumps(dict(row, Seed=seeds[0], ReplannedA=False)))
    gz = tmp_path / "held.jsonl.gz"
    with gzip.open(gz, "wt") as f:
        for seed in seeds[1:]:
            f.write(json.dumps(dict(row, Seed=seed)) + "\n")
    main(["--init-ckpt", str(init), "--tokenizer", str(vocab), "--pair-jsonl", str(pairs), str(gz),
          "--out-dir", str(tmp_path), "--epochs", "1", "--device", "cpu"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["counts"]["replanned"] == 3
    assert summary["sizes"] == dict(train=1, val=1, test=1)
    assert len(summary["history"]) == 2
    assert summary["history"][1]["test"]["ev_U"] == 1
    assert load_v62(tmp_path / "best.pt", vocab)[0].config.max_events == 128
