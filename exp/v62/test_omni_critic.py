import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from exp.v62 import omni_critic as oc
from exp.v62.model_v2 import V622Config, V622Model


def game(seed):
    state = dict(Dense128=[0.] * 128, Tokens=[], OwnDeck=[dict(Id="public", Count=1)],
                 OppPlayed=[])
    sample = dict(Seat=1, Turn=2, EventCursor=0, State=state)
    step = dict(Seat=1, Turn=1, EventCursor=0, Actions=[dict(ActionType=5)], ChosenIdx=0,
                OppHandIds=["a", "b"], OppDeckCounts=[dict(Id="a", Count=2), dict(Id="x", Count=1)])
    return dict(Seed=seed, Seat=2, Winner=1 if seed < 2 else 2, EventsSeat1=[],
                EventsSeat2=[], Steps=[step], EotSamples=[sample])


def tiny(categorical=False):
    return V622Model(V622Config(d_model=32, n_heads=2, n_reader_layers=1, n_game_layers=1,
                                ffn_dim=64, ptr_dim=16, categorical=categorical,
                                version="v6.2.3" if categorical else "v6.2.2"))


class TestOmni(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old)
        torch.set_num_threads(1)

    def test_alignment(self):
        g = game(0)
        step = g["Steps"][0]
        g["Steps"].insert(0, dict(step, Turn=0))
        g["EotSamples"] *= 2
        stats = Counter()
        self.assertEqual(list(oc.aligned(g, stats)), [(g["EotSamples"][0], step)])
        self.assertEqual((stats["missing"], stats["skipped"]), (1, 1))
        for field in ("OppHandIds", "OppDeckCounts"):
            g = game(0)
            del g["Steps"][0][field]
            with self.assertRaisesRegex(ValueError, field):
                list(oc.aligned(g, Counter()))
        g = game(0)
        g["Steps"][0]["EventCursor"] = 1
        self.assertFalse(list(oc.aligned(g, Counter())))

    def test_split(self):
        rows = [dict(key=(i, s, 1, 2)) for i in range(6) for s in (1, 2)]
        train, held = oc.split(rows, 3, 1)
        self.assertEqual({r["key"][0] for r in held}, {1, 4})
        self.assertEqual({r["key"][0] for r in train}, {0, 2, 3, 5})

    def test_parity_and_gradients(self):
        tok = oc.rl.V62Tokenizer(cards={"public": [11], "a": [12], "b": [13]})
        base = tiny().eval()
        model = oc.OmniEotModel(base, freeze_backbone=True).eval()
        base.build_card_cache(tok, allow_train=True)
        g = game(0)
        step = oc.rl.V622Encoder(tok).encode_jsonl_step(*oc.rl.mask_v62_eot_jsonl(g, g["EotSamples"][0]))
        for ids in ([], [1, 2]):
            row = dict(step=step, opp_hand_gids=np.array(ids, np.int32),
                       opp_deck_gids=np.array(ids, np.int32), opp_deck_counts=np.array(ids, np.float32))
            batch = oc.collate([row], tok, torch.device("cpu"))
            actual = model(batch)
            self.assertTrue(torch.isfinite(actual).all())
            self.assertTrue(torch.equal(actual, base(batch, value_only=True)[1]))
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=.1)
        model(batch).sum().backward()
        opt.step()
        opt.zero_grad()
        model(batch).sum().backward()
        for layer in (model.hand.query, model.deck.query, model.delta[0], model.delta[-1]):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in base.parameters()))

    def test_nonpositive_lr(self):
        for lr in ("0", "-0.1"):
            with self.subTest(lr=lr), self.assertRaises(SystemExit) as error:
                oc.main(["eval-oof", "--buf", "buf.pt", "--init-ckpt", "init.pt",
                         "--out-dir", ".", "--device", "cpu", "--lr", lr])
            self.assertEqual(error.exception.code, 2)

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, buf = root / "init.pt", root / "buf.pt"
            model = tiny(True)
            torch.save(dict(model=model.state_dict(), config=asdict(model.config),
                            tokenizer=dict(cards={"a": [11], "b": [12]})), ckpt)
            (root / "games.jsonl").write_text("".join(json.dumps(game(i)) + "\n" for i in range(4)))
            oc.main(["build", "--jsonl-globs", str(root / "*.jsonl"), "--init-ckpt", str(ckpt),
                     "--out", str(buf)])
            data = torch.load(buf, weights_only=False)
            self.assertEqual(set(data["oov"]), {"public", "x"})
            for field, dtype in zip(oc.PRIV, (np.int32, np.int32, np.float32)):
                self.assertEqual(data["rows"][0][field].dtype, dtype)
            oc.main(["eval-oof", "--buf", str(buf), "--init-ckpt", str(ckpt), "--out-dir", tmp,
                     "--device", "cpu", "--micro-batch", "1", "--epochs", "1",
                     "--effective-batch", "4"])  # One step per fold: total == warm.
            preds = torch.load(root / "oof_preds.pt", weights_only=True)
            self.assertEqual(set(preds), {(i, 2, 1, 2) for i in range(4)})
            for key, row in preds.items():
                self.assertEqual(set(row), {"p_omni", "p_base", "z"})
                self.assertEqual(row["z"], float(key[0] < 2))
                self.assertTrue(all(0 <= v <= 1 for v in row.values()))
            summary = json.loads((root / "summary.json").read_text())
            for report in [summary, *summary["folds"]]:
                for name in ("base", "omni"):
                    for metric in ("auc", "bce", "brier"):
                        self.assertTrue(math.isfinite(report[name][metric]))
