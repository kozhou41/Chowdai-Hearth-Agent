import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from exp.v62 import collect_v7_data
from exp.v62_value_lab import collect_multiworld_train as packer
from exp.v62_value_lab import train_autonet_value as value
from exp.v62_value_lab import train_hindsight_policy as policy
from exp import train_autostone as auto


class Gen6HindsightTests(unittest.TestCase):
    def test_td_lambda_closed_form_and_ordering(self):
        teacher = np.asarray([.1, .2, .3, .4, .9], dtype=np.float32)
        labels = np.asarray([.8, .8, .1, .8, .2], dtype=np.float32)
        kinds = np.asarray([value.EOT, value.EOT, value.TURN0, value.EOT, value.SOT], dtype=np.uint8)
        refs = np.asarray([7, 7, 9, 7, 9], dtype=np.int32)
        cursors = np.asarray([2, 1, 99, 0, 3], dtype=np.int32)
        out = value.compute_td_lambda_targets(teacher, labels, kinds, refs, cursors, .65, 3)
        # Chronological trajectory is indices [3, 1, 0]; current p_k is excluded.
        z = .8
        expected_first = (1-.65) * (.2 + .65*.1 + .65**2*z) + .65**3*z
        expected_second = (1-.65) * (.1 + .65*z + .65**2*z) + .65**3*z
        expected_terminal = z
        self.assertAlmostEqual(float(out[3]), expected_first, places=6)
        self.assertAlmostEqual(float(out[1]), expected_second, places=6)
        self.assertAlmostEqual(float(out[0]), expected_terminal, places=6)
        self.assertEqual(float(out[2]), float(teacher[2]))
        self.assertEqual(float(out[4]), float(teacher[4]))

    def test_blend_horizons_and_fallback(self):
        pair = dict(MeanWinA=.2, MeanWinB=.8, MeanHindsight2A=.4, MeanHindsight2B=.6,
                    MeanHindsight3A=.8, MeanHindsight3B=.2)
        got = value.blend_mw_hindsight_targets(pair, .5)
        self.assertAlmostEqual(got[0], .4)
        self.assertAlmostEqual(got[1], .6)
        self.assertTrue(got[2])
        one = dict(pair, MeanHindsight3A=None, MeanHindsight3B=None)
        got = value.blend_mw_hindsight_targets(one, .5)
        self.assertAlmostEqual(got[0], .3)
        self.assertAlmostEqual(got[1], .7)
        self.assertTrue(got[2])
        self.assertEqual(value.blend_mw_hindsight_targets(dict(MeanWinA=.2, MeanWinB=.8), .5), (.2, .8, False))
        self.assertEqual(value.blend_mw_hindsight_targets(pair, 0.), (.2, .8, False))

    def test_pack_hindsight_blend_metadata(self):
        row = dict(MeanWinA=.2, MeanWinB=.8, MeanHindsight2A=.6, MeanHindsight2B=.4,
                   MeanHindsight3A=None, MeanHindsight3B=None)
        a, b, used = packer.blend_mw_hindsight_targets(row, .5)
        self.assertTrue(used)
        self.assertAlmostEqual(a, .4)
        self.assertAlmostEqual(b, .6)
        self.assertEqual(packer.blend_mw_hindsight_targets(row, 0.)[:2], (.2, .8))

    def test_collect_v7_hindsight_cli_is_opt_in(self):
        base = ["multiworld", "--out-dir", "x", "--first", "8000000", "--seeds", "1"]
        a = collect_v7_data.parse_args(base)
        self.assertEqual(a.hindsight_eval, 0)
        self.assertNotIn("hindsight_eval", collect_v7_data.engine_options(a))
        b = collect_v7_data.parse_args(base + ["--hindsight-eval", "1"])
        self.assertEqual(collect_v7_data.engine_options(b)["hindsight_eval"], 1)

    def test_policy_seed_isolation_and_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = auto.AutoConfig(sem_dim=4, emb_dim=4, d_model=8, n_heads=2, ffn_dim=16,
                                  history_layers=1, state_layers=1, policy_hidden=8, value_hidden=8,
                                  max_events=8, dropout=0., value_dropout=0., use_omniscient_critic=False)
            model = auto.AutoStoneNet(2, cfg, semantic=torch.zeros(2, 4))
            ckpt = root / "init.pt"
            auto.save_checkpoint(ckpt, model, {"CARD": 1})
            state = dict(Dense128=[0.]*128, OwnDeck=[dict(Id="CARD", Count=1)], OppPlayed=[], Tokens=[])
            action = dict(ActionType=1, SourceTokenIdx=0, TargetTokenIdx=0, Position=0, ChooseOne=0,
                          SourceCardId="CARD", TargetCardId="CARD", HasTarget=0, TargetIsOwnHero=0,
                          TargetIsEnemyHero=0, IsMinionPlayWithBoard=0)
            row = dict(DivValid=True, Seed=1, PairId="p", DivState=state, DivEvents=[],
                       DivActions=[action, action], ActionIdxA=0, ActionIdxB=1, MeanWinA=.7, MeanWinB=.3)
            (root / "train.jsonl").write_text(json.dumps(row)+"\n", encoding="utf-8")
            bad = dict(row, Seed=1)
            (root / "val.jsonl").write_text(json.dumps(bad)+"\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                policy.main(["--init-ckpt", str(ckpt), "--train-pairs", str(root / "train.jsonl"),
                             "--val-pairs", str(root / "val.jsonl"), "--out-dir", str(root / "out"),
                             "--device", "cpu", "--epochs", "1"])
            self.assertTrue(ckpt.is_file())
            loaded, _ = auto.load_checkpoint(ckpt, "cpu")
            self.assertEqual(loaded.config, cfg)


if __name__ == "__main__":
    unittest.main()
