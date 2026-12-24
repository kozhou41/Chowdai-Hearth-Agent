"""CPU-only offline trainer checks; no real buffers or checkpoints required."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp.v62 import train_selfsearch_offline as offline
from exp.v62 import test_v62_search_value as fixtures


class LossTests(unittest.TestCase):
    def set_args(self):
        return offline.arguments(["--init-ckpt", "x", "--out-dir", "y", "--device", "cpu",
                                  "--policy-mode", "set_margin", "--student-scale", "2"])

    def test_set_margin_formulas(self):
        a = self.set_args()
        scores = torch.tensor([[.4, -.1, .8, 9.]])
        logits = 2 * scores[0, :3]
        lp = logits.log_softmax(0)
        both = -lp[:2].logsumexp(0)
        clear = -.05 * lp[0] + .10 * torch.nn.functional.softplus(1. - (logits[0] - logits[1]))
        for gap, expected in ((0., .05 * both), (.01, .025 * both),
                              (.015, -.025 * lp[0]), (.02, clear)):
            b = dict(action_pos=torch.tensor([[0, 1, 2, -1]]), chosen=torch.tensor([0]),
                     adv_vis=torch.tensor([[True, True, False, True]]),
                     adv_target=torch.tensor([[gap, 0., 5., 8.]]))
            with self.subTest(gap=gap), patch.object(offline, "gap_weighting", side_effect=AssertionError):
                torch.testing.assert_close(offline.policy_loss(scores, b, a, 0.), expected)

    def test_set_margin_skipped_gradients(self):
        a = self.set_args()
        for width, count, chosen in ((1, 0, 0), (1, 1, 0), (3, 2, 1), (3, 2, 2)):
            with self.subTest(width=width, count=count, chosen=chosen):
                scores = torch.tensor([[.3, -.2, .6]])[:, :width].requires_grad_()
                pos = torch.arange(width)[None, :]
                b = dict(action_pos=pos, adv_target=torch.tensor([[.1, 0., .1]])[:, :width],
                         adv_vis=pos < count, chosen=torch.tensor([chosen]), ref_lp=torch.zeros_like(scores))
                anchor = .3 * offline.ref_kl(scores, b["ref_lp"], pos >= 0, 2.).sum()
                actual = offline.policy_loss(scores, b, a, .3)
                torch.testing.assert_close(actual, anchor)
                actual.backward()
                self.assertTrue(torch.isfinite(scores.grad).all())
                torch.testing.assert_close(scores.grad, torch.autograd.grad(anchor, scores)[0])

    def test_good_mass(self):
        a = self.set_args()
        a.max_batch_tokens = 0
        scores = torch.zeros(2, 3)
        b = dict(action_pos=torch.arange(3).expand(2, -1), adv_target=torch.zeros_like(scores),
                 adv_vis=torch.tensor([[True, True, False], [True, False, False]]))
        with patch.object(offline, "forward", return_value=(b, scores, None)):
            metrics = offline.evaluate(torch.nn.Identity(), [1, 2], [], [scores], None, None, a)
        self.assertAlmostEqual(metrics["good_mass"], 2 / 3)

    def test_policy_weights(self):
        scores = torch.tensor([[.01, .03]])
        b = dict(action_pos=torch.tensor([[0, 1]]), adv_target=torch.tensor([[.1, 0.]]),
                 adv_vis=torch.ones_like(scores, dtype=torch.bool), chosen=torch.tensor([0]),
                 ref_lp=torch.zeros_like(scores))
        a = offline.arguments(["--init-ckpt", "x", "--out-dir", "y", "--student-scale", "30"])
        anchor = .3 * offline.ref_kl(scores, b["ref_lp"], b["adv_vis"]).sum()
        for mode in ("visited_kl", "dual_kl_mse", "ce_chosen", "ce_qargmax", "set_margin", "completed_q"):
            a.policy_mode = mode
            a.adv_mse_weight = float(mode == "dual_kl_mse")
            task = offline.policy_loss(scores, b, a, 0.)
            self.assertGreater(task.item(), 0)
            for w in (0., 2.):
                actual = offline.policy_loss(scores, dict(b, pol_w=torch.tensor([w])), a, .3)
                torch.testing.assert_close(actual, w * task + anchor)

    def test_completed_q_matches_autostone(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from exp.train_autostone import completed_q_target

        a = self.set_args()
        a.cq_weight = 1.7
        ref = torch.tensor([[.2, -.3, .1, 9.], [-.2, .4, .3, .1]])
        visits = torch.tensor([[4, 0, 2, 99], [0, 1, 0, 0]])
        valid = ref < 9
        counts = visits.masked_fill(~valid, 0)
        root = torch.tensor([.61, .35])
        q = torch.tensor([[.58, .9, .49, .95], [.2, .353, .7, .8]])
        for norm in ("none", "minmax"):
            a.cq_norm = norm
            scores = torch.zeros_like(ref, requires_grad=True)
            expected = completed_q_target(ref * a.student_scale, valid, q.logit(), visits,
                                          root.logit(), q_norm=norm)
            loss = offline.completed_q_loss(scores, ref, q - root[:, None], valid, visits > 0,
                                             counts.amax(-1), counts.sum(-1), a)
            lp = offline.masked_logp(scores * a.student_scale, valid)
            kl = (expected * (expected.clamp_min(1e-30).log() - lp)).sum(-1)
            torch.testing.assert_close(loss, a.cq_weight * kl, atol=2e-5, rtol=1e-5)
            loss.sum().backward()
            student = lp.exp().masked_fill(~valid, 0.)
            torch.testing.assert_close(scores.grad, a.cq_weight * a.student_scale * (student - expected),
                                       atol=2e-5, rtol=1e-5)

    def test_completed_q_ties_and_small_gap(self):
        a = self.set_args()
        a.policy_mode = "completed_q"
        scores = torch.zeros(1, 2, requires_grad=True)
        b = dict(action_pos=torch.tensor([[0, 1]]), adv_target=torch.zeros_like(scores),
                 adv_vis=torch.ones_like(scores, dtype=torch.bool), chosen=torch.tensor([0]))
        with self.assertRaisesRegex(ValueError, "ref_lp"):
            offline.policy_loss(scores, b, a, 0.)
        b["ref_lp"] = scores.detach()
        tie = offline.policy_loss(scores, b, a, 0.)
        self.assertEqual(tie.item(), 0.)
        self.assertEqual(torch.autograd.grad(tie, scores)[0].abs().sum(), 0.)
        b["adv_target"][0, 0] = .01
        cq = torch.autograd.grad(offline.policy_loss(scores, b, a, 0.), scores)[0]
        a.policy_mode, a.ce_unconditional, a.gap_weighting, a.ce_weight = "ce_chosen", True, False, 1.
        ce = torch.autograd.grad(offline.policy_loss(scores, b, a, 0.), scores)[0]
        self.assertLess(cq[0, 0], 0.)
        self.assertLess(cq.norm(), .1 * ce.norm())

    def test_completed_q_skipped_rows(self):
        a = self.set_args()
        valid = torch.tensor([[False, False], [True, False], [True, True]])
        vis = torch.tensor([[True, True], [True, False], [False, False]])
        for a.cq_norm in ("none", "minmax"):
            scores = torch.randn(3, 2, requires_grad=True)
            loss = offline.completed_q_loss(scores, torch.zeros_like(scores), torch.ones_like(scores),
                                             valid, vis, None, None, a)
            self.assertTrue(torch.equal(loss, torch.zeros_like(loss)))
            loss.sum().backward()
            self.assertTrue(torch.equal(scores.grad, torch.zeros_like(scores)))

    def test_mixed_forward(self):
        rows = [SimpleNamespace(), SimpleNamespace(_pol_w=.25), SimpleNamespace()]
        with patch.object(offline.rl, "_pack", return_value=dict(policy_idx=torch.tensor([1, 2]))):
            b, _, _ = offline.forward(lambda *args, **kw: (torch.zeros(2), torch.zeros(3)),
                                      rows, None, SimpleNamespace(device="cpu"))
        self.assertEqual(b["pol_w"].tolist(), [.25, 1.])

    def test_visited_kl(self):
        valid = torch.tensor([[True, True, True, False]])
        vis = torch.tensor([[True, False, True, True]])
        target = torch.tensor([[.04, 3., -.02, 10.]])
        q = (target[0, [0, 2]] / .0333).softmax(0)
        for other in (-10., 10.):
            scores = torch.tensor([[.02, other, .03, 20.]], requires_grad=True)
            loss = offline.visited_kl(scores, target, valid, vis)
            lp = (scores[0, [0, 2]] * 30).log_softmax(0)
            torch.testing.assert_close(loss[0], (q * (q.log() - lp)).sum())
            loss.backward()
            self.assertEqual(scores.grad[0, [1, 3]].abs().sum(), 0.)
            torch.testing.assert_close(scores.grad[0, [0, 2]], 30 * (lp.exp() - q))
        for count in (0, 1):
            scores.grad = None
            loss = offline.visited_kl(scores, target, valid, torch.arange(4) < count)
            loss.backward()
            self.assertEqual(loss.item(), 0.)
            self.assertEqual(scores.grad.abs().sum(), 0.)

    def test_gap_weighting(self):
        targets = torch.tensor([[v, 0.] for v in (.009, .01, .02, .05, .011, .01)])
        w, gate, _ = offline.gap_weighting(targets, torch.ones_like(targets, dtype=torch.bool),
                                            torch.tensor([0, 0, 0, 0, 1, 1]))
        torch.testing.assert_close(w, torch.tensor([.4, 1., 1., 1.3, .25, 1.]))
        self.assertEqual(gate.tolist(), [False, False, True, True, False, False])

    def test_full_ref_weight(self):
        a = SimpleNamespace(policy_mode="visited_kl", gap_weighting=True, ce_min_gap=.02,
                            soft_kl_weight=1., teacher_tau=.0333, student_scale=30.,
                            adv_mse_weight=0., ce_weight=0.)
        scores = torch.tensor([[.03, -.02]])
        ref = torch.zeros_like(scores)
        beta = .25
        anchor = beta * offline.ref_kl(scores, ref, torch.ones_like(scores, dtype=torch.bool)).sum()
        for count, gap, chosen in ((0, .02, 0), (1, .02, 0), (2, .009, 0), (2, .02, 1)):
            with self.subTest(count=count, gap=gap, chosen=chosen):
                b = dict(action_pos=torch.tensor([[0, 1]]), adv_target=torch.tensor([[gap, 0.]]),
                         adv_vis=torch.arange(2)[None, :] < count, chosen=torch.tensor([chosen]),
                         ref_lp=ref)
                task = offline.policy_loss(scores, b, a, 0.)
                torch.testing.assert_close(offline.policy_loss(scores, b, a, beta), task + anchor)

    def test_value_aucs_exclude_draws(self):
        a = SimpleNamespace(device="cpu", micro_batch=8, max_batch_tokens=0)
        values = [SimpleNamespace(row_kind=k, target_v=y)
                  for k in (1, 2) for y in (0., 1., .5, .5)]
        logits = torch.tensor([0., 1., -2., 2., 1., 0., -2., 2.])
        with patch.object(offline, "forward", return_value=(None, None, logits)):
            metrics = offline.evaluate(torch.nn.Identity(), [], values, [], None, None, a)
        self.assertEqual(metrics["turn0_auc"], 1.)
        self.assertEqual(metrics["eot_auc"], 0.)

    def test_ref_kl(self):
        ref = torch.tensor([[.1, .2, .3, -torch.inf]])
        valid = ref.isfinite()
        self.assertEqual(offline.ref_kl(ref, ref, valid).item(), 0.)
        cur = ref.clone()
        cur[0, 3] = 123.
        self.assertEqual(offline.ref_kl(cur, ref, valid).item(), 0.)
        cur[0, 2] = .1
        self.assertGreater(offline.ref_kl(cur, ref, valid).item(), 0.)


class SmokeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(33)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        fixture = fixtures.InferenceParityTest()
        fixture.setUp()
        self.model = fixture.model()
        tok = fixture.tok
        step = offline.rl.V622Encoder(tok, categorical=True).encode_wire_row(
            fixture.row, ["", "A", "B", "A", "B", "A", "B"])
        source = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))
        torch.save(dict(config=asdict(self.model.config), model=self.model.state_dict(),
                        tokenizer_path=source), self.root / "init.pt")
        row = (step, .9, 0, 0., 0., None, np.array([.1, 0., -.1]), np.ones(3, bool))
        self.row, self.tok = row, tok
        torch.save(dict(rows=[row] * 6), self.root / "search.pt")
        for name in ("train.pt", "val.pt"):
            torch.save(dict(step=[], turn0=[(step, 1.), (step, 0.)], eot=[(step, 0.), (step, 1.)]),
                       self.root / name)
        self.out = self.root / "out"

    def train(self, *extra):
        return offline.run(offline.arguments([
            "--init-ckpt", str(self.root / "init.pt"), "--out-dir", str(self.out),
            "--device", "cpu", "--val-only-holdout-frac", "0", "--micro-batch", "2",
            "--effective-batch", "2", "--warmup-steps", "0", "--max-steps", "2",
            "--ext-val-val-buf", str(self.root / "val.pt"), *extra]))

    def args(self, *extra):
        return offline.arguments(["--init-ckpt", "x", "--out-dir", "y",
                                  "--val-only-holdout-frac", ".5", *extra])

    def test_options(self):
        a = self.args()
        self.assertEqual((a.value_dropout, a.turn_start_weight, a.non_turn_start_weight,
                          a.visit_weight_mode, a.omni_blend), (-1., 1., 1., "none", 0.))
        with patch("sys.stderr"):
            for key, val in (("value-dropout", "1"), ("turn-start-weight", "nan"),
                             ("non-turn-start-weight", "-1"), ("turn-start-weight", "inf"),
                             ("omni-blend", "1.1"), ("omni-blend", ".5")):
                with self.assertRaises(SystemExit):
                    self.args("--" + key, val)

    def test_completed_q_collation(self):
        path = self.root / "search.pt"
        a = self.args("--device", "cpu", "--policy-mode", "completed_q", "--val-only-holdout-frac", "0")
        fallback = offline.read_buffer(path, True, False, 1., self.tok, a)[0][0]
        torch.save(dict(rows=[self.row], meta=[dict(seed=1, is_turn_start=True, visits=[3, 7, 0])]), path)
        meta = offline.read_buffer(path, True, False, 1., self.tok, a)[0][0]
        packed = dict(policy_idx=torch.tensor([1, 2]), action_pos=torch.tensor([[-1]*3, [0, 1, 2], [0, 1, -1]]),
                      adv_vis=torch.tensor([[False]*3, [True, True, False], [True, False, True]]))
        with patch.object(offline.rl, "_pack", return_value=packed):
            b, _, _ = offline.forward(lambda *args, **kw: (torch.zeros(3, 3), torch.zeros(3)),
                                      [None, meta, fallback], self.tok, a)
        self.assertEqual(b["cq_max_n"].tolist(), [7., 1.])
        self.assertEqual(b["cq_sum_n"].tolist(), [10., 1.])

    def test_completed_q_zero_beta(self):
        summary = self.train("--search-bufs", str(self.root / "search.pt"), "--policy-mode", "completed_q",
                             "--ref-kl-weight", "0", "--hard-kl-limit", "10")
        self.assertEqual(summary["steps"], 2)
        self.assertEqual(summary["last_check"]["beta"], 0.)

    def test_grouped_weights(self):
        path = self.root / "search.pt"
        a = self.args("--turn-start-weight", "2", "--non-turn-start-weight", "3")
        train, held, _ = offline.read_buffer(path, True, False, 1., self.tok, a)
        self.assertEqual(len(train), 6)
        self.assertTrue(all(r._pol_w == 1 for r in train))
        meta = [dict(seed=s, is_turn_start=t, visits=[v, 99, 0])
                for s, t, v in [(0, True, 1), (2, True, 99), (0, False, 3), (2, False, 1)]]
        torch.save(dict(rows=[self.row]*4, meta=meta), path)
        for mode, expected in (("none", [2, 3]), ("min_v2", [.5, 3]), ("log1p_chosen", [4/3, 4])):
            a.visit_weight_mode = mode
            train, held, _ = offline.read_buffer(path, True, False, 1., self.tok, a)
            self.assertEqual(len(held), 2)
            np.testing.assert_allclose([r._pol_w for r in train], expected)
        self.assertFalse(offline.read_buffer(path, True, True, 1., self.tok, a)[0])

    def test_omni(self):
        path, preds = self.root / "omni.pt", self.root / "preds.pt"
        torch.save(dict(rows=[dict(step=self.row[0], key=(s, 1), z=1.) for s in (0, 2)],
                        oov={"card": 42}), path)
        a = self.args("--omni-eot-buf", str(path), "--omni-oof-preds", str(preds),
                      "--omni-blend", ".25")
        torch.save({}, preds)
        with self.assertRaisesRegex(ValueError, "missing OOF"):
            offline.datasets(a, self.tok)
        torch.save({(0, 1): dict(p_omni=.2)}, preds)
        with patch.object(offline.rl, "_merge_oov") as merge:
            train, _, held, _ = offline.datasets(a, self.tok)
            merge.assert_called_once_with(train + held, {"card": 42}, self.tok)
            self.assertEqual([(r.row_kind, r.target_v) for r in train + held], [(2, .8), (2, 1.)])
            a.omni_blend, a.omni_oof_preds = 0., None
            self.assertEqual(offline.datasets(a, self.tok)[0][0].target_v, 1.)
        a.val_bufs = [path.parent / "sub" / ".." / path.name]
        with self.assertRaisesRegex(ValueError, "duplicate buffer"):
            offline.datasets(a, self.tok)

    def test_real_kl_halt(self):
        summary = self.train("--search-bufs", str(self.root / "search.pt"), "--lr", ".01",
                             "--hard-kl-limit", "1e-8", "--kl-check-every", "1")
        self.assertTrue(summary["halted_by_kl"])
        self.assertEqual(summary["steps"], 1)
        self.assertEqual(summary["safe_step"], 0)
        self.assertGreater(summary["last_check"]["eval_ref_kl"], 1e-8)
        self.assertFalse((self.out / "final.pt").exists())
        restored, _ = offline.rl.load_v62(self.out / "safe.pt", None)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]))

    def test_value_only_roundtrip(self):
        with patch.object(offline, "evaluate", wraps=offline.evaluate) as evaluate:
            summary = self.train("--val-bufs", str(self.root / "train.pt"), "--value-dropout", ".42",
                                 "--value-only-params", "--save-best-metric", "eot_bce")
            self.assertEqual(evaluate.call_args.args[0].value_head[0].p, .42)
        ckpt = torch.load(self.out / "final.pt", map_location="cpu", weights_only=False)
        self.assertEqual(ckpt["config"], asdict(self.model.config))
        self.assertTrue(all(not v.requires_grad and not v.is_cuda for v in ckpt["model"].values()))
        self.assertFalse(summary["halted_by_kl"])
        self.assertEqual(summary["safe_step"], 2)
        self.assertTrue((self.out / "best.pt").is_file())
        restored, _ = offline.rl.load_v62(self.out / "final.pt", None)
        changed = [k for k, v in self.model.state_dict().items() if not torch.equal(v, restored.state_dict()[k])]
        self.assertTrue(changed and all(k.startswith("value_head.") for k in changed))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
