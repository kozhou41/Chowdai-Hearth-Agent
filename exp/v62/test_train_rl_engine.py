import json
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from exp.v62 import train_rl as rl
from exp.v62 import eval_live as live


class EngineSelection(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.out = root / "out"
        self.out.mkdir()
        self.state = self.out / "state.json"
        self.dll = root / "Experiment.dll"
        self.dll.touch()
        engine = patch.object(rl, "RULES_ENGINE", self.dll)
        engine.start()
        self.addCleanup(engine.stop)

    def prepare(self, *extra):
        a = rl.arguments(["--out-dir", str(self.out), "--init-ckpt", "init.pt",
                          "--group-k", "2", *extra])
        del a.eval_iter_set
        rl.prepare_state(a, self.state, self.out / "metrics.jsonl")
        return a

    def test_fresh_resume_and_eval(self):
        self.assertEqual(self.prepare().engine_dll, self.dll)
        self.assertEqual(json.loads(self.state.read_bytes())["settings"]["engine_dll"], str(self.dll))
        a = self.prepare()
        self.assertEqual(a.engine_dll, self.dll)
        a.eval_opp_ckpt = self.dll
        folder = self.out / "eval_iter_01"
        folder.mkdir()
        rl.save_json(folder / "summary.json", {"stats": {"overall": 0}})
        with patch.object(rl.sp, "run") as run:
            rl.evaluate(a, 1, a.init_ckpt, "cpu")
        cmd = run.call_args.args[0]
        self.assertNotIn("--cross-decks", cmd)
        self.assertEqual(cmd[cmd.index("--engine-dll") + 1], self.dll)
        self.dll.unlink()
        with self.assertRaises(FileNotFoundError):
            self.prepare()

    def test_legacy_resume_without_eval_cross_decks(self):
        self.prepare()
        state = json.loads(self.state.read_bytes())
        del state["settings"]["eval_cross_decks"]
        rl.save_json(self.state, state)
        self.assertFalse(self.prepare().eval_cross_decks)
        with self.assertRaisesRegex(ValueError, "Resume with the same settings"):
            self.prepare("--eval-cross-decks")

    def test_missing_and_legacy(self):
        self.dll.unlink()
        self.assertIsNone(self.prepare().engine_dll)
        self.dll.touch()
        self.assertIsNone(self.prepare().engine_dll)
        state = json.loads(self.state.read_bytes())
        del state["settings"]["engine_dll"]
        rl.save_json(self.state, state)
        self.assertIsNone(self.prepare().engine_dll)

    def test_nonempty(self):
        (self.out / "marker").touch()
        self.assertIsNone(self.prepare().engine_dll)

    def test_old_state_and_mode_isolation(self):
        self.prepare()
        state = json.loads(self.state.read_bytes())
        state["settings"].pop("zero_search", None)
        rl.save_json(self.state, state)
        self.assertFalse(self.prepare().zero_search)
        with self.assertRaisesRegex(ValueError, "same settings"):
            self.prepare("--zero-search")

    def test_direct_flags_and_auto_eval(self):
        a = self.prepare("--zero-search", "--rollout-temp", "0.7")
        self.assertEqual((a.engine_dll, a.self_frac, a.ppo_temp_scale), (live.ZERO_ENGINE, 1, True))
        flags = rl.learner_flags(a)
        for flag in ("zero_search=1", "mull_draws=0", "include_privileged=0",
                     "rollout_k=1", "opp_rollout_k=1", "opp_exact_lethal=0"):
            self.assertIn(flag, flags)
        self.assertFalse(any("temp=" in flag for flag in flags))
        a.eval_opp_ckpt = self.dll
        folder = self.out / "eval_iter_01"
        folder.mkdir()
        rl.save_json(folder / "summary.json", dict(zero_search=True, stats=dict(overall=0)))
        with patch.object(rl.sp, "run") as run:
            rl.evaluate(a, 1, a.init_ckpt, "cpu")
        cmd = run.call_args.args[0]
        self.assertIn("--zero-search", cmd)
        self.assertEqual(cmd[cmd.index("--opp-mode") + 1], "pure")

    def test_mode_defaults_and_overrides(self):
        base = ["--out-dir", str(self.out), "--init-ckpt", "init.pt"]
        strict = [*base, "--zero-search"]
        a = rl.arguments(strict)
        self.assertEqual((a.group_k, a.adv_mode, a.freeze_reader), (1, "gae", False))
        for mode in ("grpo", "grpo_pos", "hybrid"):
            with self.subTest(mode=mode), patch("sys.stderr"), self.assertRaises(SystemExit):
                rl.arguments([*strict, "--adv-mode", mode])
        a = rl.arguments([*strict, "--group-k", "2", "--adv-mode", "grpo", "--freeze-reader"])
        self.assertEqual((a.adv_mode, a.freeze_reader), ("grpo", True))
        a = rl.arguments([*base, "--group-k", "2"])
        self.assertEqual((a.adv_mode, a.freeze_reader), ("grpo", True))
        self.assertFalse(rl.arguments([*base, "--adv-mode", "gae", "--no-freeze-reader"]).freeze_reader)

    def test_conflicts(self):
        for option in ("--rl-algo self_search", "--search-rollout-k 2", "--legacy-mode k4",
                       "--eval-opp-mode search", "--search-replay-window 2", "--value-window 2"):
            with self.subTest(option=option), patch("sys.stderr"), self.assertRaises(SystemExit):
                self.prepare("--zero-search", *option.split())

    def test_summary_and_eval_modes(self):
        old = dict(errors=0, games=2, mull_draws=16, learner_cfg=live.POLICY, opp_cfg=live.SEARCH)
        live.verify(old, 1)
        for command, temp in (("eval-v6", 0), ("bench-speed", 1)):
            a = live.parse_args([command, "--zero-search", "--ckpt", "x", "--out-dir", "y"])
            self.assertEqual((a.mode, a.opp_mode, a.engine_dll), ("pure", "pure", live.ZERO_ENGINE))
            cfg = dict(live.POLICY, MullTemp=temp, AdvSpreadGate=0, PriorTemp=1)
            summary = dict(old, zero_search=True, mull_draws=0, max_distinct_search_roots=0,
                           learner_cfg=cfg, opp_cfg=cfg)
            live.verify(summary, 1, command, zero_search=True)
            for bad in (old, dict(summary, zero_search=1), dict(summary, mull_draws=16),
                        dict(summary, learner_cfg=dict(cfg, AdvSpreadGate=0.5)),
                        dict(summary, max_distinct_search_roots=1), dict(summary, opp_cfg=live.SEARCH)):
                with self.assertRaises(ValueError):
                    live.verify(bad, 1, command, zero_search=True)

    def test_reject_unmarked_shard(self):
        a = self.prepare("--zero-search", "--seeds-per-iter", "1")
        folder = self.out / "rollout_01"
        folder.mkdir()
        (folder / f"self-{a.start_seed}.jsonl").touch()
        with patch.object(rl, "server", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "cached"):
            rl.collect_iteration(a, 1, a.init_ckpt, [], "cpu")

    def test_mulligan_policy_row(self):
        a = self.prepare("--zero-search", "--adv-mode", "gae")
        step = dict(Seat=1, Turn=0, Actions=[dict(ActionType=0)] * 2, ChosenIdx=1,
                    OldLogProb=-0.4, OldValueProb=0.25)
        game = dict(Seed=1, Seat=1, Winner=1, Steps=[step])
        path = self.out / "synthetic.jsonl"
        with patch.object(rl, "games", return_value=[game]), patch.object(rl, "outcome_games", return_value=[game]):
            enc = unittest.mock.Mock()
            rows, _, _ = rl._encode_shard((path, "self"), enc, a)
            self.assertEqual([(r.row_kind, r.chosen, r.old_logp, r.adv) for r in rows], [(0, 1, -0.4, 0.75)])
            for key in ("SearchQ", "SearchVisits", "OppHandIds"):
                step[key] = []
                with self.assertRaises(ValueError):
                    rl._encode_shard((path, "self"), enc, a)
                del step[key]

    def test_eot_sample_mask(self):
        a = self.prepare()
        state = dict(Dense128=[1.] * 128, Tokens=[])
        event = dict(EventType=6, IsOwn=1, TargetSide=0, TurnStep=1, Turn=3)
        game = dict(Seed=1, Seat=1, Winner=1, Steps=[], EventsSeat1=[event],
                    EotSamples=[dict(Seat=1, EventCursor=1, State=state)])
        for enabled in (True, False):
            with self.subTest(enabled=enabled), patch.object(rl, "games", return_value=[game]), \
                    patch.object(rl, "outcome_games", return_value=[game]):
                a.eot_mask = enabled
                enc = Mock()
                rows, _, _ = rl._encode_shard((self.out / "sample.jsonl", "pool"), enc, a)
                self.assertEqual([(r.row_kind, r.target_v) for r in rows], [(2, 1.)])
                source, step = enc.encode_jsonl_step.call_args.args
                self.assertEqual(source["EventsSeat1"], [] if enabled else [event])
                self.assertEqual(step["EventCursor"], int(not enabled))
                self.assertEqual(step["State"]["Dense128"][76], float(not enabled))
                self.assertEqual(state["Dense128"], [1.] * 128)

    def test_search_flags_and_pool_gates(self):
        a = self.prepare("--rl-algo", "self_search", "--search-rollout-k", "8",
                         "--search-exact-lethal", "--search-random-prob", ".06",
                         "--search-ev-max-per-root", "0", "--no-search-ev-keep-policy-top",
                         "--no-search-ev-fresh-worlds", "--self-frac", "0",
                         "--seeds-per-iter", "2", "--shard-seeds", "1", "--local-servers", "1")
        flags = rl.learner_flags(a)
        for flag in ("exact_lethal=1", "lethal_k=64", "lethal_ms=15", "search_random_prob=0.06",
                     "ev_max_per_root=0", "ev_keep_policy_top=0", "ev_fresh_worlds=0"):
            self.assertIn(flag, flags)

        def rollout(cmd, **kwargs):
            self.assertIn("opp_search_random_prob=0", cmd)
            self.assertIn("search_random_prob=0.06", cmd)
            Path(next(x[4:] for x in cmd if str(x).startswith("out="))).touch()
            summary = dict(errors=0, games=4, gate_triggered=3, gate_skipped=7, gate_random_triggered=1)
            return rl.sp.CompletedProcess(cmd, 0, stdout=json.dumps(summary).encode())

        with patch.object(rl, "server", return_value=nullcontext(1234)), \
                patch.object(rl.sp, "run", side_effect=rollout), \
                patch.object(rl, "games", return_value=[dict(Seat=1, Winner=1)]):
            _, stats = rl.collect_iteration(a, 1, a.init_ckpt, [], "cpu")
        self.assertEqual(stats["gate_random_triggered"], 2)
        self.assertAlmostEqual(stats["gate_trigger_frac"], .3)
        self.assertAlmostEqual(stats["gate_random_frac"], .1)
        self.assertAlmostEqual(stats["gate_spread_frac"], .2)

    def test_pool_search_flags(self):
        a = self.prepare("--pool-mode", "search", "--self-frac", "0", "--legacy-frac", "0",
                         "--seeds-per-iter", "1", "--local-servers", "1",
                         "--search-rollout-k", "8", "--search-random-prob", ".06")
        def rollout(cmd, **kwargs):
            Path(next(x[4:] for x in cmd if str(x).startswith("out="))).touch()
            return rl.sp.CompletedProcess(cmd, 0, stdout=b'{"errors":0,"games":4}')

        with patch.object(rl, "server", return_value=nullcontext(1234)), \
                patch.object(rl.sp, "run", side_effect=rollout) as run, \
                patch.object(rl, "games", return_value=[dict(Seat=1, Winner=1)]):
            rl.collect_iteration(a, 1, a.init_ckpt, [], "cpu")
        cmd = run.call_args.args[0]
        for flag in (*rl.V62_SEARCH_OPP, "opp_ev_prior_lambda=0.002", "opp_ev_max_per_root=0",
                     "opp_adv_spread_gate=0", "opp_prior_temp=1", "opp_search_random_prob=0"):
            prefix = flag.split("=")[0] + "="
            self.assertEqual([x for x in cmd if str(x).startswith(prefix)], [flag])

    def test_server_both_v62_slots(self):
        with patch.object(rl.sp, "Popen") as popen, patch.object(rl, "control_rpc"):
            popen.return_value.stdout = BytesIO(b"READY 1234\n")
            with rl.server("a.pt", ["--v62-ckpt1", "b.pt"], "cpu",
                           eot_mask=False, policy_logit_scale=0) as port:
                self.assertEqual(port, 1234)
        cmd = popen.call_args.args[0]
        self.assertIn("--no-v62-eot-mask", cmd)
        for slot in (0, 1):
            self.assertEqual(float(cmd[cmd.index(f"--policy-logit-scale{slot}") + 1]), 0.)

    def test_search_cli_validation(self):
        for option in ("--search-random-prob -.01", "--search-random-prob 1.01",
                       "--search-random-prob nan", "--search-ev-max-per-root -2",
                       "--policy-logit-scale -1", "--eval-policy-logit-scale inf",
                       "--search-lethal-ms -1", "--search-lethal-k -1",
                       "--search-ce-weight -1", "--search-ce-weight nan",
                       "--search-ce-scale -1", "--search-ce-scale nan", "--search-ce-scale inf",
                       "--zero-search --search-ce-scale 1", "--zero-search --pool-mode search",
                       "--eval-opp-is-v62",
                       "--search-ref-kl-weight -1", "--search-ref-kl-weight nan",
                       "--zero-search --search-ce-weight 0.1", "--zero-search --search-ref-kl-weight 0.1",
                       "--zero-search --search-exact-lethal", "--zero-search --eval-mode both"):
            with self.subTest(option=option), patch("sys.stderr"), self.assertRaises(SystemExit):
                self.prepare(*option.split())

    def test_legacy_search_settings(self):
        self.prepare()
        state = json.loads(self.state.read_bytes())
        for key in ("eot_mask", "policy_logit_scale", "eval_policy_logit_scale", "eval_mode",
                    "eval_exact_lethal", "search_exact_lethal", "search_lethal_k", "search_lethal_ms",
                    "search_random_prob", "search_ev_max_per_root", "search_ev_keep_policy_top",
                    "search_ev_fresh_worlds", "search_ce_weight", "search_ref_kl_weight",
                    "pool_mode", "eval_opp_is_v62", "search_ce_scale"):
            state["settings"].pop(key, None)
        rl.save_json(self.state, state)
        a = self.prepare("--no-eot-mask")
        self.assertEqual((a.search_ce_weight, a.search_ref_kl_weight), (0., 0.))
        self.assertEqual((a.pool_mode, a.eval_opp_is_v62, a.search_ce_scale), ("pure", False, 0.))
        self.assertEqual((a.eot_mask, a.policy_logit_scale, a.eval_mode), (False, 1., "pure"))
        with self.assertRaisesRegex(ValueError, "same settings"):
            self.prepare("--eot-mask")

    def test_search_ce_and_ref_kl_loss(self):
        a = self.prepare("--rl-algo", "self_search", "--search-rollout-k", "8",
                         "--adv-loss-weight", "0", "--kl-coef", "0", "--search-ce-weight", "0.3",
                         "--search-ref-kl-weight", "0.5", "--search-fallback-weight", "0")
        scores = torch.tensor([[.01, -.02], [.02, -.01], [-.01, .02]], requires_grad=True)
        ref = torch.tensor([[-.03, .01], [.02, -.01], [.03, -.02]])
        chosen = torch.tensor([1, 0, 1])
        valid = torch.ones_like(scores, dtype=torch.bool)
        vis = torch.tensor([[True, True], [False, False], [False, False]])
        rows = [rl.Row(None, 0., row_kind=0, chosen=int(c), ref_lp=r.numpy())
                for c, r in zip(chosen, ref)]
        with patch.object(rl, "collate_steps_v2", return_value={"action_pos": valid}):
            batch = rl._pack(rows, None, a)
        torch.testing.assert_close(batch["ref_lp"], ref)
        loss, kl, _, action = rl.dueling_loss(
            scores, valid, chosen, torch.zeros(3), batch["ref_lp"], scores.log_softmax(-1),
            a, None, (torch.zeros_like(scores), vis), logit_scale=30.)
        ce = torch.nn.functional.cross_entropy(scores * 30, chosen, reduction="none")
        expected = torch.nn.functional.kl_div(
            (scores * 30).log_softmax(-1), (ref * 30).softmax(-1), reduction="none").sum(-1)
        torch.testing.assert_close(action, .3 * ce * vis.any(-1))
        torch.testing.assert_close(kl, expected)
        torch.testing.assert_close(loss, .3 * ce[0] + .5 * expected.sum())
        self.assertEqual((action[1] + kl[1]).item(), 0.)
        loss.backward()
        self.assertEqual(scores.grad[1].count_nonzero().item(), 0)
        self.assertLess(scores.grad[2, 0].item(), 0.)
        self.assertGreater(scores.grad[2, 1].item(), 0.)

        a.search_ce_scale = 7.5
        loss, kl, _, action = rl.dueling_loss(
            scores, valid, chosen, torch.zeros(3), batch["ref_lp"], scores.log_softmax(-1),
            a, None, (torch.zeros_like(scores), vis), logit_scale=30.)
        ce = -(scores * 7.5).log_softmax(-1)[0, chosen[0]]
        torch.testing.assert_close(action[0], .3 * ce, atol=0, rtol=0)
        torch.testing.assert_close(kl, expected)
        torch.testing.assert_close(loss, .3 * ce + .5 * expected.sum())

    def test_scaled_dueling_prior_and_zero_fallback(self):
        a = self.prepare("--rl-algo", "self_search", "--search-rollout-k", "8",
                         "--search-align-prior", "--search-fallback-weight", "0")
        scores = torch.tensor([[.001, -.001], [.002, .003]], requires_grad=True)
        valid = torch.ones_like(scores, dtype=torch.bool)
        ref = torch.tensor([[.001, 0.], [0., .001]])
        targets = torch.tensor([[.02, -.02], [0., 0.]])
        visited = torch.tensor([[True, True], [False, False]])
        args = (scores, valid, torch.tensor([0, 1]), torch.tensor([0., .5]), ref,
                scores.log_softmax(-1), a, None, (targets, visited))
        scaled = rl.dueling_loss(*args, logit_scale=30.)
        unscaled = rl.dueling_loss(*args)
        self.assertFalse(torch.allclose(scaled[2], unscaled[2]))
        a.search_prior_temp /= 30
        torch.testing.assert_close(scaled, rl.dueling_loss(*args))
        action_loss = scaled[3]
        self.assertGreater(action_loss[0].item(), 0.)
        self.assertEqual(action_loss[1].item(), 0.)
        action_loss.sum().backward()
        torch.testing.assert_close(scores.grad[1], torch.zeros(2))

    def test_scaled_ppo_matches_behavior_policy(self):
        a = self.prepare("--ppo-temp-scale", "--rollout-temp", ".5", "--kl-coef", "0")
        logits = torch.tensor([[.02, -.01]])
        lp = (logits * 30 / .5).log_softmax(-1)
        batch = dict(target_v=torch.ones(1), row_kind=torch.tensor([0]), policy_idx=torch.tensor([0]),
                     action_pos=torch.tensor([[0, 1]]), chosen=torch.tensor([1]),
                     old_logp=lp[:, 1], adv=torch.ones(1))
        model = Mock(return_value=(logits, torch.zeros(1)))
        _, metrics, _ = rl.ppo_loss(model, batch, a, logit_scale=30.)
        torch.testing.assert_close(metrics, torch.tensor([0., 0., -(lp.exp() * lp).sum(), 0., -1.]))

    def test_both_eval_modes(self):
        a = self.prepare("--eval-mode", "both", "--eval-exact-lethal", "--no-eot-mask",
                         "--eval-cross-decks", "--eval-opp-is-v62",
                         "--eval-policy-logit-scale", "30", "--eval-opp-ckpt", str(self.dll))
        for suffix, score in (("", .4), ("_search", .6)):
            folder = self.out / ("eval_iter_01" + suffix)
            folder.mkdir()
            rl.save_json(folder / "summary.json", dict(stats=dict(overall=score)))
        stats = {}
        with patch.object(rl.sp, "run") as run:
            self.assertEqual(rl.evaluate(a, 1, a.init_ckpt, "cpu", stats=stats), .6)
        self.assertEqual(stats, dict(eval_pure_overall=.4, eval_search_overall=.6))
        pure, search = [call.args[0] for call in run.call_args_list]
        for mode, cmd in (("pure", pure), ("search", search)):
            self.assertIn("--opp-is-v62", cmd)
            self.assertIn("--cross-decks", cmd)
            self.assertEqual(cmd[cmd.index("--mode") + 1], mode)
            self.assertIn("--no-v62-eot-mask", cmd)
        self.assertNotIn("--exact-lethal", pure)
        self.assertNotIn("--policy-logit-scale", pure)
        self.assertIn("--exact-lethal", search)
        self.assertEqual(float(search[search.index("--policy-logit-scale") + 1]), 30.)

    def test_custom_requires_explicit_match(self):
        other = self.dll.with_name("other.dll")
        other.touch()
        for _ in range(2):
            self.assertEqual(self.prepare("--engine-dll", str(other)).engine_dll, other)
        with self.assertRaisesRegex(ValueError, "same settings"):
            self.prepare()
        with self.assertRaisesRegex(ValueError, "same settings"):
            self.prepare("--engine-dll", str(self.dll))
