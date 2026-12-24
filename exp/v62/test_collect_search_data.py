import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from exp.v62 import collect_search_data as c
from exp.v62 import train_selfsearch_offline as offline
from exp.v62.encoder import FLAGS


def game(seed, seat):
    state = dict(Dense128=[0.] * 128, Tokens=[], OwnDeck=[dict(Id=f"card{seed}", Count=1)],
                 OppPlayed=[])
    action = dict(ActionType=1, SourceTokenIdx=0, TargetTokenIdx=0, Position=0,
                  ChooseOne=0, **dict.fromkeys(FLAGS, 0))
    sample = dict(Seat=1, State=state, EventCursor=0)
    steps = [dict(**sample, Turn=turn, Actions=[action, action], ChosenIdx=0,
                  OldLogProb=-.3, SearchQ=[1., -1.], SearchVisits=[k, 4])
             for turn, k in [(1, 12), (1, 16), (3, 8)]]
    return dict(Seed=seed, Seat=seat, Winner=1, Primary="deck", Opponent="other",
                EventsSeat1=[], EventsSeat2=[], Steps=steps, Turn0Samples=[sample], EotSamples=[sample])


class CollectorTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.argv = ["--ckpt", "dummy.pt", "--out-dir", tmp.name, "--start-seed", "101",
                     "--seeds", "2", "--self-frac", "1", "--legacy-frac", "0",
                     "--shard-seeds", "1", "--device", "cpu", "--min-disk" "-gb", "0",
                     "--skip-rollout", "--encode-workers", "1"]
        self.a = c.arguments(self.argv)
        self.paths = []
        for (path, _), seed, _ in c.shards(self.a):
            path.parent.mkdir(exist_ok=True)
            path.write_text("".join(json.dumps(game(seed, i)) + "\n" for i in (1, 2)), encoding="utf8")
            self.paths.append(path)
        cfg = SimpleNamespace(n_card_tokens=1, categorical=False, canonical_hand_slot=False)
        load = patch.object(c.rl, "load_v62", return_value=(SimpleNamespace(config=cfg), c.rl.V62Tokenizer()))
        load.start()
        self.addCleanup(load.stop)

    def test_export(self):
        self.a.encode_workers = 2
        stats = c.run(self.a)
        self.assertIs(stats["include_privileged"], False)
        self.assertEqual(stats, json.loads((self.out / "summary.json").read_text()))
        self.assertEqual((stats["games"], stats["errors"], stats["search_q_rows"]), (4, 0, 12))
        self.assertEqual(stats["avg_visits"], 16)
        self.assertEqual(stats["boosted_frac"], 1 / 3)
        self.assertEqual(stats["turn_start_frac"], 2 / 3)
        self.assertEqual(stats["oov_count"], 2)
        self.assertFalse(any(p.exists() for p in self.paths))
        data = torch.load(self.out / "search_buf.pt", map_location="cpu", weights_only=False)
        self.assertEqual([m["is_turn_start"] for m in data["meta"]], [True, False, True] * 4)
        for row, m in zip(data["rows"], data["meta"], strict=True):
            self.assertEqual(len(row), 8)
            self.assertIsNone(row[5])
            self.assertEqual(m["visits"].dtype, np.int16)
            self.assertEqual((m["seat"], m["primary_deck"], m["kind"], m["n_legal"]), (1, "deck", "self", 2))
            self.assertIn(data["oov"][f"card{m['seed']}"], row[0].card_gid)
        opts = SimpleNamespace(seed=1, val_only_holdout_frac=0., val_step_frac=1., eot_limit=0)
        for name, count in [("search", 12), ("val", 11)]:
            rows, held, _ = offline.read_buffer(self.out / f"{name}_buf.pt", name == "search",
                                                False, 1., c.rl.V62Tokenizer(), opts)
            self.assertEqual(len(rows), count)
            self.assertFalse(held)

    def test_include_privileged(self):
        ns = c.rl_args(self.a)
        self.assertIn("include_privileged=0", c.rl.learner_flags(ns))
        del ns.include_privileged
        self.assertIn("include_privileged=0", c.rl.learner_flags(ns))
        a = c.arguments(self.argv + ["--include-privileged"])
        self.assertIn("include_privileged=1", c.rl.learner_flags(c.rl_args(a)))
        self.assertFalse(c.arguments(self.argv + ["--no-include-privileged"]).include_privileged)
        stats = c.run(a)
        self.assertEqual(stats["search_q_rows"], 12)
        self.assertIs(json.loads((self.out / "summary.json").read_text())["include_privileged"], True)

    def test_flags(self):
        for tier, expected in [("gold", (16, 12, 6, 12, 64, 15)), ("silver", (12, 8, 4, 4, 24, 10)),
                               ("fast", (8, 6, 4, 4, 16, 8))]:
            a = c.arguments(self.argv + ["--budget-tier", tier])
            self.assertEqual(tuple(getattr(a, k) for k in c.FIELDS), expected)
            flags = dict(x.split("=") for x in c.rl.learner_flags(c.rl_args(a)))
            keys = ("rollout_k", "gumbel_m", "ev_rerank_top", "ev_worlds", "lethal_k", "lethal_ms")
            self.assertEqual(tuple(int(flags[k]) for k in keys), expected)
            self.assertEqual(flags["exact_lethal"], "1")
            self.assertEqual(flags["deterministic_search"], "1")
        ns = c.rl_args(c.arguments(self.argv + ["--rollout-k", "23", "--no-eot-mask", "--ev-top", "0"]))
        flags = dict(x.split("=") for x in c.rl.learner_flags(ns))
        self.assertFalse(ns.eot_mask)
        self.assertEqual(ns.init_ckpt, ns.ckpt)
        for k, v in dict(rollout_k=23, ev_rerank_top=0, exact_lethal=1, deterministic_search=1,
                         gumbel_scale=0, adv_spread_gate=0, prior_temp=1, rollout_temp=.7).items():
            self.assertEqual(float(flags[k]), v)

    def test_eval_matched_gold(self):
        legacy = list(c.rl.LEGACY_MODES["search"])
        a = c.arguments(self.argv + ["--budget-tier", "gold", "--eval-matched"])
        ns = c.rl_args(a)
        self.assertIs(ns.search_ev_keep_policy_top, False)
        self.assertIs(ns.search_ev_fresh_worlds, False)
        c.run(a)
        stats = json.loads((self.out / "summary.json").read_text())
        self.assertIs(stats["eval_matched"], True)
        self.assertEqual([stats[k] for k in ("rollout_temp", "mull_temp", "search_rollout_temp")], [0.] * 3)
        self.assertEqual(stats["effective_learner_flags"], c.rl.learner_flags(ns))
        flags = dict(x.split("=") for x in stats["effective_learner_flags"])
        for key, value in dict(ev_max_per_root=0, ev_keep_policy_top=0, ev_fresh_worlds=0,
                               rollout_temp=0.0, deterministic_search=1, ev_rerank_top=6, ev_worlds=12).items():
            self.assertEqual(flags[key], str(value))
        self.assertFalse(any(k.startswith("opp_") for k in flags))
        self.assertEqual(c.rl.LEGACY_MODES["search"], legacy)

    def test_ev_defaults_and_overrides(self):
        ns = c.rl_args(self.a)
        self.assertFalse(ns.eval_matched)
        self.assertEqual((ns.rollout_temp, ns.mull_temp, ns.search_rollout_temp), (.5, .05, .7))
        self.assertEqual(ns.search_ev_max_per_root, -1)
        self.assertIsNone(ns.search_ev_keep_policy_top)
        self.assertIsNone(ns.search_ev_fresh_worlds)
        keys = ("ev_max_per_root", "ev_keep_policy_top", "ev_fresh_worlds")
        flags = dict(x.split("=") for x in c.rl.learner_flags(ns))
        self.assertEqual([flags[k] for k in keys], ["1"] * 3)
        for mode in ([], ["--eval-matched"]):
            ns = c.rl_args(c.arguments(self.argv + ["--ev-max-per-root", "3", "--ev-keep-policy-top", "1",
                "--ev-fresh-worlds", "0", "--rollout-temp", ".2", "--mull-temp", ".1",
                "--search-rollout-temp", ".4"] + mode))
            self.assertEqual((ns.rollout_temp, ns.mull_temp, ns.search_rollout_temp), (.2, .1, .4))
            self.assertIs(ns.search_ev_keep_policy_top, True)
            self.assertIs(ns.search_ev_fresh_worlds, False)
            flags = dict(x.split("=") for x in c.rl.learner_flags(ns))
            self.assertEqual([flags[k] for k in keys], ["3", "1", "0"])

    def test_auto_scale(self):
        self.a.skip_rollout = False
        c.rl.load_v62.return_value[0].config.dueling_advantage = True
        files = [file for file, _, _ in c.shards(self.a)]
        with patch.object(c.rl, "collect_iteration", return_value=(files, dict(rollout_wall_s=2))) as collect:
            stats = c.run(self.a)
        self.assertEqual(collect.call_args.args[0].policy_logit_scale, 30.)
        self.assertEqual(collect.call_args.args[-1], "cpu")
        self.assertEqual(stats["games_per_hr"], 7200)
        self.assertEqual(stats["search_labels_per_hr"], 21600)

    def test_protection(self):
        self.a.min_disk_gb = 1e12
        with self.assertRaises(OSError):
            c.run(self.a)
        self.a.out_dir /= "rl-selfsearch-v3"
        with self.assertRaises(ValueError):
            c.run(self.a)
        self.assertFalse(self.a.out_dir.exists())

    def test_seed_check(self):
        self.a.seed_check_only = True
        self.assertEqual(c.run(self.a), dict(games=4, errors=0))
        self.paths[0].write_text(json.dumps(game(102, 1)))
        with self.assertRaises(ValueError):
            c.run(self.a)

    def test_failure_preserves_inputs(self):
        with patch.object(torch, "save", side_effect=[None, OSError("full")]):
            with self.assertRaises(OSError):
                c.run(self.a)
        self.assertEqual(list(self.out.iterdir()), [self.paths[0].parent])
        self.assertTrue(all(p.exists() for p in self.paths))
