from copy import deepcopy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from exp.v62 import eval_live as live
from exp.v62 import gpu_server as server
from exp.v62.gpu_server import MixedWorker, mask_v62_eot_jsonl
from exp.v62.encoder_v2 import (V622Encoder, build_wire_lookup, collate_steps_v2,
                                encode_wire_batch_v2, estimate_wire_seq_len)
from exp.v62.tokenizer import V62Tokenizer


def _make_wire_row(ev_meta, *, tag_ids=(10, 20, 30, 40), zones=(0, 1, 4, 5)):
    ntok = len(tag_ids)
    nev = len(ev_meta)
    dense = np.arange(128, dtype=np.float32) + 1.0
    attrs = np.ones((ntok, 44), dtype=np.float32)
    return {
        "dense": dense,
        "deck": np.array([1], dtype=np.int32),
        "deck_counts": np.array([1.0], dtype=np.float32),
        "played": np.array([], dtype=np.int32),
        "played_counts": np.array([], dtype=np.float32),
        "tok_ids": np.array(tag_ids, dtype=np.int32),
        "tok_zone": np.array(zones, dtype=np.uint8),
        "tok_slot": np.arange(ntok, dtype=np.uint8),
        "tok_attrs": attrs,
        "tok_comp_ids": np.zeros((ntok, 4), dtype=np.int32),
        "tok_comp_roles": np.zeros((ntok, 4), dtype=np.uint8),
        "ev_src": np.arange(nev, dtype=np.int32),
        "ev_tgt": np.arange(nev, dtype=np.int32),
        "ev_meta": np.array(ev_meta, dtype=np.uint8).reshape(nev, 5),
        "ev_delta": np.ones((nev, 6), dtype=np.float32),
    }


class InferenceParityTest(unittest.TestCase):
    def setUp(self):
        self.tok = V62Tokenizer(cards={"A": [17, 18], "B": [19]})
        self.cards = ["", "A", "B", "UNKNOWN", "UNK", "HIDDEN", "?"]
        r = _make_wire_row([[k, 1, 8, 20, 80] for k in range(6)],
                           tag_ids=(1, 2, 3, 5), zones=(4, 3, 6, 7))
        r["tok_comp_ids"][0] = [2, 0, 5, 0]
        r["tok_comp_ids"][2, 1] = 1
        r["tok_comp_roles"][0, 2] = 9
        r["ev_delta"][:] = np.arange(36).reshape(6, 6) - 17
        r.update(played=np.array([5], np.int32), played_counts=np.array([3], np.float32),
                 act_ids=np.array([[1, 5], [3, 2], [0, 1]], np.int32),
                 act_info=np.array([[13, 1, 3, -1, -2], [4, -1, 8, 9, 7],
                                    [2, 4, 0, 3, 2]], np.int16),
                 act_flags=np.eye(3, 4, dtype=np.float32))
        self.row = r
        self.empty = _make_wire_row([], tag_ids=(), zones=())
        self.empty.update(deck=[], deck_counts=[], act_ids=[], act_info=[], act_flags=[])

    def model(self):
        return server.V622Model(server.V622Config(
            vocab_size=64, d_model=32, n_heads=4, ptr_dim=8, ffn_dim=48, n_reader_layers=1,
            n_game_layers=1, categorical=True, dueling_advantage=True, max_seq_len=64)).eval()

    def test_batch_parity(self):
        for categorical in (False, True):
            for canonical in (False, True):
                enc = V622Encoder(self.tok, categorical=categorical, canonical_hand_slot=canonical,
                                  max_seq_len=18, max_events=4)
                lookup = build_wire_lookup(enc, self.cards)
                short = dict(self.row, act_ids=[], act_info=[], act_flags=[])
                short.pop("tok_comp_ids")
                short.pop("tok_comp_roles")
                for rows in ([self.row, short, self.empty], [self.empty], [self.row]):
                    steps = [enc.encode_wire_row(r, self.cards) for r in rows]
                    for r, step in zip(rows, steps):
                        self.assertEqual(estimate_wire_seq_len(r, 4, 18), step.value_pos + 1)
                    for cache in (False, True):
                        expected = collate_steps_v2(steps, self.tok, use_cache=cache)
                        actual = encode_wire_batch_v2(rows, enc, *lookup, use_cache=cache)
                        self.assertEqual(expected.keys(), actual.keys())
                        for k, v in expected.items():
                            self.assertEqual(actual[k].dtype, v.dtype, k)
                            if k.endswith("ref_id"):
                                v = torch.zeros_like(v)
                            self.assertTrue(torch.equal(actual[k], v), k)
                enc.max_seq_len = 15
                with self.assertRaisesRegex(ValueError, "State and glossary exceed sequence capacity"):
                    encode_wire_batch_v2([self.row], enc, *lookup)

    @torch.no_grad()
    def test_projection_cache(self):
        model = self.model()
        enc = V622Encoder(self.tok, categorical=True)
        steps = [enc.encode_wire_row(r, self.cards) for r in (self.row, self.empty)]
        expected = model(collate_steps_v2(steps, self.tok))
        model.build_card_cache(self.tok)
        batch = collate_steps_v2(steps, self.tok, use_cache=True)
        actual = model(batch)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        with patch.object(model.policy_head, "forward", side_effect=AssertionError):
            scores, values = model(batch, value_only=True)
        self.assertIsNone(scores)
        self.assertTrue(torch.equal(values, actual[1]))
        model.train(True)
        for name in ("_ptr_cache", "_src_scaled", "_tgt_scaled", "_card_scaled"):
            self.assertIsNone(getattr(model, name))

    def test_frozen_reader_keeps_projection_gradients(self):
        model = self.model()
        model.build_card_cache(self.tok)
        model.reader.requires_grad_(False)
        model.build_card_cache(self.tok, allow_train=True)
        model.train()
        self.assertIsNone(model._ptr_cache)
        self.assertIsNone(model._src_scaled)
        enc = V622Encoder(self.tok, categorical=True)
        batch = encode_wire_batch_v2([self.row], enc, *build_wire_lookup(enc, self.cards))
        logits, values = model(batch)
        (logits.sum() + values.sum()).backward()
        for param in (model.card_scale, model.src_card_proj.weight, model.tgt_card_proj.weight,
                      model.ent_proj.weight):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    @torch.inference_mode()
    def test_cuda_static_projections(self):
        enc = V622Encoder(self.tok, categorical=True)
        batch = encode_wire_batch_v2([self.row, self.empty], enc, *build_wire_lookup(enc, self.cards))
        for dtype in (torch.float32, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            model = self.model().to(device="cuda", dtype=dtype)
            model.build_card_cache(self.tok)
            inputs = {k: v.pin_memory().to("cuda", dtype=dtype if v.is_floating_point() else v.dtype,
                                            non_blocking=True) for k, v in batch.items()}
            actual = model(inputs)
            with patch.object(model, "_ptr_cache", None):
                expected = model(inputs)
            for a, b in zip(actual, expected):
                # CUDA can choose different FP32 GEMM kernels for catalog and batch shapes.
                tol = 1e-5 if dtype == torch.float32 else 0
                torch.testing.assert_close(a, b, atol=tol, rtol=tol)

    def test_checkpoint_max_events(self):
        worker = MixedWorker(SimpleNamespace(device="cpu", bf16=False, max_batch=8))
        self.addCleanup(worker.close)
        model = self.model()
        config = vars(model.config).copy()
        config.pop("max_events")
        for expected in (64, 128):
            if expected == 128:
                config["max_events"] = expected
            checkpoint = dict(config=config, model=model.state_dict(), tokenizer=dict(cards={"A": [17, 18], "B": [19]}))
            with patch.object(torch, "load", return_value=checkpoint):
                loaded, tok = server.load_v62("checkpoint.pt", None)
            self.assertEqual(loaded.config.max_events, expected)
            worker._register_v62(loaded, tok, self.cards, ([], []), False, 1.)
            self.assertEqual(worker.encoders[loaded][0].max_events, expected)

    def test_worker(self):
        args = SimpleNamespace(device="cpu", bf16=False, max_batch=8, tokenizer=None, raw_heads=None)
        worker = MixedWorker(args)
        self.addCleanup(worker.close)
        model = self.model()
        with patch.object(server, "load_v62", return_value=(model, self.tok)):
            worker.add_v62(0, "checkpoint.pt", args)
        r = self.row
        e, a = deepcopy(r), deepcopy(r)
        e["ev_delta"][-1, 0] += 1
        a["act_info"][0, 0] = 2
        with patch.object(model, "forward", wraps=model.forward) as forward:
            out = worker.predict(model, 7, None, 1, [r, deepcopy(r), e, a])
            again = worker.predict(model, 7, None, 3, [r])
            self.assertEqual(forward.call_count, 1)
            self.assertEqual(len(forward.call_args.args[0]["token_ids"]), 3)
        for result in (out[1], again[0]):
            self.assertEqual(result[0], out[0][0])
            np.testing.assert_array_equal(result[1], out[0][1])
        self.assertEqual(worker.cache_stats()["dedupe_hits"], 1)
        self.assertEqual(worker.cache_stats()["misses"], 3)
        for row in (r, e):
            row["ev_meta"][-1] = [6, 1, 0, 0, 3]
        self.assertEqual(worker.predict(model, 7, None, 2, [r]),
                         worker.predict(model, 7, None, 2, [e]))
        self.assertEqual(worker.cache_stats()["hits"], 2)
        with server.MixedAutoServer(("127.0.0.1", 0), worker, static_weights=True) as tcp:
            tcp.track(1, server.wire.perf_counter())
            stats = tcp.control({"op": "stats"})
            self.assertEqual(stats[1]["calls"], 1)
            self.assertEqual(stats["v62_cache"], worker.cache_stats())
        keys = []
        def enqueue(job):
            keys.append(job[0])
            job[2][0].set_result(out[0])
        with patch.object(worker.queue, "put", side_effect=enqueue):
            for op in (1, 3):
                worker.submit(worker.slots[0], op, [r])
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(keys[0][-1], 3)

    def test_lru_limits(self):
        cache = server.V62Cache(2, 12)
        a, b, c = [(1, True, s) for s in (b"a", b"b", b"c")]
        cache.put(a, 0.)
        cache.put(b, 1.)
        self.assertEqual(cache.get(a), 0.)
        cache.put(c, 2.)
        self.assertIsNone(cache.get(b))
        cache.put((1, True, b"123456"), 3.)
        self.assertEqual(cache.stats()["rows"], 1)
        self.assertLessEqual(cache.stats()["bytes"], 12)


class V62SearchValueTest(unittest.TestCase):
    def test_jsonl_guard_preserves_non_eot_states(self):
        for history in ([], [dict(EventType=2, IsOwn=1)], [dict(EventType=6, IsOwn=0)]):
            game = dict(EventsSeat0=history)
            sample = dict(Seat=0, State={})
            if history:
                sample["EventCursor"] = len(history)
            out, step = mask_v62_eot_jsonl(game, sample)
            self.assertIs(out, game)
            self.assertIs(step["State"], sample["State"])
            self.assertEqual(step, dict(Seat=0, EventCursor=len(history), State={}, Actions=[]))

    def test_jsonl_wire_eot_compact_step_exact_parity(self):
        cards = ["", "A", "B", "GLOBAL_SPELL_SCHOOLS", "TAG_406"]
        # Only six earlier events survive the wire window and current-turn cut.
        meta = [[1, 0, 2, i % 16, 2] for i in range(50)]
        meta += [[2, 1, 1, i % 16, 3] for i in range(249)] + [[6, 1, 0, 0, 3]]
        row = _make_wire_row(meta[-256:], tag_ids=(3, 4, 4, 1, 2, 1, 2, 1, 2, 1),
                             zones=(6, 7, 1, 3, 4, 5, 6, 6, 6, 7))
        row.update(act_ids=[], act_info=[], act_flags=[])
        row["ev_src"][:] = 1
        row["ev_tgt"][:] = 2
        row["tok_attrs"][6:8, 3] = 0
        row["tok_attrs"][7, 0] = 0.5
        history = [dict(EventType=k, IsOwn=o, TargetSide=s, TurnStep=t, Turn=n,
                        SourceCardId="A", TargetCardId="B", Delta6=[1.0] * 6)
                   for k, o, s, t, n in meta]
        tokens = [dict(CardId=cards[c], Zone=int(z), Slot=i, Attrs=attrs.tolist())
                  for i, (c, z, attrs) in enumerate(zip(row["tok_ids"], row["tok_zone"], row["tok_attrs"]))]
        state = dict(Dense128=row["dense"].tolist(), Tokens=tokens,
                     OwnDeck=[dict(Id="A", Count=1)], OppPlayed=[])
        sample = dict(Seat=1, EventCursor=len(history), State=state)
        game = dict(EventsSeat1=history + [dict(EventType=1, IsOwn=0)], EotSamples=[sample])
        original_game, original_row = deepcopy(game), deepcopy(row)

        enc = V622Encoder(V62Tokenizer(cards={c: [i] for i, c in enumerate(cards) if i}),
                          n_card_tokens=2, categorical=True)
        wire = MixedWorker._mask_v62_eot_row(row, frozenset({3}), frozenset({3, 4}))
        expected = enc.encode_wire_row(wire, cards)
        masked_game, step = mask_v62_eot_jsonl(game, sample)
        self.assertEqual(step["EventCursor"], 6)
        self.assertEqual(masked_game, {"EventsSeat1": history[44:50]})
        self.assertEqual([t["Slot"] for t in step["State"]["Tokens"]], [2, 0, 4, 5, 0, 0, 0, 0])
        actual = enc.encode_jsonl_step(masked_game, step)
        self.assertEqual(game, original_game)
        for key, value in original_row.items():
            np.testing.assert_array_equal(row[key], value, err_msg=key)
        for key, value in vars(expected).items():
            if key != "numeric":
                np.testing.assert_array_equal(getattr(actual, key), value, err_msg=key, strict=True)
        self.assertEqual(actual.numeric.keys(), expected.numeric.keys())
        for name, (positions, values) in expected.numeric.items():
            np.testing.assert_array_equal(actual.numeric[name][0], positions, err_msg=name, strict=True)
            np.testing.assert_array_equal(actual.numeric[name][1], values, err_msg=name, strict=True)

    def test_eot_mask_skips_mulligan_and_midturn(self):
        # Empty events (Turn 0 mulligan)
        mull = _make_wire_row([])
        out_mull = MixedWorker._mask_v62_eot_row(mull, frozenset({10}), frozenset({20}))
        self.assertIs(out_mull, mull)

        # Mid-turn own attack (kind=2, own=1) -> untouched
        mid = _make_wire_row([[1, 0, 0, 0, 2], [2, 1, 0, 0, 3]])
        out_mid = MixedWorker._mask_v62_eot_row(mid, frozenset({10}), frozenset({20}))
        self.assertIs(out_mid, mid)

    def test_eot_mask_clears_leaks_and_preserves_inputs(self):
        # Turn 2 opp play, Turn 3 own attack, Turn 3 own END_TURN (kind=6, own=1)
        meta = [
            [1, 0, 0, 0, 2],
            [2, 1, 0, 0, 3],
            [6, 1, 0, 0, 3],
        ]
        row = _make_wire_row(meta, tag_ids=(10, 20, 25, 30, 40), zones=(6, 7, 1, 4, 5))
        orig_dense = row["dense"].copy()
        orig_attrs = row["tok_attrs"].copy()

        masked = MixedWorker._mask_v62_eot_row(row, frozenset({10}), frozenset({20}))

        # Input row must not be mutated in-place.
        np.testing.assert_array_equal(row["dense"], orig_dense)
        np.testing.assert_array_equal(row["tok_attrs"], orig_attrs)

        # Dead tags stripped (zone 6 id=10 via global_strip, zone 7 id=20 via strip_ids).
        self.assertEqual(masked["tok_ids"].tolist(), [25, 30, 40])
        self.assertEqual(masked["tok_zone"].tolist(), [1, 4, 5])

        # Own hand (zone 1 -> index 0) attr[11] cleared;
        # Own-board (zone 4 -> index 1) ready/attacks_remaining cleared;
        # Enemy-board (zone 5 -> index 2) preserved.
        self.assertEqual(masked["tok_attrs"][0, 11], 0.0)
        self.assertEqual(masked["tok_attrs"][1, 16], 0.0)
        self.assertEqual(masked["tok_attrs"][1, 24], 0.0)
        self.assertEqual(masked["tok_attrs"][2, 16], 1.0)
        self.assertEqual(masked["tok_attrs"][2, 24], 1.0)

        # Turn-delta temporal slots & EOT dead dense features zeroed.
        np.testing.assert_array_equal(masked["dense"][89:93], np.zeros(4, dtype=np.float32))
        self.assertEqual(masked["dense"][76], 0.0)
        self.assertEqual(masked["dense"][107], 0.0)

        # Current-turn own events truncated; prior opponent turn preserved.
        self.assertEqual(len(masked["ev_meta"]), 1)
        self.assertEqual(masked["ev_meta"][0].tolist(), [1, 0, 0, 0, 2])
        self.assertEqual(len(masked["ev_src"]), 1)
        self.assertEqual(len(masked["ev_delta"]), 1)

    def test_cross_deck_flags(self):
        base = ["eval-v6", "--ckpt", "x", "--out-dir", "y"]
        for flags, expected in [
            ([], (False, False)),
            (["--cross-decks"], (True, False)),
            (["--opp-is-v62"], (False, True)),
            (["--cross-decks", "--opp-is-v62"], (True, True)),
        ]:
            with self.subTest(flags=flags):
                args = live.parse_args(base + flags)
                self.assertEqual((args.cross_decks, args.opp_is_v62), expected)

    def test_verify_cross_deck_summary(self):
        legacy = dict(errors=0, games=2, mull_draws=16, learner_cfg=live.POLICY, opp_cfg=live.SEARCH)
        live.verify(legacy, 1)
        summary = dict(legacy, swap_decks=True, record=False)
        live.verify(summary, 1, swap_decks=True, record=False)
        with self.assertRaisesRegex(ValueError, "swap_decks"):
            live.verify(summary, 1, swap_decks=False, record=False)
        with self.assertRaisesRegex(ValueError, "record"):
            live.verify(summary, 1, swap_decks=True, record=True)

    def test_verify_v62_search_symmetry(self):
        cfg = dict(live.SEARCH, ExactLethal=False, LethalK=0, LethalMs=0, EvPriorLambda=.002)
        summary = dict(errors=0, games=2, mull_draws=16, learner_cfg=cfg, opp_cfg=cfg)
        live.verify(summary, 1, mode="search", opp_mode="search", opp_is_v62=True)
        with self.assertRaisesRegex(ValueError, "config"):
            live.verify(dict(summary, opp_cfg=live.SEARCH), 1, mode="search",
                        opp_mode="search", opp_is_v62=True)

    @staticmethod
    def _mirror_games(pairs_by_seed):
        games = {}
        for seed, pairs in enumerate(pairs_by_seed):
            for seat, (left, right) in enumerate(pairs, 1):
                games[seed, seat, 0] = dict(Seat=seat, Winner=left)
                games[seed, 3 - seat, 1] = dict(Seat=3 - seat, Winner=right)
        return games

    def test_cross_pair_stats_symmetric(self):
        games = self._mirror_games([[(1, 1), (1, 1)], [(2, 2), (2, 2)]])
        self.assertEqual(live.cross_pair_stats(games), dict(
            complete_seeds=2, mirror_pairs=4, mirror_gains=0, mirror_losses=0,
            mirror_ties=4, mcnemar_p=1.0, ci95=[.5, .5]))

    def test_cross_pair_stats_skill_advantage(self):
        # Seed scores .75, .75, .75, .50 give mean .6875 and standard error .0625.
        games = self._mirror_games([[(1, 2), (1, 1)]] * 3 + [[(1, 2), (1, 2)]])
        self.assertEqual(live.cross_pair_stats(games), dict(
            complete_seeds=4, mirror_pairs=8, mirror_gains=4, mirror_losses=1,
            mirror_ties=3, mcnemar_p=.375, ci95=[.565, .81]))

    def test_compact_swapped_cthun(self):
        row = dict.fromkeys(live.FIELDS, 0)
        row.update(Seed=7, Primary="other", Opponent="克苏恩德")

        def compact(**changes):
            lines = [json.dumps(dict(row, Seat=seat, **changes)) for seat in (1, 2)]
            return live.compact(lines, 7, 1, require_cthun=True, swapped=True, key_swap=True)

        games = compact()
        self.assertEqual(set(games), {(7, 1, 1), (7, 2, 1)})
        for game in games.values():
            self.assertEqual(game["Swap"], 1)
        with self.assertRaisesRegex(ValueError, "Invalid game"):
            compact(Primary="克苏恩德", Opponent="other")
        with self.assertRaisesRegex(ValueError, "Invalid swap"):
            compact(Swap=0)

    def test_k16_vs_pure(self):
        flags = dict(f.split("=", 1) for f in live.SEARCH_R12 + live.OPP_PURE)
        self.assertEqual(flags["rollout_k"], "16")
        self.assertEqual(sum(f.startswith("opp_ev_prior_lambda=") for f in live.ZERO_FLAGS), 1)
        opp = dict(live.POLICY, GumbelM=int(flags["opp_gumbel_m"]),
                   EvPriorLambda=float(flags["opp_ev_prior_lambda"]),
                   SearchMode=flags["opp_search_mode"])
        self.assertEqual((opp["GumbelM"], opp["EvPriorLambda"], opp["SearchMode"]),
                         (8, 0, "legacy"))
        summary = dict(errors=0, games=2, mull_draws=16, opp_cfg=opp,
                       learner_cfg=dict(live.SEARCH, EvPriorLambda=float(flags["ev_prior_lambda"])))
        live.verify(summary, 1, mode="search", opp_mode="pure", exact_lethal=True)

    def test_eval_live_search_r12_flags_and_verify(self):
        a = live.parse_args(["eval-v6", "--ckpt", "x", "--out-dir", "y",
                             "--mode", "search", "--exact-lethal"])
        self.assertTrue(a.exact_lethal)
        self.assertTrue(a.v62_eot_mask)
        self.assertEqual(a.policy_logit_scale, 0.0)

        summary_r12 = dict(
            errors=0, games=2, mull_draws=16,
            learner_cfg=dict(live.SEARCH, EvPriorLambda=0.002, AdvSpreadGate=0, PriorTemp=1),
            opp_cfg=dict(live.SEARCH, AdvSpreadGate=0, PriorTemp=1),
        )
        live.verify(summary_r12, 1, mode="search", opp_mode="search", exact_lethal=True)
        with self.assertRaises(ValueError):
            live.verify(summary_r12, 1, mode="search", opp_mode="search", exact_lethal=False)


if __name__ == "__main__":
    unittest.main()
