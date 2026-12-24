from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from exp.v62 import eval_live, gpu_server as server
from exp.v62.encoder_v2 import V622Encoder, collate_steps_v2
from exp.v62.eot_mask import mask_v62_eot_jsonl, mask_v62_eot_wire_row
from exp.v62.test_v62_search_value import _make_wire_row
from exp.v62.tokenizer import V62Tokenizer
from . import build_eot_corpus, train_eot_value
from .common import FROZEN, load_pt


def fixture():
    cards = ["", "A", "B", "GLOBAL_SPELL_SCHOOLS", "TAG_406"]
    meta = [[2, 0, 1, 0, 1]]*50 + [[2, 1, 1, 1, 2]]*249 + [[6, 1, 0, 0, 2], [13, 0, 0, 0, 2]]
    row = _make_wire_row(meta[-256:], tag_ids=(3, 4, 1, 2, 1, 2, 1), zones=(6, 7, 1, 3, 4, 6, 7))
    row["tok_attrs"][5, 3] = 0
    row["ev_src"][:] = 1
    row["ev_tgt"][:] = 2
    row.update(act_ids=[], act_info=[], act_flags=[])
    history = [dict(EventType=k, IsOwn=o, TargetSide=s, TurnStep=t, Turn=n,
                    SourceCardId="A", TargetCardId="B", Delta6=[1.]*6) for k, o, s, t, n in meta]
    state = dict(Dense128=row["dense"].tolist(), OwnDeck=[dict(Id="A", Count=1)], OppPlayed=[],
                 Tokens=[dict(CardId=cards[c], Zone=int(z), Slot=i, Attrs=attrs.tolist())
                         for i, (c, z, attrs) in enumerate(zip(row["tok_ids"], row["tok_zone"], row["tok_attrs"]))])
    sample = dict(Seat=1, Turn=2, EventCursor=len(history), State=state)
    return cards, row, dict(EventsSeat1=history, EotSamples=[sample]), sample


def tiny_model(macro=0):
    return server.V622Model(server.V622Config(
        version="v6.2.3", vocab_size=64, d_model=32, n_heads=4, ptr_dim=8,
        ffn_dim=48, n_reader_layers=1, n_game_layers=2, categorical=True,
        canonical_hand_slot=True, max_seq_len=64, max_events=8, q_head=True,
        macro_skip_hidden=macro)).eval()


class MaskTests(unittest.TestCase):
    def test_keep_curr_turn(self):
        cards, row, game, sample = fixture()
        saved_game, saved_row = deepcopy(game), deepcopy(row)
        masked_game, masked = mask_v62_eot_jsonl(game, sample, mode="keep_curr_turn")
        wire = mask_v62_eot_wire_row(row, {3}, {3, 4}, mode="keep_curr_turn")
        self.assertEqual(masked["EventCursor"], 255)
        self.assertEqual(masked_game["EventsSeat1"], game["EventsSeat1"][-256:-1])
        self.assertEqual(wire["ev_meta"][-1, 0], 6)
        self.assertEqual(len(wire["ev_meta"]), 255)
        for i in (76, 89, 90, 91, 92, 107):
            self.assertEqual(masked["State"]["Dense128"][i], 0)
            self.assertEqual(wire["dense"][i], 0)
        np.testing.assert_array_equal(wire["tok_zone"], [1, 3, 4, 6, 7])
        self.assertEqual(wire["tok_attrs"][0, 11], 0)
        self.assertEqual(wire["tok_attrs"][1, 2], 0)
        self.assertEqual(wire["tok_attrs"][1, 9], 0)
        self.assertEqual(wire["tok_attrs"][2, 16], 0)
        self.assertEqual(wire["tok_attrs"][2, 24], 0)
        self.assertEqual(wire["tok_attrs"][3, 9], 0)
        tok = V62Tokenizer(cards={c: [i+17] for i, c in enumerate(cards) if i})
        enc = V622Encoder(tok, max_events=256, categorical=True)
        a = enc.encode_jsonl_step(masked_game, masked)
        b = enc.encode_wire_row(wire, cards)
        for key, value in collate_steps_v2([a], tok).items():
            torch.testing.assert_close(value, collate_steps_v2([b], tok)[key], rtol=0, atol=0)
        self.assertEqual(game, saved_game)
        for key in saved_row:
            np.testing.assert_array_equal(row[key], saved_row[key])
        self.assertIs(mask_v62_eot_wire_row(row, {3}, {3, 4}), row)
        self.assertIs(mask_v62_eot_jsonl(game, sample)[0], game)
        self.assertIs(mask_v62_eot_wire_row(row, {3}, {3, 4}, mode="none"), row)
        self.assertEqual(mask_v62_eot_jsonl(game, sample, mode="none")[1], dict(sample, Actions=[]))
        for keep in ([], [[6, 0, 0, 0, 2], [13, 1, 0, 0, 2]], [[2, 1, 0, 0, 2], [13, 1, 0, 0, 2]]):
            other = _make_wire_row(keep)
            self.assertIs(mask_v62_eot_wire_row(other, set(), set(), mode="keep_curr_turn"), other)
            events = [dict(EventType=m[0], IsOwn=m[1]) for m in keep]
            g = dict(EventsSeat1=events)
            self.assertIs(mask_v62_eot_jsonl(g, dict(sample, EventCursor=len(events)), mode="keep_curr_turn")[0], g)
        with self.assertRaises(ValueError):
            mask_v62_eot_jsonl(game, sample, mode="bad")


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.tok = V62Tokenizer(cards={"A": [17], "B": [18]})
        self.cards = ["", "A", "B"]
        self.row = _make_wire_row([[2, 0, 1, 0, 1], [2, 1, 1, 0, 2], [6, 1, 0, 0, 2]],
                                  tag_ids=(1, 2), zones=(3, 4))
        self.row["ev_src"][:] = 1
        self.row["ev_tgt"][:] = 2
        self.row.update(act_ids=np.array([[1, 2]], np.int32),
                        act_info=np.array([[2, 0, 1, 0, 0]], np.int16),
                        act_flags=np.zeros((1, 4), np.float32))
        enc = V622Encoder(self.tok, categorical=True, canonical_hand_slot=True, max_events=8)
        self.steps = [enc.encode_wire_row(self.row, self.cards)]*2

    def test_macro(self):
        model = tiny_model(64)
        batch = collate_steps_v2(self.steps, self.tok)
        self.assertEqual(batch["dense"].shape, (2, 128))
        with torch.no_grad():
            full = model(batch)[1]
            torch.testing.assert_close(full, model(batch, value_only=True)[1], rtol=0, atol=0)
            model.build_card_cache(self.tok)
            cached = collate_steps_v2(self.steps, self.tok, use_cache=True)
            torch.testing.assert_close(full, model(cached, value_only=True)[1], rtol=1e-5, atol=1e-5)
        model.train()
        model(batch, value_only=True)[1].square().mean().backward()
        for name, p in model.named_parameters():
            if name.startswith(("macro_", "value_head.")):
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertFalse(any(k.startswith("macro_") for k in tiny_model().state_dict()))
        if torch.cuda.is_available():
            model.eval().cuda()
            model.build_card_cache(self.tok)
            cuda_batch = collate_steps_v2(self.steps, self.tok, device="cuda", use_cache=True)
            with torch.no_grad():
                fp32 = model(cuda_batch, value_only=True)[1]
                model.bfloat16()
                model.build_card_cache(self.tok)
                bf16 = model({k: v.bfloat16() if v.is_floating_point() else v for k, v in cuda_batch.items()},
                             value_only=True)[1]
                torch.testing.assert_close(fp32, bf16.float(), rtol=.1, atol=.02)

    def _ckpt(self, path):
        model = tiny_model()
        torch.save(dict(version=model.config.version, config=asdict(model.config), model=model.state_dict(),
                        tokenizer_path=json.dumps(dict(merges=[], cards=self.tok.card_tokens))), path)
        return model

    def test_slots_and_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"init.pt"
            self._ckpt(path)
            args = SimpleNamespace(device="cpu", bf16=False, max_batch=8, tokenizer=None, raw_heads=None,
                                   v62_eot_mask_mode0="keep_curr_turn", v62_eot_mask_mode1="legacy")
            worker = server.MixedWorker(args)
            try:
                worker.add_v62(0, path, args)
                worker.add_v62(1, path, args)
                models = [worker.slots[slot][0] for slot in (0, 1)]
                results = [worker.predict(m, 3, None, 2, [self.row])[0] for m in models]
                self.assertNotEqual(results[0], results[1])
                self.assertEqual(worker.cache_stats()["misses"], 2)
                for m, expected in zip(models, results):
                    self.assertEqual(worker.predict(m, 3, None, 2, [self.row])[0], expected)
                self.assertEqual(worker.cache_stats()["hits"], 2)
            finally:
                worker.close()
        args = eval_live.parse_args(["eval-v6", "--ckpt", "a.pt", "--out-dir", "eval",
                                     "--v62-eot-only-value", "--v62-eot-mask-mode0", "keep_curr_turn",
                                     "--v62-eot-mask-mode1", "legacy"])
        self.assertTrue(args.v62_eot_only_value)
        self.assertEqual(args.v62_eot_mask_mode0, "keep_curr_turn")
        self.assertEqual(args.v62_eot_mask_mode1, "legacy")

    def test_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            init = self._ckpt(root/"init.pt")
            dense = torch.from_numpy(np.stack([s.numeric["dense"][1][0] for s in self.steps]))
            for name, seeds in (("train", [1, 2]), ("val", [3, 4])):
                torch.save(dict(steps=self.steps, dense128=dense, y=torch.tensor([0., 1.]),
                                seeds=torch.tensor(seeds), mask_mode="keep_curr_turn", max_events=8),
                           root/f"{name}.pt")
            torch.save(dict(steps_a=self.steps, steps_b=self.steps, p_a=torch.tensor([.7, .3]),
                            p_b=torch.tensor([.4, .6]), n_worlds=torch.tensor([32, 32]),
                            seeds=torch.tensor([5, 6]), weights=torch.ones(2)), root/"mw.pt")
            for macro in (0, 32):
                out = root/f"run{macro}"
                flags = ["--init-ckpt", str(root/"init.pt"), "--train-pt", str(root/"train.pt"),
                         "--val-pt", str(root/"val.pt"), "--out-dir", str(out), "--device", "cpu",
                         "--epochs", "1", "--batch-size", "2", "--lr", ".001", "--mw-pt", str(root/"mw.pt"),
                         "--mw-epochs", "1"]
                if macro:
                    flags += ["--macro-skip-hidden", str(macro), "--macro-pretrain-epochs", "1",
                              "--zero-init-res-head", "--res-l2", ".1"]
                train_eot_value.main(flags)
                for filename in ("best.pt", "final.pt", "epoch0.pt", "epoch1.pt", "epoch2.pt"):
                    trained, _ = server.load_v62(out/filename, None)
                    self.assertEqual(trained.config.macro_skip_hidden, macro)
                    for k, v in init.state_dict().items():
                        if k.startswith(FROZEN):
                            self.assertTrue(torch.equal(v, trained.state_dict()[k]), k)
                self.assertFalse(torch.equal(init.value_head[-1].weight, trained.value_head[-1].weight))


class CorpusTests(unittest.TestCase):
    def test_corpus_split_and_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards, _, game, _ = fixture()
            tokenizer = root/"tokenizer.json"
            tokenizer.write_text(json.dumps(dict(merges=[], cards={c: [17+i] for i,c in enumerate(cards) if i})))
            source = root/"games.jsonl"
            seeds = list(range(1, 8)) + [5400000]
            source.write_text("\n".join(json.dumps(dict(game, Seed=s, Winner=s%3)) for s in seeds))
            parts = {}
            for mode in ("legacy", "keep_curr_turn"):
                out = root/mode
                summary = build_eot_corpus.main(["--inputs", str(source), "--tokenizer", str(tokenizer),
                    "--mask-mode", mode, "--out-dir", str(out), "--workers", "1", "--val-frac", ".5"])
                self.assertEqual(summary["total_games"], 8)
                self.assertEqual(summary["trailing_burn_eots"], 7)
                parts[mode] = [load_pt(out/f"{part}.pt") for part in ("train", "val")]
            for a,b in zip(parts["legacy"], parts["keep_curr_turn"]):
                torch.testing.assert_close(a["seeds"], b["seeds"])
                self.assertNotIn(5400000, a["seeds"].tolist())
                torch.testing.assert_close(a["y"], b["y"])
                self.assertTrue(torch.all(b["dense128"][:, 76] == 0))


class PairedLossTests(unittest.TestCase):
    def test_paired_losses_have_finite_gradients(self):
        for kind in ("prob_mse", "prob_huber", "logit_bce"):
            va = torch.tensor([.2, -.1], requires_grad=True)
            vb = torch.tensor([-.2, .1], requires_grad=True)
            soft, pair = train_eot_value.paired_losses(va, vb, torch.tensor([.7, .2]),
                torch.tensor([.3, .8]), torch.ones(2), kind)
            (soft+pair).backward()
            self.assertTrue(torch.isfinite(va.grad).all())
            self.assertTrue(torch.isfinite(vb.grad).all())


if __name__ == "__main__":
    unittest.main()
