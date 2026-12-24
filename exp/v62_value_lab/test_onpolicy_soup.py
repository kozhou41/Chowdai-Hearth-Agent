from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from exp.v62 import gpu_server
from exp.v62.encoder_v2 import V622Encoder, catalog
from exp.v62.eot_mask import mask_v62_eot_jsonl
from exp.v62.tokenizer import V62Tokenizer
from . import build_onpolicy_corpus as corpus, soup_value, train_eot_value
from .build_eot_corpus import ENCODING
from .common import FROZEN, load_pt, sha256
from .test_value_lab import fixture, tiny_model


class OnPolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cards, _, self.game, sample = fixture()
        self.tokenizer = self.root / "tokenizer.json"
        self.tok = V62Tokenizer(cards={c: [i+17] for i, c in enumerate(cards) if i})
        self.tok.save(self.tokenizer)
        self.step = V622Encoder(self.tok, max_events=128, **ENCODING).encode_jsonl_step(
            *mask_v62_eot_jsonl(self.game, sample, mode="legacy"))
        self.holdout = self.buffer("holdout.pt", [5400000, 42])
        self.train = self.buffer("train_buf.pt", [5401000, 5402999])

    def buffer(self, name, seeds=None, **kwargs):
        path = self.root / name
        data = dict(eot=[(self.step, 0.), (self.step, 1.)], mask_mode="legacy", max_events=128, oov={})
        if seeds is not None:
            data["meta"] = dict(eot=[dict(seed=s, turn=2, seat=1) for s in seeds])
        data.update(kwargs)
        torch.save(data, path)
        return path

    def build(self, paths=None, **kwargs):
        return corpus.build_corpus(paths or [self.train], self.holdout, self.tokenizer,
                                   encode_workers=1, **kwargs)

    def test_reject_holdout_and_forbidden_training_seeds(self):
        with self.assertRaisesRegex(ValueError, "Holdout buffer"):
            self.build([self.root / "*.pt"])
        for seed in (5400000, 5501999, 42):
            bad = self.buffer("bad.pt", [5401000, seed])
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "forbidden training seeds"):
                self.build([bad], val_buf_weights=[0.])
        bad = self.buffer("bad.pt", meta=dict(turn0=[dict(seed=5400001)]))
        with self.assertRaisesRegex(ValueError, "forbidden training seeds"):
            self.build([bad])
        exclusion = self.root / "excluded.pt"
        torch.save(dict(seeds=torch.tensor([5402999])), exclusion)
        with self.assertRaisesRegex(ValueError, "forbidden training seeds"):
            self.build(forbid_seeds_from=[exclusion])

    def test_missing_metadata_and_oov_reconciliation(self):
        step = deepcopy(self.step)
        cat = catalog(self.tok)
        old_gid, new_gid = cat.size + 1, cat.ids["A"]
        for column in (step.card_gid, step.src_gid, step.tgt_gid):
            column[column == new_gid] = old_gid
        source = self.buffer("no_meta.pt", eot=[(step, 0.), (step, 1.)], oov={"A": old_gid})
        train, val, summary = self.build([source])
        self.assertEqual(train["seeds"].tolist(), [-1, -1])
        self.assertEqual(val["seeds"].tolist(), [5400000, 42])
        self.assertEqual(summary["oov_count"], 0)
        for key in ("card_gid", "src_gid", "tgt_gid"):
            np.testing.assert_array_equal(getattr(train["steps"][0], key), getattr(self.step, key))
        self.holdout = self.buffer("no_holdout_meta.pt")
        train, val, _ = self.build([source])
        self.assertEqual(val["seeds"].tolist(), [-2, -2])

    def test_mixed_corpus_and_training(self):
        no_meta = self.buffer("unknown.pt")
        raw = self.root / "raw.jsonl"
        allowed = [5401001, 5402000, 123, 124]
        excluded = [5400001, 42, 31, 7500000]
        raw.write_text("\n".join(json.dumps(dict(self.game, Seed=s, Winner=s % 3)) for s in allowed + excluded),
                       encoding="utf-8")
        exclusion = self.root / "exclude.jsonl"
        exclusion.write_text(json.dumps(dict(Seed=31)), encoding="utf-8")
        out = self.root / "corpus"
        summary = corpus.main(["--val-bufs", str(self.train), str(no_meta), "--val-buf-weights", "2", ".5",
            "--holdout-val-buf", str(self.holdout), "--extra-raw-jsonl", str(raw), "--forbid-seeds-from", str(exclusion),
            "--tokenizer", str(self.tokenizer), "--out-dir", str(out), "--encode-workers", "2"])
        train, val = (load_pt(out / f"{name}.pt") for name in ("train", "val"))
        self.assertEqual(summary["train_eots"], 9)
        self.assertEqual(summary["val_eots"], 2)
        self.assertEqual(summary["per_source_counts"], {str(self.train): 4, str(no_meta): 1, str(raw): 4})
        self.assertEqual(summary, json.loads((out / "summary.json").read_text()))
        self.assertEqual(train["seeds"].tolist(), [5401000, 5402999]*2 + [-1] + allowed)
        self.assertEqual(val["seeds"].tolist(), [5400000, 42])
        self.assertEqual(train["y"][-4:].tolist(), [.5 if s % 3 == 0 else float(s % 3 == 1) for s in allowed])
        self.assertEqual(val["turns"].tolist(), [2, 2])
        self.assertEqual(val["seats"].tolist(), [1, 1])
        for data in (train, val):
            self.assertEqual(set(data), {"steps", "y", "seeds", "turns", "seats", "dense128", "mask_mode",
                                         "max_events", "oov", "tokenizer_sha256", "encoding"})
            self.assertEqual(data["tokenizer_sha256"], sha256(self.tokenizer))
            self.assertEqual(data["mask_mode"], "legacy")
            self.assertEqual(data["max_events"], 128)
            self.assertEqual(data["oov"], {})
            torch.testing.assert_close(data["dense128"], torch.from_numpy(np.stack(
                [s.numeric["dense"][1][0] for s in data["steps"]])))
        repeated, _, _ = self.build([self.train, no_meta], val_buf_weights=[2., .5])
        torch.testing.assert_close(repeated["y"], train["y"][:5])

        init = self.root / "init.pt"
        model = gpu_server.V622Model(replace(tiny_model().config, max_events=128, **ENCODING))
        torch.save(dict(config=asdict(model.config), model=model.state_dict(), tokenizer_path=str(self.tokenizer)), init)
        for macro in (0, 16):
            run = self.root / f"run{macro}"
            flags = ["--init-ckpt", str(init), "--train-pt", str(out / "train.pt"),
                     "--val-pt", str(out / "val.pt"), "--out-dir", str(run), "--device", "cpu",
                     "--epochs", "1", "--batch-size", "4", "--train-scope", "value_head"]
            if macro:
                flags += ["--macro-skip-hidden", str(macro), "--macro-pretrain-epochs", "1"]
            train_eot_value.main(flags)
            loaded, _ = gpu_server.load_v62(run / "final.pt", None)
            self.assertEqual(loaded.config.macro_skip_hidden, macro)


class SoupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model = tiny_model(macro=16)
        tok = V62Tokenizer(cards={"A": [17], "B": [18]})
        self.init = self.root / "init.pt"
        self.base = dict(version=model.config.version, config=asdict(model.config),
                         model=model.state_dict(), tokenizer_path=json.dumps(dict(merges=[], cards=tok.card_tokens)))
        torch.save(self.base, self.init)
        self.paths = []
        for i, value in enumerate((1., 5., 9.)):
            checkpoint = deepcopy(self.base)
            checkpoint["vlab_meta"] = dict(epoch=i)
            for key, tensor in checkpoint["model"].items():
                if not key.startswith(FROZEN) and tensor.is_floating_point():
                    tensor.fill_(value)
            path = self.root / f"value{i}.pt"
            torch.save(checkpoint, path)
            self.paths.append(path)

    def test_weighted_soup_and_reload(self):
        out = self.root / "soup.pt"
        soup_value.main(["--ckpts", *map(str, self.paths), "--weights", "1", "2", "5", "--out", str(out),
                         "--init-ckpt", str(self.init)])
        data = load_pt(out)
        model, _ = gpu_server.load_v62(out, None)
        self.assertEqual(data["vlab_meta"]["weights"], [.125, .25, .625])
        self.assertEqual(data["config"], self.base["config"])
        for key, value in data["model"].items():
            expected = self.base["model"][key] if key.startswith(FROZEN) or not value.is_floating_point() else torch.full_like(value, 7.)
            self.assertTrue(torch.equal(expected, value), key)
            self.assertTrue(torch.equal(value, model.state_dict()[key]), key)
        uniform = soup_value.average(self.paths[:2])
        self.assertTrue(torch.equal(uniform["model"]["value_head.1.weight"], torch.full_like(
            uniform["model"]["value_head.1.weight"], 3.)))

    def test_reject_mismatches(self):
        bad = self.root / "bad.pt"
        for prefix in FROZEN:
            checkpoint = load_pt(self.paths[1])
            key = next(k for k in checkpoint["model"] if k.startswith(prefix))
            checkpoint["model"][key].add_(1)
            torch.save(checkpoint, bad)
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "frozen parameter mismatch"):
                soup_value.average([self.paths[0], bad], weights=[1., 0.])
            with self.assertRaisesRegex(ValueError, "frozen parameter mismatch"):
                soup_value.average(self.paths, init_ckpt=bad)
        checkpoint = load_pt(self.paths[1])
        checkpoint["config"]["n_heads"] = 2
        torch.save(checkpoint, bad)
        with self.assertRaisesRegex(ValueError, "config or parameter keys mismatch"):
            soup_value.average([self.paths[0], bad])
        checkpoint = load_pt(self.paths[1])
        checkpoint["model"]["value_head.1.weight"] = checkpoint["model"]["value_head.1.weight"][:1]
        torch.save(checkpoint, bad)
        with self.assertRaisesRegex(ValueError, "parameter shape"):
            soup_value.average([self.paths[0], bad])

    def test_fp64_accumulation_and_metadata(self):
        key = "value_head.1.weight"
        for i, value in enumerate((1e8, 1., -1e8)):
            checkpoint = load_pt(self.paths[i])
            checkpoint["config"]["metadata"] = dict(source=i)
            checkpoint["model"][key].fill_(value)
            torch.save(checkpoint, self.paths[i])
        result = soup_value.average(self.paths)
        self.assertEqual(result["config"], self.base["config"])
        torch.testing.assert_close(result["model"][key], torch.full_like(result["model"][key], 1/3))


if __name__ == "__main__":
    unittest.main()
