from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from exp.v62 import gpu_server
from exp.v62.encoder_v2 import collate_steps_v2
from exp.v62.tokenizer import V62Tokenizer
from . import build_eot_corpus as corpus, collect_multiworld_train as collector, train_eot_value as train
from .common import FROZEN, TOKENIZER, load_pt
from .test_value_lab import fixture, tiny_model


def make_tokenizer(root, cards):
    path = root / "tokenizer.json"
    path.write_text(json.dumps(dict(merges=[], cards={c: [17+i] for i, c in enumerate(cards) if i})), encoding="utf-8")
    return path


class RawCorpusTests(unittest.TestCase):
    def test_direct_training_and_val_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards, _, game, _ = fixture()
            tokenizer = make_tokenizer(root, cards)
            source = root / "games.jsonl"
            source.write_text("\n".join(json.dumps(dict(game, Seed=s, Winner=s % 3))
                                        for s in (*range(1, 8), 5400000)), encoding="utf-8")
            fit, val, summary = corpus.load_raw_corpus([source], tokenizer, "keep_curr_turn",
                                                        val_frac=.5, max_events=8, workers=1)
            self.assertEqual(set(root.iterdir()), {tokenizer, source})
            self.assertEqual(summary["train_eots"] + summary["val_eots"], 7)
            self.assertFalse(set(fit["seeds"].tolist()) & set(val["seeds"].tolist()))
            self.assertNotIn(5400000, [*fit["seeds"].tolist(), *val["seeds"].tolist()])
            val_only = root / "val-only"
            corpus.main(["--inputs", str(source), "--tokenizer", str(tokenizer), "--mask-mode", "keep_curr_turn",
                         "--out-dir", str(val_only), "--val-frac", ".5", "--max-events", "8", "--workers", "1", "--save-val-only"])
            self.assertEqual({p.name for p in val_only.iterdir()}, {"val.pt", "summary.json"})
            torch.testing.assert_close(load_pt(val_only / "val.pt")["dense128"], val["dense128"])

            init = gpu_server.V622Model(replace(tiny_model().config, **corpus.ENCODING))
            checkpoint, out, saved_val = root / "init.pt", root / "run", root / "validation.pt"
            torch.save(dict(model=init.state_dict(), config=asdict(init.config)), checkpoint)
            flags = ["--init-ckpt", str(checkpoint), "--tokenizer", str(tokenizer), "--raw-inputs", str(source),
                     "--val-frac", ".5", "--encode-workers", "1", "--save-val-pt", str(saved_val),
                     "--out-dir", str(out), "--device", "cpu", "--train-scope", "value_head", "--epochs", "1",
                     "--macro-skip-hidden", "16", "--macro-pretrain-epochs", "1", "--macro-pretrain-lr", ".003",
                     "--macro-pretrain-min-lr", ".0003", "--save-best-only", "--batch-size", "4"]
            with patch.object(torch.optim, "AdamW", wraps=torch.optim.AdamW) as adam:
                result = train.main(flags)
            self.assertEqual(adam.call_args_list[0].kwargs["lr"], .003)
            self.assertEqual(adam.call_args_list[1].kwargs["lr"], 1e-5)
            self.assertEqual([p.name for p in out.glob("*.pt")], ["best.pt"])
            trained, _ = gpu_server.load_v62(out / "best.pt", tokenizer)
            for k, v in init.state_dict().items():
                if k.startswith(FROZEN):
                    self.assertTrue(torch.equal(v, trained.state_dict()[k]), k)
            self.assertEqual(result["mask_mode"], "keep_curr_turn")
            self.assertEqual(result["corpus_summary"]["val_eots"], len(val["steps"]))
            self.assertEqual(load_pt(out / "best.pt")["vlab_meta"]["macro_pretrain_lr"], .003)
            torch.testing.assert_close(load_pt(saved_val)["seeds"], val["seeds"])


class PackTests(unittest.TestCase):
    def test_nested_worlds_masking_and_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cards, _, game, sample = fixture()
            tokenizer = make_tokenizer(root, cards)
            row = dict(PairId="b", Seed=8000000, Seat=1, Turn=2, Stratum="top2",
                       EotStateA=sample["State"], EotStateB=sample["State"],
                       EotEventsA=game["EventsSeat1"], EotEventsB=game["EventsSeat1"],
                       Replicates=[dict(W=i, OwnWinA=float(i % 4 == 0), OwnWinB=.5 if i % 2 else 0.,
                                        ErrorA=None, ErrorB=None) for i in range(16)])
            source = root / "pairs.jsonl.gz"
            with gzip.open(source, "wt", encoding="utf-8") as f:
                f.write(json.dumps(row)+"\n"+json.dumps(dict(row, PairId="a", Seed=8000001))+"\n")
            base = ["pack", "--inputs", str(source), "--tokenizer", str(tokenizer),
                    "--max-pairs", "1", "--sort-by-pair-id", "--weight-mode", "valid_worlds"]
            results = {}
            for mode in ("legacy", "keep_curr_turn"):
                for n in (1, 4, 16):
                    out = root / f"{mode}{n}.pt"
                    collector.main(base + ["--out-pt", str(out), "--mask-mode", mode, "--max-worlds", str(n)])
                    packed = load_pt(out)
                    self.assertEqual(packed["pair_ids"], ["a"])
                    self.assertEqual(packed["n_worlds"].item(), n)
                    self.assertEqual(packed["weights"].item(), n)
                    self.assertEqual(packed["p_a"].item(), 1. if n == 1 else .25)
                    self.assertEqual(packed["p_b"].item(), 0. if n == 1 else .25)
                    results[mode] = packed
            tok = V62Tokenizer.load(tokenizer)
            a, b = (collate_steps_v2(results[m]["steps_a"], tok) for m in ("legacy", "keep_curr_turn"))
            self.assertFalse(torch.equal(a["dense"], b["dense"]))
            self.assertEqual(b["dense"][0, 76], 0)
            forbidden = root / "forbidden.pt"
            torch.save(dict(seeds=[8000001]), forbidden)
            with self.assertRaisesRegex(ValueError, "Forbidden seed"):
                collector.main(base + ["--out-pt", str(root / "bad.pt"), "--forbid-seeds-from", str(forbidden)])
            with self.assertRaisesRegex(ValueError, "Forbidden seed"):
                collector.main(base + ["--out-pt", str(root / "bad.pt"), "--forbid-seed-ranges", "8000000:8000000"])
            broken = dict(row, Replicates=[dict(w, ErrorB="failed") if w["W"] == 0 else w for w in row["Replicates"]])
            self.assertEqual(collector.world_labels(broken, 4), (0., 1/3, 3))


class LiveTests(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available() or not all(p.is_file() for p in (collector.ENGINE, collector.DOTNET, collector.DEFAULT_R1_CKPT)):
            self.skipTest("CUDA, isolated engine build and frozen R1 checkpoint required")

    def test_cuda_aa_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            try:
                summary = collector.main(["collect", "--out-dir", str(root), "--seeds", "2", "--workers", "2",
                                          "--replicates", "4", "--aa-check", "--max-pairs", "4"])
            except Exception:
                for log in root.glob("*.log"):
                    print(f"{log.name}:\n{log.read_text(encoding='utf-8', errors='replace')[-12000:]}")
                raise
            self.assertGreaterEqual(summary["pairs"], 2)
            self.assertLessEqual(summary["pairs"], 4)
            self.assertEqual(summary["replicate_errors"], 0)
            self.assertEqual(summary["aa_mismatches"], 0)
            rows = list(collector.read_rows([Path(summary["output"])]))
            self.assertEqual(len(rows), summary["pairs"])
            for row in rows:
                self.assertEqual(row["PathA"], row["PathB"])
                self.assertEqual(row["EotHashA"], row["EotHashB"])
                self.assertEqual(row["ValidWorlds"], 4)
                self.assertEqual(row["DeltaWin"], 0.)
                self.assertFalse(row["AaMismatch"])
                self.assertEqual(row["EotStateA"], row["EotStateB"])
                self.assertEqual(row["EotEventsA"], row["EotEventsB"])
                for world in row["Replicates"]:
                    self.assertIsNone(world["ErrorA"])
                    self.assertIsNone(world["ErrorB"])
                    self.assertFalse(world["AaMismatch"])

    def test_cuda_distinct_pairs_and_pack(self):
        if not TOKENIZER.is_file():
            self.skipTest("Frozen R1 tokenizer required")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            try:
                summary = collector.main(["collect", "--out-dir", str(root), "--seeds", "2", "--workers", "2",
                                          "--replicates", "4", "--max-pairs", "2", "--pair-policy", "macro_close"])
            except Exception:
                for log in root.glob("*.log"):
                    print(f"{log.name}:\n{log.read_text(encoding='utf-8', errors='replace')[-12000:]}")
                raise
            self.assertEqual(summary["pairs"], 2)
            self.assertEqual(summary["replicate_errors"], 0)
            rows = list(collector.read_rows([Path(summary["output"])]))
            for row in rows:
                self.assertNotEqual(row["PathA"], row["PathB"])
                self.assertNotEqual(row["EotHashA"], row["EotHashB"])
                self.assertEqual(row["Stratum"], "macro_close")
            out = root / "packed.pt"
            collector.main(["pack", "--inputs", summary["output"], "--out-pt", str(out), "--max-worlds", "4"])
            data = load_pt(out)
            torch.testing.assert_close(data["p_a"], torch.tensor([r["MeanWinA"] for r in rows]))
            torch.testing.assert_close(data["p_b"], torch.tensor([r["MeanWinB"] for r in rows]))
            self.assertEqual(data["n_worlds"].tolist(), [4, 4])


if __name__ == "__main__":
    unittest.main()
