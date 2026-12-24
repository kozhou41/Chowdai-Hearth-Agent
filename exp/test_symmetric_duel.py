"""Regression tests for paired and deck-swapped AutoStone duels."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Lock, Thread
from types import SimpleNamespace
import unittest

from eval_autostone import EXP, print_summary, read_results, summarize


def crossed_rows(*outcomes):
    # Physical winners for seats 1 and 2, first with the original decks, then swapped.
    slots = ((1, 0), (2, 0), (1, 1), (2, 1))
    return {(seed, seat, swap): dict(Seed=seed, Seat=seat, DeckSwap=swap, Winner=winner)
            for seed, winners in enumerate(outcomes)
            for (seat, swap), winner in zip(slots, winners, strict=True) if winner is not None}


class DuelSummaryTest(unittest.TestCase):
    def test_read_results(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "games.jsonl")

            def read(*rows):
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                return read_results(path)

            legacy = dict(Seed=0, Seat=1, Winner=2)
            null = dict(Seed=0, Seat=2, Winner=1, DeckSwap=None)
            self.assertEqual(read(legacy, null), {(0, 1): legacy, (0, 2): null})
            crossed = crossed_rows((1, 2, 2, 1))
            self.assertEqual(read(*crossed.values()), crossed)
            first = crossed[0, 1, 0]
            for mixed in ((legacy, first), (first, legacy), (null, first), (first, null)):
                with self.assertRaisesRegex(ValueError, "DeckSwap"):
                    read(*mixed)
            for swap in (-1, 2, "1", 0.0, True, False):
                with self.assertRaisesRegex(ValueError, "DeckSwap"):
                    read(dict(legacy, DeckSwap=swap))
            for row in (legacy, first):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    read(row, row)

    def test_legacy_pairs(self):
        rows = {(seed, seat): dict(Seed=seed, Seat=seat, Winner=winner)
                for seed, winners in enumerate(((1, 2), (1, 1), (2, 1)))
                for seat, winner in enumerate(winners, 1)}
        stats = summarize(rows, baseline=rows)
        self.assertEqual(stats["paired_seeds"], 3)
        self.assertEqual((stats["both_win"], stats["split"], stats["both_lose"]), (1, 1, 1))
        self.assertEqual((stats["S1"]["wins"], stats["S2"]["wins"]), (2, 1))
        self.assertEqual(stats["mean_seed_wr"], 0.5)
        self.assertEqual(stats["baseline"]["mcnemar_p"], 1.0)
        self.assertNotIn("swap_decks", stats)

    def test_deck_bias_cancels(self):
        stats = summarize(crossed_rows((1, 2, 2, 1)))
        self.assertEqual(stats["swap_decks"], 1)
        self.assertEqual((stats["D0"]["winrate"], stats["D1"]["winrate"]), (1.0, 0.0))
        self.assertEqual((stats["winrate"], stats["mean_seed_wr"]), (0.5, 0.5))
        self.assertEqual((stats["mirror_pairs"], stats["sweeps0"], stats["sweeps1"]), (2, 0, 0))
        self.assertEqual(stats["seed_ties"], 1)
        self.assertEqual((stats["mirror_mcnemar_p"], stats["seed_sign_p"]), (1.0, 1.0))
        with redirect_stdout(StringIO()) as output:
            print_summary(stats)
        lines = output.getvalue().splitlines()
        self.assertTrue(lines[-3].startswith("Swap 0"))
        self.assertTrue(lines[-2].startswith("Swap 1"))
        self.assertEqual(json.loads(lines[-1]), stats)

    def test_mirror_sweeps_and_seed_signs(self):
        # The last seed gives one sweep to each model on opposite deals.
        stats = summarize(crossed_rows((1, 2, 1, 2), (1, 2, 1, 2), (1, 2, 1, 1),
                                       (1, 2, 1, 1), (2, 1, 2, 1), (1, 1, 2, 2)))
        self.assertEqual(stats["paired_seeds"], 6)
        self.assertAlmostEqual(stats["mean_seed_wr"], 2 / 3)
        self.assertEqual((stats["mirror_pairs"], stats["sweeps0"], stats["sweeps1"]), (12, 7, 3))
        self.assertEqual(stats["mirror_mcnemar_p"], 2 * (1 + 10 + 45 + 120) / 2**10)
        self.assertEqual((stats["seed_wins0"], stats["seed_wins1"], stats["seed_ties"]), (4, 1, 1))
        self.assertEqual(stats["seed_sign_p"], 2 * (1 + 5) / 2**5)

    def test_partial_seeds_and_draws(self):
        # The failed and missing games each invalidate one mirror pair and one seed.
        partial = ((1, 2, -1, 2), (None, 1, 2, 0))
        stats = summarize(crossed_rows(*partial))
        self.assertEqual((stats["games"], stats["valid"], stats["errors"]), (7, 6, 1))
        self.assertEqual((stats["mirror_pairs"], stats["sweeps0"], stats["sweeps1"]), (2, 1, 1))
        self.assertEqual(stats["paired_seeds"], 0)
        self.assertIsNone(stats["mean_seed_wr"])
        self.assertEqual(stats["seed_wr_ci95"], [None, None])
        stats = summarize(crossed_rows(*partial, (1, 0, 0, 0)))
        self.assertEqual((stats["paired_seeds"], stats["seed_wins0"], stats["draws"]), (1, 1, 4))
        self.assertEqual(stats["mean_seed_wr"], 0.25)
        self.assertEqual((stats["mirror_pairs"], stats["sweeps0"], stats["sweeps1"]), (4, 1, 1))


class DuelWorkerTest(unittest.TestCase):
    def setUp(self):
        self.worker = EXP / "bin/Release/net10.0/Experiment.dll"
        self.dotnet = Path.home() / ".dotnet" / ("dotnet.exe" if os.name == "nt" else "dotnet")
        if not self.worker.is_file() or not self.dotnet.is_file():
            self.skipTest("Build Experiment.csproj in Release with the .NET 10 SDK to run worker tests.")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name, "games.jsonl")

    def invoke(self, command, *args):
        return subprocess.run([self.dotnet, self.worker, command, "seeds=1", f"out={self.out}", *args],
                              cwd=EXP.parent, capture_output=True, encoding="utf-8", timeout=60)

    def test_rejects_asymmetric_options(self):
        for args in (("autostone-duel", "primary_decks=防战"),
                     ("autostone-duel", "primary_deck=防战"),
                     ("autostone-hp-probe-mine",)):
            with self.subTest(args=args):
                result = self.invoke(*args, "swap_decks=1")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ArgumentException", result.stderr)
                self.assertIn("swap_decks", result.stderr)

    def test_exact_deal_mirrors(self):
        from autostone_gpu_server import AutoServer
        from train_autostone import AutoConfig

        # Use the real wire protocol with constant values and a preference for attacking face.
        def submit(slot, opcode, rows):
            if opcode == 2:
                return [0.0] * len(rows)
            return [(0.0, row["act_flags"][:, 2]) for row in rows]

        worker = SimpleNamespace(lock=Lock(), slots={0: (None, {}, AutoConfig(), 0)},
                                 policy_cache=False, submit=submit)
        server = AutoServer(("127.0.0.1", 0), worker)
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        model = f"gpu:127.0.0.1:{server.server_address[1]}/0"
        seed = 6860000

        def duel(swap):
            result = self.invoke("autostone-duel", f"first={seed}", f"model={model}", f"opp_model={model}",
                                 f"swap_decks={swap}", "workers=4", "deterministic_search=1", "mull_draws=1",
                                 "rollout_k=2", "gumbel_scale=1", "lethal_ms=0", "lethal_k=0")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads(result.stdout)
            rows = read_results(self.out)
            self.assertEqual((summary["games"], summary["valid"], summary["errors"], summary["swap_decks"]),
                             (len(rows), len(rows), 0, swap))
            return rows

        legacy = duel(0)
        self.assertEqual(set(legacy), {(seed, 1), (seed, 2)})
        for row in legacy.values():
            self.assertNotIn("DeckSwap", row)
        crossed = duel(1)
        self.assertEqual(len(crossed), 4)
        for seat in (1, 2):
            game, mirror = crossed[seed, seat, 0], crossed[seed, 3 - seat, 1]
            decks = game["Primary"], game["Opponent"]
            self.assertNotEqual(*decks)
            self.assertEqual(decks, (legacy[seed, seat]["Primary"], legacy[seed, seat]["Opponent"]))
            self.assertEqual(decks, (mirror["Opponent"], mirror["Primary"]))
            self.assertEqual((game["Winner"], game["Turns"]), (mirror["Winner"], mirror["Turns"]))


if __name__ == "__main__":
    unittest.main()
