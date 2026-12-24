import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import compare_evals as c
else:
    import compare_evals as c


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = [dict(Seed=s, Seat=i, Swap=j, Primary="爆牌贼" if j else "A",
                          Opponent="A" if j else "爆牌贼", Winner=0)
                     for s in (7, 8) for i in (1, 2) for j in (0, 1)]

    def arm(self, name="a", errors=0, shard_errors=0):
        path = self.root / name
        (path / "shards").mkdir(parents=True, exist_ok=True)
        summary = dict(first=7, seeds=2, stats=dict(errors=errors, games=len(self.rows)))
        (path / "summary.json").write_text(json.dumps(summary), encoding="utf8")
        for swap in (0, 1):
            rows = [r for r in self.rows if r["Swap"] == swap]
            shard = dict(rows=rows, rollout_summary=dict(errors=shard_errors, games=len(rows)))
            (path / "shards" / f"7_s{swap}.json").write_text(json.dumps(shard), encoding="utf8")
        return path

    def test_cli_and_attribution(self):
        a = self.arm()
        self.rows[1]["Winner"] = 1
        self.rows[3]["Winner"] = 2
        self.rows[4]["Winner"] = 2
        b = self.arm("b")
        out = self.root / "report.json"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            args = ["--arm", f"基准={a}", "--arm", f"B={b}", "--json-out", str(out)]
            c.main(args)
            data = json.loads(out.read_bytes())
            self.assertIn("基准", stdout.getvalue())
            self.assertEqual(data["ref"], "基准")
            self.assertEqual(data["arms"]["基准"]["overall"]["mean"], .5)
            self.assertEqual(data["arms"]["B"]["control5"]["mean"], .75)
            d = data["paired"]["B"]
            self.assertEqual(d["other13"]["mean"], -.125)
            self.assertEqual(d["seat1"]["mean"], 0)
            self.assertEqual(d["seat2"]["mean"], .125)
            self.assertEqual(d["overall"]["mean"], .0625)
            self.assertEqual(d["overall"]["se"], .1875)
            self.assertEqual(d["changes"]["games"], dict(improved=2, worsened=1, unchanged=5))
            self.assertEqual(d["changes"]["seeds"], dict(improved=1, worsened=1, unchanged=0))
            c.main(args + ["--ref", "B"])
            self.assertEqual(json.loads(out.read_bytes())["paired"]["基准"]["overall"]["mean"], -.0625)

    def test_primary_and_opponent_groups(self):
        report = c.summarize({
            (7, 1, 0): ("爆牌贼", "A", 1.),
            (7, 1, 1): ("A", "爆牌贼", 0.),
            (7, 2, 0): ("脏牧", "B", .5),
        })
        for group, count, mean in (("control5", 2, .75), ("other13", 1, 0.),
                                   ("opp_control5", 1, 0.), ("opp_other13", 2, .75)):
            with self.subTest(group=group):
                self.assertEqual(report[group]["games"], count)
                self.assertEqual(report[group]["mean"], mean)

    def test_ratio(self):
        self.assertEqual(c.CONTROL5, set("爆牌贼 脏牧 恩佐斯贼 兆示鲜血K 控制鲜血K".split()))
        r = c.estimate([(1, 1), (0, 3), (0, 0)])
        self.assertEqual(r["mean"], .25)
        self.assertAlmostEqual(r["se"], math.sqrt(1.5 * 2 * .75**2) / 4)
        self.assertAlmostEqual(r["ci95"][1], .25 + 4.30265273 * r["se"])
        self.assertIsNone(c.estimate([(0, 0)])["mean"])
        self.assertIsNone(c.estimate([(1, 1)])["se"])

    def test_student(self):
        for backend in (c.t, None):
            with patch.object(c, "t", backend):
                c.critical.cache_clear()
                for df, q in [(1, 12.70620474), (2, 4.30265273), (9, 2.26215716), (100, 1.98397152)]:
                    self.assertAlmostEqual(c.critical(df), q)
                    self.assertAlmostEqual(c.pvalue(-q, df), .05)
        c.critical.cache_clear()

    def test_errors(self):
        for errors in [(1, 0), (0, 1)]:
            path = self.arm("a", *errors)
            with self.assertRaisesRegex(ValueError, "errors"):
                c.load_arm(path)
            self.assertEqual(len(c.load_arm(path, True)), 8)
        path = self.arm()
        (path / "summary.json").unlink()
        with self.assertRaises(FileNotFoundError):
            c.load_arm(path)
        self.assertEqual(len(c.load_arm(path, True)), 8)

    def test_duplicate_and_incomplete(self):
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            c.load_arm(self.arm())
        self.rows = self.rows[:-2]
        for partial in (False, True):
            with self.assertRaisesRegex(ValueError, "four games"):
                c.load_arm(self.arm(), partial)

    def test_alignment(self):
        ref = c.load_arm(self.arm())
        for field in ("Primary", "Opponent"):
            with patch.dict(self.rows[1], {field: "different"}):
                with self.assertRaisesRegex(ValueError, "Primary/Opponent"):
                    c.summarize(c.load_arm(self.arm()), ref)
        for row in self.rows:
            row["Seed"] += 1
        with self.assertRaisesRegex(ValueError, "seed range"):
            c.load_arm(self.arm())
        with self.assertRaisesRegex(ValueError, "key mismatch"):
            c.summarize(c.load_arm(self.arm(), True), ref)


if __name__ == "__main__":
    unittest.main()
