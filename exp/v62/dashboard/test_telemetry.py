import ast
from contextlib import redirect_stderr, suppress
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock


# Isolate the logger from torch and the experiment modules.
source = Path(__file__).resolve().parents[1] / "train_rl.py"
tree = ast.parse(source.read_text(encoding="utf-8-sig"))
tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_StepLog"]
exec(compile(tree, str(source), "exec"))


class TelemetryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "steps_01.jsonl"

    def test_windows_and_early_finish(self):
        self.path.write_text("stale", encoding="utf-8")
        log = _StepLog(self.path, 12, time.perf_counter())
        self.assertEqual(self.path.read_bytes(), b"")
        loss = Mock()
        loss.item.side_effect = [20., 29.]
        for step in range(1, 8):
            log.record(step, loss, min(2 * step, 13), .001)
        log.record(7, loss, 13, .001, final=True)
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["step"], r["loss"]) for r in rows], [(5, 2.), (7, 3.)])
        for row in rows:
            self.assertEqual((row["total"], row["lr"]), (12, .001))
            self.assertGreaterEqual(row["elapsed_s"], 0)

    def test_exact_boundary_and_disabled(self):
        loss = Mock()
        loss.item.return_value = 10.
        log = _StepLog(self.path, 5, time.perf_counter())
        log.record(5, loss, 5, .01)
        log.record(5, loss, 5, .01, final=True)
        _StepLog(None, 5, 0).record(5, loss, 5, .01)
        loss.item.assert_called_once()
        self.assertEqual(len(self.path.read_bytes().splitlines()), 1)

    def test_io_failures_warn_once_each(self):
        with redirect_stderr(io.StringIO()) as errors:
            _StepLog(self.path.parent, 5, 0)
            log = _StepLog(self.path, 5, 0)
            self.path.unlink()
            self.path.mkdir()
            loss = Mock()
            loss.item.return_value = 10.
            log.record(5, loss, 5, .01)
            log.record(5, loss, 5, .01, final=True)
        self.assertEqual(errors.getvalue().count("Warning:"), 2)


if __name__ == "__main__":
    unittest.main()
