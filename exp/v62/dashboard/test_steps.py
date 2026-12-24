import json
import os
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import server
else:
    import server


class StepTests(unittest.TestCase):
    sample = dict(step=5, loss=0.12, total=20, lr=1e-5, elapsed_s=2)

    def test_bad_lines_and_uncommitted_tail(self):
        line = json.dumps(self.sample).encode()
        raw = b'bad\nnull\n{}\n' + line.replace(b'0.12', b'NaN') + b'\n'
        raw += line + b'\r\n' + line.replace(b'"step": 5', b'"step": 10')
        self.assertEqual(server.steps(raw), [self.sample])
        self.assertEqual(server.steps(raw + b'\n')[-1]["step"], 10)

    def test_live_round_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "ppo-new"
            run.mkdir()
            (run / "metrics.jsonl").write_bytes(b'{"rl_iter":1}\n')
            path = run / "steps_02.jsonl"
            path.write_bytes(b'{"step":')
            def snapshot():
                return server.collect(root, root / "cache")["runs"][0]
            before = snapshot()
            self.assertEqual([r["steps"] for r in before["rounds"]], [[], []])
            with path.open("ab") as stream:
                stream.write(json.dumps(self.sample).encode()[8:] + b'\n')
            stamp = before["updated"] + 10
            os.utime(path, (stamp, stamp))
            after = snapshot()
            self.assertEqual(after["updated"], stamp)
            self.assertEqual(after["rounds"][-1]["metrics"], {})
            self.assertEqual(after["rounds"][-1]["steps"], [self.sample])
