"""GPU regressions. Run python -B test_safety.py after verify_a0_parity.py."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

sys.dont_write_bytecode = True
from a0_fixtures import POLICY, write_fixture
from train_autostone import AutoConfig, state_fields

TARGET = Path(__file__).resolve().parent / "target"
MODEL = TARGET / "a0" / "r12a-mild"


class InferenceSafety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if __name__ != "__main__" and not (MODEL / "manifest.json").is_file():
            raise unittest.SkipTest("Run the A0 parity harness to build the GPU fixture")
        manifest = json.loads((MODEL / "manifest.json").read_text(encoding="utf-8"))
        cls.cfg = AutoConfig(**manifest["config"])

    def setUp(self):
        # Three actions point at different copies of the same entity.
        self.row = {k: np.zeros((3, *tail), dtype)
                    for k, (dtype, tail) in state_fields(self.cfg, False).items()}
        self.row["dense"] = np.zeros(self.cfg.dense_dim, np.float32)
        self.row["tok_ids"][:] = 1
        self.row["act_info"][:, 1] = (1, 2, 3)

    def infer(self, precision="fp16", *, error=None):
        with TemporaryDirectory(dir=TARGET) as tmp:
            fixture, output = Path(tmp) / "inputs.bin", Path(tmp) / "outputs.bin"
            write_fixture(fixture, POLICY, [[self.row]], self.cfg)
            env = os.environ.copy()
            env["PATH"] = str(Path(torch.__file__).parent / "lib") + os.pathsep + env["PATH"]
            result = subprocess.run(
                [TARGET / "release/a0_parity.exe", MODEL, fixture, output, precision],
                env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if error:
                self.assertNotEqual(result.returncode, 0)
                self.assertRegex(result.stderr, error)
                self.assertFalse(output.exists())
                return
            self.assertEqual(result.returncode, 0, result.stderr)
            values = np.fromfile(output, "<f4")
            self.assertEqual(values.size, 65)
            self.assertTrue(np.isneginf(values[4:]).all())
            scores = values[:4]
            self.assertTrue(np.isfinite(scores).all())
            return json.loads(result.stdout), scores

    def test_identical_entities_skip_retry(self):
        stats, scores = self.infer()
        self.assertEqual(stats["retries"], 0)
        np.testing.assert_array_equal(scores[1:], scores[1])

    def test_third_contender_requires_retry(self):
        # A masked component leaves all scores equal, but the features differ.
        self.row["tok_comp_roles"][2, 0] = 1
        stats, scores = self.infer()
        self.assertEqual((stats["retries"], stats["nonfinite"]), (1, 0))
        np.testing.assert_array_equal(scores[1:], scores[1])

    def test_nonfinite_fp16_replaced_by_fp32(self):
        self.row["act_flags"][:, 0] = 1e6  # Overflows the FP16 pol_act input.
        stats, actual = self.infer()
        self.assertEqual((stats["retries"], stats["nonfinite"]), (1, 1))
        _, reference = self.infer("fp32")
        np.testing.assert_allclose(actual, reference, atol=3e-5, rtol=1e-5)

    def test_nonfinite_fp32_is_an_error(self):
        self.row["dense"].fill(np.finfo(np.float32).max)
        self.infer(error="Nonfinite FP32 retry at row 0")

    def test_bad_embedding_index_rejected(self):
        self.row["tok_slot"][0] = 256
        self.infer(error="Invalid index: tok_slot")


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        MODEL = Path(sys.argv.pop(1))
    unittest.main()
