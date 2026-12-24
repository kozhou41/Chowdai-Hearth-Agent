from pathlib import Path
import tempfile
import unittest

import torch

from exp.v62 import soup


class SoupTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [str(Path(tmp.name) / name) for name in ("a.pt", "b.pt")]
        self.out = str(Path(tmp.name) / "out.pt")
        for i, path in enumerate(self.paths):
            model = dict(w=torch.tensor([1. + 4 * i], requires_grad=True), step=torch.tensor(i))
            torch.save(dict(model=model, config=dict(max_events=32), tokenizer_path=str(i),
                            version=i, rl_iter=i + 3), path)

    def test_uniform_cpu_save(self):
        soup.main(["--ckpts", *self.paths, "--out", self.out])
        saved = torch.load(self.out, weights_only=True)
        for tensor in saved["model"].values():
            self.assertEqual(tensor.device.type, "cpu")
            self.assertFalse(tensor.requires_grad)
        self.assertEqual(saved["model"]["w"].dtype, torch.float32)
        self.assertEqual(saved["model"]["w"].item(), 3.)
        self.assertEqual(saved["model"]["step"].item(), 0)
        self.assertEqual(saved["soup_meta"], dict(sources=self.paths, weights=[.5, .5]))
        self.assertEqual(saved["config"], dict(max_events=32))
        self.assertEqual((saved["tokenizer_path"], saved["version"], saved["rl_iter"]), ("0", 0, 4))

    def test_weighted(self):
        saved = soup.average(self.paths, [1, 3], expected_max_events=32)
        self.assertEqual(saved["model"]["w"].item(), 4.)
        self.assertEqual(saved["soup_meta"]["weights"], [.25, .75])

    def test_config_mismatch(self):
        second = torch.load(self.paths[1], weights_only=True)
        second["config"]["extra"] = True
        torch.save(second, self.paths[1])
        with self.assertRaisesRegex(ValueError, "config"):
            soup.average(self.paths)

    def test_max_events(self):
        with self.assertRaisesRegex(ValueError, "max_events"):
            soup.average(self.paths, expected_max_events=64)


if __name__ == "__main__":
    unittest.main()
