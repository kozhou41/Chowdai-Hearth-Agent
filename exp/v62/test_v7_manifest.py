from copy import deepcopy
from pathlib import Path

import pytest

from exp.v62 import v7_manifest as manifest


def test_v7_paths_and_frozen_weights(tmp_path, monkeypatch):
    baseline = deepcopy(manifest.V7_BASELINE)
    root, repo = tmp_path / "work", tmp_path / "repo"
    monkeypatch.setenv("HEARTHPILOT_WORK_ROOT", str(root))
    monkeypatch.setattr(manifest, "REPO", repo)
    monkeypatch.setattr(manifest, "V7_BASELINE", baseline)
    placements = {}
    for name, entry in baseline["checkpoints"].items():
        rel = Path(entry["path"])
        assert not rel.is_absolute() and rel.parts[:2] == ("checkpoints", "v7")
        path = (repo if name == "policy_ss4" else root) / rel
        path.parent.mkdir(parents=True)
        path.write_bytes(name.encode())
        entry["sha256"] = manifest.sha256_file(path)
        placements[name] = path
    ckpt, options = manifest.frozen_v7_slot(1)
    assert ckpt == placements["base"]
    assert options["v62_policy_ensemble1"].split(",") == [
        str(placements[name]) for name in baseline["policy_ensemble"]]
    assert options["v62_policy_weights1"] == "0.45,0.35,0.2"
    assert options["v62_value_weights1"] == "0.4,0.3,0.3"
    assert options["v62_aux_autonet_turn01"] is True
    placements["aux_policy_bc"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        manifest.frozen_v7_slot(1)
