from copy import deepcopy
from pathlib import Path

import pytest

from exp.v62 import v7_manifest as manifest


def test_v71_frozen_slot(tmp_path, monkeypatch):
    baseline = deepcopy(manifest.V71_BASELINE)
    monkeypatch.setattr(manifest, "V71_BASELINE", baseline)
    monkeypatch.setenv("HEARTHPILOT_WORK_ROOT", str(tmp_path))
    files = {}
    for name, entry in baseline["checkpoints"].items():
        assert Path(entry["path"]).parts[:2] == ("checkpoints", "v7.1")
        path = tmp_path / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        entry["sha256"] = manifest.sha256_file(path)
        files[name] = path
    ckpt, opts = manifest.frozen_v71_slot(1)
    assert len(files) == 3 and ckpt == files["v62_cardid_val"]
    assert opts["v62_policy_ensemble1"] == opts["v62_value_ensemble1"] == str(ckpt)
    assert opts["v62_value_mask_modes1"] == "legacy" and not baseline["eot_only_value"]
    assert opts["v62_aux_autonet_ckpt1"] == str(files["autonet_v4_val"])
    assert opts["v62_aux_autonet_policy_ckpt1"] == str(files["autonet_v4_pol"])
    assert opts["v62_aux_autonet_policy_alpha1"] == .85 and opts["v62_aux_autonet_alpha1"] == .55
    assert opts["v62_aux_autonet_turn01"] and opts["v62_aux_autonet_turn0_alpha1"] == 1.
    assert opts["policy_logit_scale1"] == 0.
    files["autonet_v4_pol"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        manifest.frozen_v71_slot()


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
