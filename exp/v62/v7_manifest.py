"""Portable paths for the immutable S8 checkpoint manifest."""

import hashlib
import json
import os
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
V7_BASELINE = json.loads(Path(__file__).with_name("v7_baseline.json").read_bytes())
V71_BASELINE = json.loads(Path(__file__).with_name("v71_baseline.json").read_bytes())


def resolve_v7_path(value, work_root=None):
    path = Path(value)
    if path.is_absolute():
        return path
    if work_root is None:
        work_root = Path(os.getenv("HEARTHPILOT_WORK_ROOT", "runs")).resolve()
    under_work = Path(work_root) / path
    return (under_work if under_work.exists() else REPO / path).resolve()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_v7_slot(slot=0):
    return _frozen_slot(V7_BASELINE, "v7", slot)


def frozen_v71_slot(slot=0):
    return _frozen_slot(V71_BASELINE, "v7.1", slot)


def _frozen_slot(baseline, version, slot):
    paths = {}
    for name, entry in baseline["checkpoints"].items():
        path = resolve_v7_path(entry["path"])
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Frozen {version} checkpoint SHA256 mismatch: {path}")
        paths[name] = path

    def members(key):
        return ",".join(str(paths[name]) for name in baseline[key])

    def csv(key):
        return ",".join(map(str, baseline[key]))

    options = dict(
        v62_policy_ensemble=members("policy_ensemble"), v62_policy_weights=csv("policy_weights_input"),
        v62_value_ensemble=members("value_ensemble"), v62_value_weights=csv("value_weights_input"),
        v62_value_mask_modes=csv("value_mask_modes"), v62_eot_mask_mode=baseline["eot_mask_mode"],
        v62_aux_autonet_ckpt=members("aux_autonet"), v62_aux_autonet_alpha=baseline["aux_autonet_alpha"],
        v62_aux_autonet_turn0=baseline["aux_autonet_turn0"],
        v62_aux_autonet_policy_ckpt=members("aux_autonet_policy"),
        v62_aux_autonet_policy_alpha=baseline["aux_autonet_policy_alpha"],
        policy_logit_scale=baseline["policy_logit_scale"],
    )
    if "aux_autonet_turn0_alpha" in baseline:
        options.update(v62_aux_autonet_turn0_alpha=baseline["aux_autonet_turn0_alpha"],
                       v62_aux_autonet_turn0_ckpt=members("aux_autonet"))
    return paths[baseline["ckpt"]], {f"{name}{slot}": value for name, value in options.items()}
