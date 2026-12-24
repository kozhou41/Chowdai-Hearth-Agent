"""A0 inputs are real, pre-masked v3 states. No simulator or training path."""
from pathlib import Path
import struct
import sys

import numpy as np

EXP = Path(__file__).resolve().parents[1]
GOAL = EXP / "runs/delusional-100x-scaling/goal2"
sys.path.insert(0, str(EXP))

from autostone_fast_inference import prepare_policy_rows
from autostone_shard_loader import Shard
from train_autostone import (encode_state, eot_mask_tag_ids, mask_eot_dead_features_row,
                             state_fields, strip_global_dead_tags_row)

POLICY, VALUE, DELTA = 1, 2, 3
BATCH = 512
POLICY_ROWS = 24 * BATCH


def encode(sample, vocab, cfg, *, policy=False):
    row = encode_state(sample, vocab, actions=policy, config=cfg)
    for key, (dtype, tail) in state_fields(cfg, False).items():
        if key in row:
            row[key] = np.asarray(row[key], dtype=dtype).reshape(-1, *tail)
    return row


def policy_batches(vocab, cfg):
    with Shard(EXP / "runs/leap6/rollout256.bin", privileged=False) as shard:
        # The shard loader checks seed bounds. Skip unsupported action widths
        # before sampling, never truncate a real action list.
        counts = shard.tables["Steps"]["Actions"][:, 1]
        eligible = np.flatnonzero((counts > 0) & (counts <= 64))
        print(f"rollout: {len(eligible)}/{len(counts)} graph-eligible steps, "
              f"seeds {shard.seed_min}..{shard.seed_max}", flush=True)
        if len(eligible) < POLICY_ROWS:
            raise ValueError("insufficient rollout data")
        indices = np.random.default_rng(6_900_000).permutation(eligible)[:POLICY_ROWS]
        rows = [encode(shard._row("Steps", int(i), mapped=True), vocab, cfg, policy=True)
                for i in indices]
    global_ids, _ = eot_mask_tag_ids(vocab, cfg)
    rows = prepare_policy_rows(rows, cfg, global_ids)
    return [rows[i:i + BATCH] for i in range(0, len(rows), BATCH)]


def delta_batches(vocab, cfg):
    global_ids, eot_ids = eot_mask_tag_ids(vocab, cfg)
    roots, endpoints = [], []
    with Shard(GOAL / "val_fair_part00.bin", privileged=False) as shard:
        if len(shard) < 64 or not cfg.use_delta_head or cfg.delta_arch != 2:
            raise ValueError("need 64+ fair roots and delta_arch=2")
        for i in range(len(shard)):
            sample = shard.training_record(i)
            root = encode({"State": sample["RootState"]}, vocab, cfg)
            root = strip_global_dead_tags_row(root, global_ids, version=cfg.eot_mask_version)
            for candidate in sample["Candidates"]:
                eot = encode({"State": candidate["EndpointState"]}, vocab, cfg)
                if cfg.mask_eot_dead_features:
                    eot = mask_eot_dead_features_row(
                        eot, vocab.get("TAG_406", 0), version=cfg.eot_mask_version,
                        strip_ids=eot_ids, global_strip_ids=global_ids)
                roots.append(root)
                endpoints.append(eot)
        print(f"delta: {len(shard)} fair roots, {len(endpoints)} endpoint pairs, "
              f"seeds {shard.seed_min}..{shard.seed_max}", flush=True)
    return [roots[i:i + BATCH] + endpoints[i:i + BATCH] for i in range(0, len(roots), BATCH)]


def write_fixture(path, op, batches, cfg):
    """HPB1: op, batch count, then (logical rows, payload bytes, payload).

    Row = four u32 lengths, dense, unpadded state_fields in iteration order.
    Delta stores N roots followed by N endpoints in each batch.
    """
    keys = ["dense", *(k for k in state_fields(cfg, False)
                       if op == POLICY or not k.startswith("act_"))]
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"HPB1", op, len(batches)))
        for batch in batches:
            payload = bytearray()
            for row in batch:
                widths = (len(row["deck"]), len(row["played"]), len(row["tok_ids"]),
                          len(row["act_info"]) if op == POLICY else 0)
                if max(widths) > 64:
                    raise ValueError(f"state exceeds A0 bounds: {widths}")
                payload.extend(struct.pack("<4I", *widths))
                for key in keys:
                    payload.extend(row[key].tobytes())
            n = len(batch) // 2 if op == DELTA else len(batch)
            out.write(struct.pack("<II", n, len(payload)))
            out.write(payload)
