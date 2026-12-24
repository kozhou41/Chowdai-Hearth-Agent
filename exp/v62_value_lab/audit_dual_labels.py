"""Audit paired-world reliability and policy/value selection headroom."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .collect_multiworld_train import input_paths, read_rows, world_labels, world_outcomes
from .common import load_pt, write_json


def mean(x):
    return float(np.mean(x)) if len(x) else None


def ratio(n, d):
    return float(n / d) if d else None


def split_half(wa, wb):
    delta = np.where(np.isfinite(wa) & np.isfinite(wb), wa - wb, np.nan)
    half = delta.shape[1] // 2

    def row_mean(x):
        n = np.isfinite(x).sum(axis=1)
        return np.divide(np.nansum(x, axis=1), n, out=np.full(len(x), np.nan), where=n > 0)

    h1, h2, full = (row_mean(x) for x in (delta[:, :half], delta[:, half:], delta))
    valid = np.isfinite(h1) & np.isfinite(h2)
    h1, h2, full = h1[valid], h2[valid], full[valid]
    r = None
    if len(h1) >= 2 and np.std(h1) > 0 and np.std(h2) > 0:
        r = float(np.clip(np.corrcoef(h1, h2)[0, 1], -1, 1))
        if abs(r + 1) <= 4*np.finfo(float).eps:
            r = -1.0  # Avoid a spurious finite reliability at perfect anticorrelation.
    bins = {}
    for label, keep in ((">0", np.abs(full) > 0), *[(f">={t:g}", np.abs(full) >= t)
                            for t in (.125, .1875, .25, .375)]):
        s1, s2 = np.sign(h1[keep]), np.sign(h2[keep])
        decisive = (s1 != 0) & (s2 != 0)
        agree = s1 == s2
        bins[label] = dict(n=int(keep.sum()), fraction=ratio(keep.sum(), len(full)),
                           sign_agree_decisive=mean(agree[decisive]),
                           sign_agree_all=mean(np.where(decisive, agree, .5)),
                           mean_abs_delta_full=mean(np.abs(full[keep])))
    return dict(worlds=delta.shape[1], half=half, n=len(full), pearson_r=r,
                spearman_brown=2*r/(1+r) if r is not None and r > -1 else None, thresholds=bins)


def selection_metrics(data):
    pa, pb = data["p_a"], data["p_b"]
    delta = pa - pb
    weight = np.abs(delta)
    p0 = data["pol_logit_a"] >= data["pol_logit_b"]
    v0 = data["val_a"] >= data["val_b"]
    picked = [np.where(pick, pa, pb) for pick in (p0, v0)]
    result = dict(n=len(pa))
    for name, pick, win in zip(("p0", "v0"), (p0, v0), picked):
        result[f"{name}_weighted_pair_acc"] = ratio(weight[(pick == (delta > 0))].sum(), weight.sum())
        result[f"{name}_eu_vs_random_pp"] = mean(100*(win - (pa+pb)/2))
        result[f"{name}_headroom_pp"] = mean(100*(np.maximum(pa, pb) - win))
    result["p0_top1_in_pair_frac"] = mean((data["pol_top1_idx"] == data["idx_a"]) |
                                           (data["pol_top1_idx"] == data["idx_b"]))
    disagree = p0 != v0
    diff = (picked[1] - picked[0])[disagree]
    result.update(p0_v0_disagree_count=int(disagree.sum()), p0_v0_disagree_rate=mean(disagree),
                  v0_wins_frac=mean(diff > 0), p0_wins_frac=mean(diff < 0), tie_frac=mean(diff == 0),
                  mean_v0_minus_p0_pp=mean(100*diff))
    return result


def from_jsonl(inputs):
    fields = dict(strata="Stratum", div_step_idx="DivStepIndex", idx_a="ActionIdxA", idx_b="ActionIdxB",
                  val_a="ValA", val_b="ValB", pol_logit_a="PolicyLogitA", pol_logit_b="PolicyLogitB",
                  pol_top1_idx="PolicyTop1Idx")
    columns = {k: [] for k in fields}
    columns.update(p_a=[], p_b=[], n_worlds=[], div_valid=[], seats=[], turns=[], own_turns=[])
    worlds, width = [], 0
    for row in read_rows(input_paths(inputs)):
        pa, pb, n = world_labels(row, 0)
        valid = bool(row.get("DivValid"))
        for key, field in fields.items():
            columns[key].append(row[field] if valid or key == "strata" else -1)
        for k, v in (("p_a", pa), ("p_b", pb), ("n_worlds", n), ("div_valid", valid and n > 0)):
            columns[k].append(v)
        columns["seats"].append(row["Seat"])
        columns["turns"].append(row["Turn"])
        columns["own_turns"].append(row.get("OwnTurn", (int(row["Turn"]) + 1) // 2))
        worlds.append(world_outcomes(row, 0))
        width = max(width, max((w["W"] + 1 for w in row["Replicates"]), default=0))
    wa = np.full((len(worlds), width), np.nan, dtype=np.float32)
    wb = np.full_like(wa, np.nan)
    for i, row in enumerate(worlds):
        for w, (pa, pb) in row.items():
            wa[i, w], wb[i, w] = pa, pb
    return dict(columns, world_wins_a=wa, world_wins_b=wb)


def audit(data):
    keys = ("p_a", "p_b", "n_worlds", "strata", "div_step_idx", "idx_a", "idx_b", "val_a", "val_b",
            "pol_logit_a", "pol_logit_b", "pol_top1_idx")
    data = {**data, **{k: np.asarray(data[k]) for k in keys}}
    n = len(data["p_a"])
    valid = np.asarray(data.get("div_valid", np.ones(n, dtype=bool)), dtype=bool)
    pol = {k: data[k][valid] for k in keys}
    wa, wb = np.asarray(data["world_wins_a"]), np.asarray(data["world_wins_b"])
    seats = np.asarray(data["seats"]) if data.get("seats") is not None else None
    turns = np.asarray(data["turns"]) if data.get("turns") is not None else None
    own_turns = data.get("own_turns")
    if own_turns is None and turns is not None:
        own_turns = (turns + 1) // 2
    if own_turns is not None:
        own_turns = np.asarray(own_turns)
    early = own_turns <= 4 if own_turns is not None else np.zeros(n, dtype=bool)
    mid_late = own_turns >= 5 if own_turns is not None else np.zeros(n, dtype=bool)
    coverage = dict(seat_counts={str(s): int((seats == s).sum()) for s in (1, 2)} if seats is not None else None,
                    seat2_frac=mean(seats == 2) if seats is not None else None,
                    own_turn_hist={str(t): count for t, count in sorted(Counter(own_turns.tolist()).items())}
                    if own_turns is not None else {},
                    own_turn_1_4_frac=mean(early) if own_turns is not None else None,
                    own_turn_ge_5_frac=mean(mid_late) if own_turns is not None else None,
                    game_turn_ge_10_frac=mean(turns >= 10) if turns is not None else None)
    return dict(total_pairs=n, valid_divergence_pairs=int(valid.sum()),
                stratum_counts=dict(Counter(data["strata"].tolist())),
                valid_divergence_stratum_counts=dict(Counter(pol["strata"].tolist())),
                div_step_idx_0=int((pol["div_step_idx"] == 0).sum()),
                div_step_idx_ge_1=int((pol["div_step_idx"] >= 1).sum()),
                mean_valid_worlds=mean(data["n_worlds"]),
                split_half=split_half(wa, wb),
                sampling_coverage=coverage,
                split_half_by_phase=dict(early_own_turn_le_4=split_half(wa[early], wb[early]) if early.any() else None,
                                         mid_late_own_turn_ge_5=split_half(wa[mid_late], wb[mid_late]) if mid_late.any() else None),
                telemetry=selection_metrics(pol),
                by_stratum={str(s): selection_metrics({k: v[pol["strata"] == s] for k, v in pol.items()})
                            for s in sorted(set(pol["strata"]))})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", nargs="+")
    source.add_argument("--policy-pt", type=Path)
    p.add_argument("--out-json", type=Path)
    a = p.parse_args(argv)
    summary = audit(load_pt(a.policy_pt) if a.policy_pt else from_jsonl(a.inputs))
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out_json, summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return summary


if __name__ == "__main__":
    main()
