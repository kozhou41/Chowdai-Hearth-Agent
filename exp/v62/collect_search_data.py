"""Collect one self-search iteration without training. Reuse rollout_01 for encoding."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp.v62 import train_rl as rl

FIELDS = "rollout_k gumbel_m ev_top ev_worlds lethal_k lethal_ms".split()
TIERS = dict(gold=(16, 12, 6, 12, 64, 15), silver=(12, 8, 4, 4, 24, 10),
             fast=(8, 6, 4, 4, 16, 8))


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--start-seed", required=True, type=int)
    p.add_argument("--seeds", required=True, type=int)
    p.add_argument("--engine-dll", type=Path, default=Path("exp/bin/fasterstone-sparse-search-1218/Experiment.dll"))
    p.add_argument("--opp-ckpt", type=Path)
    p.add_argument("--legacy-opp-ckpt", type=Path, default=rl.LEGACY)
    for mode in ("legacy", "pool"):
        p.add_argument(f"--{mode}-mode", choices=("search", "pure"), default="search")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--budget-tier", choices=TIERS, default="gold")
    p.add_argument("--eot-mask", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-privileged", action=argparse.BooleanOptionalAction, default=False)
    for flag in ("keep-jsonl", "skip-rollout", "seed-check-only", "eval-matched"):
        p.add_argument("--" + flag, action="store_true")
    p.add_argument("--ev-max-per-root", type=int)
    p.add_argument("--ev-keep-policy-top", type=int, choices=(0, 1))
    p.add_argument("--ev-fresh-worlds", type=int, choices=(0, 1))
    temps = dict(rollout_temp=.5, mull_temp=.05, search_rollout_temp=.7)
    for key in temps:
        p.add_argument("--" + key.replace("_", "-"), type=float)
    defaults = dict(shard_seeds=25, self_frac=.65, legacy_frac=.15,
                    decks_file="standard-decks-legend18.json", primary_decks="all",
                    policy_logit_scale=0., td_weight=.5,
                    workers=12, local_servers=3, local_slots=6, server_max_batch=256,
                    server_coalesce_ms=3., encode_workers=8, val_step_frac=.25,
                    min_disk_gb=15., spread_gate=0., prior_temp=1.,
                    ev_prior_lambda=.002)
    for key, default in defaults.items():
        p.add_argument("--" + key.replace("_", "-"), type=type(default), default=default)
    p.add_argument("--max-events", type=int, default=None)
    for key in FIELDS:
        p.add_argument("--" + key.replace("_", "-"), type=int)
    a = p.parse_args(argv)
    for key, default in temps.items():
        if getattr(a, key) is None:
            setattr(a, key, 0.0 if a.eval_matched else default)
    if a.eval_matched:
        for key in ("ev_max_per_root", "ev_keep_policy_top", "ev_fresh_worlds"):
            if getattr(a, key) is None:
                setattr(a, key, 0)
    if a.ev_max_per_root is not None and a.ev_max_per_root < -1:
        p.error("--ev-max-per-root must be at least -1")
    for key, default in zip(FIELDS, TIERS[a.budget_tier]):
        if getattr(a, key) is None:
            setattr(a, key, default)
    if min(a.seeds, a.shard_seeds, a.workers, a.local_servers, a.local_slots, a.encode_workers) < 1:
        p.error("seed and worker counts must be positive")
    if not (0 <= a.self_frac <= 1 - a.legacy_frac <= 1 and
            0 <= a.val_step_frac <= 1 and 0 <= a.td_weight <= 1):
        p.error("invalid fraction")
    if a.max_events is not None and a.max_events < 1:
        p.error("--max-events must be positive")
    if a.rollout_k < 2 or min(a.gumbel_m, a.ev_worlds) < 1 or min(
            a.ev_top, a.lethal_k, a.lethal_ms, a.min_disk_gb) < 0:
        p.error("invalid search, event or disk budget")
    for key in ("ckpt", "out_dir", "engine_dll", "legacy_opp_ckpt"):
        setattr(a, key, getattr(a, key).resolve())
    a.opp_ckpt = (a.opp_ckpt or a.ckpt).resolve()
    return a


def rl_args(a):
    ns = argparse.Namespace(**vars(a))
    ns.init_ckpt = a.opp_ckpt
    ns.rollout_workers = a.workers
    ns.seeds_per_iter = a.seeds
    for key in FIELDS + ["spread_gate", "prior_temp", "ev_prior_lambda"]:
        setattr(ns, "search_" + key, getattr(a, key))
    vars(ns).update(rl.Q_DEFAULTS, seed=1215, group_k=1, self_decks="standard",
                    zero_search=False, search_exact_lethal=True, search_gumbel_scale=0.,
                    search_random_prob=0.,
                    search_ev_max_per_root=-1 if a.ev_max_per_root is None else a.ev_max_per_root,
                    search_ev_keep_policy_top=None if a.ev_keep_policy_top is None else bool(a.ev_keep_policy_top),
                    search_ev_fresh_worlds=None if a.ev_fresh_worlds is None else bool(a.ev_fresh_worlds),
                    rl_algo="self_search", adv_mode="gae", gae_decay="turn",
                    lam_turn=.95, critic_lam=-1., turn0_repeat=1)
    return ns


def shards(a):
    first = a.start_seed
    own, legacy = int(a.seeds * a.self_frac), int(a.seeds * a.legacy_frac)
    for kind, size in (("self", own), ("legacy", legacy), ("pool", a.seeds - own - legacy)):
        end = first + size
        for seed in range(first, end, a.shard_seeds):
            path = a.out_dir / "rollout_01" / f"{kind}-{seed}.jsonl"
            yield (path, kind), seed, min(a.shard_seeds, end - seed)
        first = end


def validate(a):
    games = 0
    for (path, _), first, count in shards(a):
        missing = {(s, seat) for s in range(first, first + count) for seat in (1, 2)}
        for game in rl.outcome_games(path):
            key = game["Seed"], game["Seat"]
            if key not in missing or game["Winner"] not in (0, 1, 2):
                raise ValueError(f"Invalid or duplicate game {key} in {path}")
            missing.remove(key)
            games += 1
        if len(missing) > max(2, int(.01 * 2 * count)):
            raise ValueError(f"Incomplete shard: {path}")
    return dict(games=games, errors=2 * a.seeds - games)


def oov(cat):
    return {c: gid for c, gid in cat.ids.items() if gid > cat.size}


class TrackingEncoder:
    def __init__(self, encoder):
        self.encoder = encoder
        self.raw = {}

    def encode_jsonl_step(self, game, step):
        encoded = self.encoder.encode_jsonl_step(game, step)
        if step.get("SearchVisits") is not None:
            self.raw[id(encoded)] = (game["Seed"], game["Seat"], game["Primary"],
                                     step["Seat"], step["Turn"], len(step["Actions"]),
                                     np.asarray(step["SearchVisits"], dtype=np.int16))
        return encoded


def init_worker(merges, cards, cfg, args):
    global encoder, settings
    settings = args
    encoder = rl.V622Encoder(rl.V62Tokenizer(merges, cards), cfg.n_card_tokens,
                             max_events=args.max_events if args.max_events is not None else getattr(cfg, "max_events", 64),
                             categorical=cfg.categorical,
                             canonical_hand_slot=cfg.canonical_hand_slot)


def encode(file):
    tracker = TrackingEncoder(encoder)
    rows, _, _ = rl._encode_shard(file, tracker, settings)
    meta, seen = [], set()
    for row in rows:
        if row.adv_vis is None:
            continue
        seed, game_seat, primary, seat, turn, n_legal, visits = tracker.raw.pop(id(row.step))
        key = seed, game_seat, seat, turn
        meta.append(dict(seed=seed, seat=seat, turn=turn,
                         is_turn_start=key not in seen, primary_deck=primary,
                         visits=visits, n_legal=n_legal, sum_visits=int(visits.sum()),
                         budget_tier=settings.budget_tier, kind=file[1]))
        seen.add(key)
    return rows, meta, oov(encoder.catalog)


def buffers(files, tok, cfg, ns):
    init = list(tok.ranks), tok.card_tokens, cfg, ns
    search, meta, values = [], [], dict(turn0=[], eot=[], step=[])
    with ExitStack() as stack:
        workers = min(ns.encode_workers, len(files))
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(workers, initializer=init_worker, initargs=init))
            results = pool.map(encode, files)
        else:
            init_worker(*init)
            results = map(encode, files)
        for rows, info, unknown in results:
            if unknown:
                rl._merge_oov(rows, unknown, tok)
            meta.extend(info)
            for r in rows:
                values[("step", "turn0", "eot")[r.row_kind]].append((r.step, r.target_v))
                if r.adv_vis is not None:
                    search.append((r.step, r.target_v, r.chosen, r.old_logp, r.adv, None,
                                   r.adv_target, r.adv_vis))
    if not search:
        raise ValueError("No search labels in rollouts")
    steps = values["step"]
    values["step"] = random.Random(ns.seed + 10001).sample(steps, int(len(steps) * ns.val_step_frac))
    unknown = oov(rl.catalog(tok))
    return dict(rows=search, meta=meta, oov=unknown), dict(**values, oov=unknown)


def check_disk(a):
    parent = a.out_dir
    while not parent.exists():
        if parent == parent.parent:
            raise FileNotFoundError(f"Output drive not found: {parent}")
        parent = parent.parent
    if shutil.disk_usage(parent).free < a.min_disk_gb * 2**30:
        raise OSError(f"Less than {a.min_disk_gb} GiB free at {parent}")


def run(a):
    if "rl-selfsearch-v3" in (part.casefold() for part in a.out_dir.parts):
        raise ValueError("Protected rl-selfsearch-v3 directory")
    if a.seed_check_only:
        stats = validate(a)
        print(json.dumps(stats))
        return stats
    check_disk(a)
    ns = rl_args(a)
    files = [file for file, _, _ in shards(a)]
    wall = 0.
    if a.skip_rollout:
        stats = validate(a)
    model, tok = rl.load_v62(a.ckpt, None)
    cfg = model.config
    del model
    if not a.skip_rollout:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        ns.policy_logit_scale = rl.effective_policy_logit_scale(cfg, a.policy_logit_scale)
        files, rollout = rl.collect_iteration(ns, 1, a.ckpt, [], a.device)
        wall = rollout["rollout_wall_s"]
        stats = validate(a)
    start = perf_counter()
    search, values = buffers(files, tok, cfg, ns)
    meta = search["meta"]
    n = len(meta)
    stats.update(rollout_wall_s=wall, encode_wall_s=perf_counter() - start,
                 include_privileged=a.include_privileged,
                 eval_matched=a.eval_matched, effective_learner_flags=rl.learner_flags(ns),
                 rollout_temp=a.rollout_temp, mull_temp=a.mull_temp, search_rollout_temp=a.search_rollout_temp,
                 games_per_hr=3600 * stats["games"] / wall if wall else 0.,
                 search_labels_per_hr=3600 * n / wall if wall else 0.,
                 avg_visits=sum(m["sum_visits"] for m in meta) / n,
                 boosted_frac=sum(m["sum_visits"] > a.rollout_k for m in meta) / n,
                 turn_start_frac=sum(m["is_turn_start"] for m in meta) / n,
                 budget_tier=a.budget_tier, search_q_rows=n, turn0_rows=len(values["turn0"]),
                 eot_rows=len(values["eot"]), oov_count=len(search["oov"]))
    check_disk(a)
    with TemporaryDirectory(dir=a.out_dir) as tmp:
        stage = Path(tmp)
        torch.save(search, stage / "search_buf.pt")
        check_disk(a)
        torch.save(values, stage / "val_buf.pt")
        (stage / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        for name in ("search_buf.pt", "val_buf.pt", "summary.json"):
            (stage / name).replace(a.out_dir / name)
    if not a.keep_jsonl:
        for path, _ in files:
            path.unlink()
    print(json.dumps(stats), flush=True)
    return stats


if __name__ == "__main__":
    run(arguments())
