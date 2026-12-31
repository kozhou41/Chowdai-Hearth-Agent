"""Pure-policy PPO with same-seed GRPO or GAE for v6.2.2, v6.2.3, and v6.2.4."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, suppress
from copy import copy
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
from queue import Full, Queue
import random
import re
import shutil
import subprocess as sp
import sys
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exp.v62.encoder_v2 import V622Encoder, catalog, collate_steps_v2
from exp.v62.eval_live import PYTHON, DOTNET, EXP, GAP, LEGACY, OPP, control_rpc, save as save_json
from exp.v62.eval_live import DEFAULT_DECKS_FILE, DEFAULT_PRIMARY_DECKS, primary_filter, resolve_decks_file
from exp.v62.eval_live import ZERO_ENGINE, ZERO_FLAGS, verify_zero, PURE, SEARCH_R12, SEARCH_NO_LETHAL
from exp.v62 import goal60_eval, protected_seeds
from exp.v62.gpu_server import V622_VERSIONS, load_v62
from exp.v62.eot_mask import mask_v62_eot_jsonl
from exp.v62.model_v2 import V622Config, V622Model
from exp.v62.tokenizer import V62Tokenizer
from exp.v62.train_bc import auc, save, search_q_target

RULES_ENGINE = EXP / "bin/fasterstone-rules-1216/Experiment.dll"
END_TURN = 5
PURE_LEARNER = """search_mode=legacy rollout_k=1 two_layer=0 plan_reuse=0 ev_rerank_top=0
ev_rerank_rollout=0 reply_mode=none exact_lethal=0 lethal_k=0 lethal_ms=0 mull_draws=16
include_privileged=0 end_turn_completion=0 deterministic_search=0""".split()
PURE_OPP = """opp_search_mode=legacy opp_rollout_k=1 opp_two_layer=0 opp_plan_reuse=0
opp_ev_rerank_top=0 opp_ev_rerank_rollout=0 opp_reply_mode=none opp_exact_lethal=0
opp_lethal_k=0 opp_lethal_ms=0 opp_deterministic_search=0""".split()
K4_OPP = """opp_search_mode=gumbel opp_rollout_k=4 opp_gumbel_m=4 opp_q_agg=world2max
opp_q_norm=minmax opp_ev_rerank_top=0 opp_ev_rerank_rollout=0 opp_ev_worlds=0
opp_eot_eval=neural opp_exact_lethal=0 opp_lethal_k=0 opp_lethal_ms=0 opp_plan_reuse=1
opp_root_dedupe_pos=1 opp_anti_optimism=1 opp_ev_prior_lambda=0 opp_deterministic_search=1""".split()
V62_SEARCH_OPP = """opp_search_mode=gumbel opp_rollout_k=16 opp_gumbel_m=12 opp_q_agg=world2max
opp_q_norm=minmax opp_ev_rerank_top=6 opp_ev_rerank_rollout=1 opp_ev_worlds=12
opp_eot_eval=neural opp_exact_lethal=1 opp_lethal_k=64 opp_lethal_ms=15 opp_plan_reuse=1
opp_root_dedupe_pos=1 opp_anti_optimism=1 opp_ev_prior_lambda=0.002
opp_ev_max_per_root=0 opp_ev_keep_policy_top=0 opp_ev_fresh_worlds=0
opp_deterministic_search=1""".split()
LEGACY_MODES = {"pure": PURE_OPP, "k4": K4_OPP, "search": OPP}
ENV = {**os.environ, "DOTNET_gcServer": "0"}


Q_DEFAULTS = dict(q_actor_mode="expected", q_loss_weight=1.0, q_adv_scale=20.0, q_lr_scale=1.0,
                  q_td_lam=-1.0, q_td_weight=1.0, q_step_lam=0.5, q_step_weight=0.0,
                  q_cql_coef=0.0, q_cql_margin=0.02,
                  q_adv_mix=1.0, q_replay_window=1, q_replay_frac=0.35, q_warmup_iters=1)
PPO_ALGOS = ("ppo", "vqp")

SEARCH_DEFAULTS = dict(
    policy_logit_scale=1.0, eval_policy_logit_scale=0.0,
    search_lethal_k=64, search_lethal_ms=15, search_random_prob=0.0,
    search_rollout_k=1, search_gumbel_m=4, search_ev_top=4, search_ev_worlds=4,
    search_spread_gate=0.025, search_prior_temp=0.02, search_ev_prior_lambda=0.002,
    search_gumbel_scale=0.0, search_rollout_temp=0.0, search_unvis_margin=0.05,
    search_unvis_weight=50.0, search_fallback_weight=0.15,
    search_ce_weight=0.0, search_ce_scale=0.0, search_ref_kl_weight=0.0,
    search_kl_weight=0.0, search_kl_tau=0.015, search_mse_decay_tau=0.0)


RUN_DEFAULTS = dict(persistent_opt=False, const_lr=False, pre_update_kl_stop=False,
                    recompute_values=False, eval2x=False, prune_old_ckpts=False,
                    kl_decay_iters=0, pool_size=4, pool_every=2, v7_rollout_workers=0,
                    v7_opp_frac=0.0, v7_pure_frac=0.0, v7_opp_mode="k8", eval_opp_preset="legacy")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = dict(v7_opp_mode=("pure", "k4", "k8", "k12", "full"), eval_opp_preset=("legacy", "v7"))
    for key, default in RUN_DEFAULTS.items():
        option = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(option, action=argparse.BooleanOptionalAction, default=default)
        else:
            p.add_argument(option, type=type(default), default=default, choices=modes.get(key))
    p.add_argument("--init-ckpt", required=True, type=Path)
    p.add_argument("--rl-algo", choices=[*PPO_ALGOS, "dueling_q", "self_search"], default="ppo")
    for key, default in Q_DEFAULTS.items():
        choices = ("expected", "ppo_taken") if key == "q_actor_mode" else None
        p.add_argument("--" + key.replace("_", "-"), type=type(default), default=default, choices=choices)
    p.add_argument("--ppo-temp-scale", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--q-init-from-policy", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--q-dae-center", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--q-td-decay", choices=["step", "turn"], default="step")
    p.add_argument("--q-cf-mc", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-use-q-head", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-mode", choices=["pure", "search", "both"], default="pure")
    p.add_argument("--eval-cross-decks", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-exact-lethal", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eot-mask", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ref-mode", choices=["init", "cur"], default="init")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--engine-dll", type=Path, default=None)
    p.add_argument("--zero-search", action="store_true", help="Direct play only, independent of init checkpoint origin")
    p.add_argument("--eval-engine-dll", type=Path)
    p.add_argument("--gae-decay", choices=["turn", "step"], default="turn")
    p.add_argument("--legacy-opp-ckpt", type=Path)
    p.add_argument("--eval-opp-ckpt", type=Path, default=None)
    p.add_argument("--eval-opp-is-v62", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-opp-mode", choices=["search", "pure"])
    p.add_argument("--legacy-mode", choices=LEGACY_MODES, default="pure")
    p.add_argument("--pool-mode", choices=["pure", "search"], default="pure")
    p.add_argument("--adv-mode", choices=["grpo", "grpo_pos", "gae", "hybrid"])
    p.add_argument("--drop-zero-adv", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--unbiased-value", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--freeze-reader", action=argparse.BooleanOptionalAction)
    p.add_argument("--self-decks", choices=["mirror", "standard"], default="mirror")
    p.add_argument("--decks-file", type=str, default=DEFAULT_DECKS_FILE)
    p.add_argument("--primary-decks", type=primary_filter, default=DEFAULT_PRIMARY_DECKS)
    p.add_argument("--eval-primary-decks", type=primary_filter, default=DEFAULT_PRIMARY_DECKS)
    p.add_argument("--keep-rollouts", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--async-rollout", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--search-align-prior", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--search-exact-lethal", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--search-ev-max-per-root", type=int, default=-1)
    p.add_argument("--search-ev-keep-policy-top", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--search-ev-fresh-worlds", action=argparse.BooleanOptionalAction, default=None)
    defaults = dict(iters=8, seeds_per_iter=1500, start_seed=6500000, shard_seeds=250,
                    max_batch_tokens=0, effective_batch=0,
                    server_max_batch=0, server_coalesce_ms=-1.0, eval_workers=12,
                    value_window=1, value_replay_step_frac=0.30, search_replay_window=1,
                    group_k=1, encode_workers=8, gae_mix=0.25, eot_weight=0.5,
                    rollout_workers=12, local_servers=2, local_slots=2, self_frac=0.60,
                    legacy_frac=0.0, rollout_temp=1.0, opp_temp=0.25, mull_temp=0.05,
                    ppo_epochs=2, micro_batch=32, grad_accum=2, lr=2e-5, min_lr=5e-6,
                    reader_lr_scale=1.0, warmup_steps=40, weight_decay=0.01, grad_clip=1.0, clip_eps=0.15,
                    kl_coef=0.02, ent_coef=0.005, value_weight=0.25, turn0_weight=1.0,
                    adv_loss_weight=25.0, adv_consist_coef=0.05,
                    turn0_repeat=2, lam_turn=0.95, td_weight=0.5, target_kl=0.08,
                    baseline_overall=-1.0, rollback_margin=0.03,
                    critic_lam=-1.0, eval_iters="", eval_every=1, eval_seeds=200,
                    eval_first=6650000, seed=1215)
    defaults.update(SEARCH_DEFAULTS)
    for name, default in defaults.items():
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    p.set_defaults(self_frac=None)
    a = p.parse_args(argv)
    if not 0 <= a.opp_temp < math.inf:
        p.error("--opp-temp must be finite and nonnegative")
    for key in Q_DEFAULTS:
        val = getattr(a, key)
        if key == "q_td_lam":
            if val != -1 and not 0 <= val <= 1:
                p.error("--q-td-lam must be -1 or in [0, 1]")
            continue
        if key == "q_cql_margin" and not 0 <= val <= 0.5:
            p.error("--q-cql-margin must be in [0, 0.5]")
        if key in ("q_adv_scale", "q_lr_scale") and not 0 < val < math.inf:
            p.error(f"--{key.replace('_', '-')} must be positive and finite")
        if isinstance(val, (float, int)) and (val < 0 or not math.isfinite(val)):
            p.error(f"--{key.replace('_', '-')} must be finite and nonnegative")
    if a.q_replay_window < 1 or max(a.q_adv_mix, a.q_replay_frac, a.q_td_weight, a.q_step_lam, a.q_step_weight) > 1 or a.q_td_weight + a.q_step_weight > 1.0 + 1e-6:
        p.error("require --q-replay-window >= 1, Q mix/fraction/weights <= 1, and q_td_weight + q_step_weight <= 1")
    if a.adv_mode is None:
        a.adv_mode = "gae" if a.zero_search or a.rl_algo == "vqp" else "grpo"
    if a.freeze_reader is None:
        a.freeze_reader = not a.zero_search
    opponents = a.legacy_frac + a.v7_opp_frac + a.v7_pure_frac
    if a.self_frac is None:
        a.self_frac = max(0., 1.0 - opponents) if a.zero_search else 0.60
    if (not all(0 <= f <= 1 for f in (a.self_frac, a.legacy_frac, a.v7_opp_frac, a.v7_pure_frac))
            or a.self_frac + opponents > 1 + 1e-6):
        p.error("self, legacy, v7 opponent and v7 pure fractions must be nonnegative and sum to at most 1")
    if min(a.pool_size, a.pool_every) <= 0 or min(a.kl_decay_iters, a.v7_rollout_workers) < 0:
        p.error("pool size and cadence must be positive; KL decay iterations and v7 workers must be nonnegative")
    if a.eval_opp_is_v62 and a.eval_opp_ckpt is None:
        p.error("--eval-opp-is-v62 requires --eval-opp-ckpt")
    if a.zero_search:
        if (a.rl_algo == "self_search" or a.search_rollout_k != 1 or a.search_align_prior
                or a.search_ce_weight > 0 or a.search_ce_scale > 0 or a.search_ref_kl_weight > 0
                or a.search_exact_lethal or a.search_random_prob > 0 or a.eval_mode != "pure"
                or a.search_replay_window != 1 or a.value_window != 1
                or a.legacy_mode != "pure" or a.pool_mode != "pure" or a.eval_opp_mode == "search"):
            p.error("--zero-search requires pure play without search or replay")
        if a.v7_opp_frac or a.v7_pure_frac or a.eval_opp_preset == "v7":
            p.error("--zero-search overrides v7 opponent search and mulligan settings; "
                    "v7 rollouts and evaluation are incompatible")
        a.engine_dll = a.engine_dll or ZERO_ENGINE
        a.eval_opp_mode = "pure"
        a.mull_temp = a.opp_temp = a.rollout_temp
        a.ppo_temp_scale = True
    else:
        a.eval_opp_mode = a.eval_opp_mode or "search"
    if not 0 < a.reader_lr_scale < math.inf:
        p.error("--reader-lr-scale must be positive and finite")
    if not 0 <= a.search_random_prob <= 1:
        p.error("--search-random-prob must be in [0, 1]")
    if a.search_ev_max_per_root < -1:
        p.error("--search-ev-max-per-root must be >= -1")
    if (any(not 0 <= getattr(a, key) < math.inf for key in SEARCH_DEFAULTS)
            or min(a.search_rollout_k, a.search_gumbel_m, a.search_prior_temp, a.search_kl_tau) <= 0
            or (a.search_ev_top and not a.search_ev_worlds)):
        p.error("Search values must be finite and nonnegative with positive K, M, prior and KL temperatures and enabled EV worlds")
    if not (0 <= a.adv_loss_weight < math.inf and 0 <= a.adv_consist_coef < math.inf):
        p.error("Advantage weights must be finite and nonnegative")
    if min(a.max_batch_tokens, a.effective_batch) < 0:
        p.error("--max-batch-tokens and --effective-batch must be nonnegative")
    if a.search_replay_window < 1:
        p.error("--search-replay-window must be >= 1")
    if a.value_window < 1 or not 0 <= a.value_replay_step_frac <= 1:
        p.error("require --value-window >= 1 and --value-replay-step-frac in [0, 1]")
    if not (a.critic_lam == -1.0 or 0.0 <= a.critic_lam <= 1.0):
        p.error("--critic-lam must be -1 or in [0, 1]")
    a.eval_iter_set = set()
    if a.eval_iters:
        for item in a.eval_iters.split(","):
            item = item.strip()
            if not item.isdecimal() or int(item) <= 0:
                p.error("--eval-iters must be comma-separated positive integers, e.g. 2,4,8")
            a.eval_iter_set.add(int(item))
    legacy_frac = a.legacy_frac if a.legacy_opp_ckpt else 0
    if (a.primary_decks == "all" and a.self_decks == "mirror"
            and (a.self_frac > 0 or 1 - legacy_frac - a.v7_opp_frac - a.v7_pure_frac - a.self_frac > 1e-6)):
        p.error("unfiltered self or pool play requires --self-decks standard")
    if not 1 <= a.group_k <= 8:
        p.error("--group-k must be between 1 and 8")
    if a.rl_algo in PPO_ALGOS and a.adv_mode in ("grpo", "grpo_pos", "hybrid") and a.group_k < 2:
        p.error("GRPO, grpo_pos and hybrid require --group-k >= 2; use --adv-mode gae for single games")
    if not 0 <= a.gae_mix <= 1 or a.turn0_repeat < 1 or not a.eot_weight >= 0:
        p.error("require 0 <= --gae-mix <= 1, --turn0-repeat >= 1 and --eot-weight >= 0")
    last_seed = a.start_seed + a.iters * a.seeds_per_iter - 1
    if a.start_seed < 0 or any(a.start_seed <= hi and last_seed >= lo for lo, hi in
                               protected_seeds.seed_ranges(protected_seeds.FORBID + ",9700000-9799999")):
        p.error("training seed interval must be nonnegative and must not overlap protected seeds")
    if min(a.iters, a.seeds_per_iter, a.shard_seeds, a.rollout_workers, a.local_servers,
           a.local_slots, a.eval_workers, a.micro_batch, a.grad_accum, a.ppo_epochs, a.rollout_temp) <= 0:
        p.error("counts and rollout temperature must be positive")
    if not (0 <= a.lam_turn <= 1 and 0 <= a.td_weight <= 1):
        p.error("invalid GAE weights")
    for name in ("init_ckpt", "out_dir", "legacy_opp_ckpt", "eval_opp_ckpt", "engine_dll", "eval_engine_dll"):
        if getattr(a, name):
            setattr(a, name, getattr(a, name).resolve())
    return a


def server(cur, extra, device="cuda", max_batch=0, coalesce_ms=-1.0,
           eot_mask=True, policy_logit_scale=1.0, *, eval2x=False):
    cmd = [PYTHON, EXP / "v62/gpu_server.py", "--port", "0", "--device", device,
           "--v62-ckpt0", cur, *extra, "--v62-eot-mask" if eot_mask else "--no-v62-eot-mask"]
    if policy_logit_scale != 1.0:
        cmd.extend(["--policy-logit-scale0", str(policy_logit_scale)])
        if "--v62-ckpt1" in extra:
            cmd.extend(["--policy-logit-scale1", str(policy_logit_scale)])
    if max_batch > 0:
        cmd.extend(["--max-batch", str(max_batch)])
    if coalesce_ms >= 0:
        cmd.extend(["--coalesce-ms", str(coalesce_ms)])
    if device == "cuda":
        cmd.append("--bf16")
    return _rollout_server(cmd, eval2x)


def v7_server(a, device):
    config = argparse.Namespace(opp_preset="v7", server_max_batch=a.server_max_batch or 32,
                                server_coalesce_ms=a.server_coalesce_ms if a.server_coalesce_ms >= 0 else 1.0)
    cmd = goal60_eval.server_command(config, "opponent")
    # Only option names carry a slot suffix, including the turn0 switch (--...-turn01).
    cmd = [s[:-1] + "0" if isinstance(s, str) and s.startswith("--") and s.endswith("1") else s
           for s in cmd]
    cmd[cmd.index("--device") + 1] = device
    if device != "cuda":
        cmd.remove("--bf16")
    return _rollout_server(cmd, a.eval2x)


@contextmanager
def _rollout_server(cmd, eval2x):
    env = ENV
    if eval2x:
        env = {k: v for k, v in ENV.items() if not k.startswith(("STONE_EVAL2X_", "MW_"))}
        env.update(goal60_eval.eval2x_environment(True))
    proc = sp.Popen(cmd, stdout=sp.PIPE, cwd=EXP, env=env)
    port = None
    drain_thread = None
    try:
        for line in proc.stdout:
            if line.startswith(b"READY "):
                port = int(line.split()[1])
                break
        if not port:
            raise RuntimeError("GPU server exited before READY")

        # Keep post-READY logs from filling the pipe and blocking the server.
        def drain_stdout():
            with suppress(ValueError, OSError):
                for _ in proc.stdout:
                    pass

        thread = threading.Thread(target=drain_stdout, daemon=True)
        thread.start()
        drain_thread = thread
        yield port
    finally:
        try:
            if port:
                with suppress(OSError, RuntimeError, EOFError):
                    control_rpc(port, "shutdown")
        finally:
            try:
                proc.wait(timeout=15)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
            finally:
                if drain_thread is not None:
                    drain_thread.join(timeout=1)
                proc.stdout.close()


def games(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def reward(game, seat):
    return 0.5 if game["Winner"] == 0 else float(game["Winner"] == seat)


def learner_flags(a):
    if a.zero_search:
        return ZERO_FLAGS
    if a.search_rollout_k <= 1:
        return PURE_LEARNER
    ev = int(a.search_ev_top > 0)
    ev_max = ev if a.search_ev_max_per_root < 0 else ev * a.search_ev_max_per_root
    ev_keep = ev if a.search_ev_keep_policy_top is None else int(ev and a.search_ev_keep_policy_top)
    ev_fresh = ev if a.search_ev_fresh_worlds is None else int(ev and a.search_ev_fresh_worlds)
    lethal = int(a.search_exact_lethal)
    flags = f"""search_mode=gumbel rollout_k={a.search_rollout_k} gumbel_m={a.search_gumbel_m}
gumbel_scale={a.search_gumbel_scale} rollout_temp={a.search_rollout_temp} q_agg=world2max
q_norm=minmax eot_eval=neural plan_reuse=1 root_dedupe_pos=1 anti_optimism=1
adv_spread_gate={a.search_spread_gate} prior_temp={a.search_prior_temp}
ev_rerank_top={a.search_ev_top} ev_rerank_rollout={ev} ev_worlds={a.search_ev_worlds}
ev_max_per_root={ev_max} ev_keep_policy_top={ev_keep} ev_fresh_worlds={ev_fresh}
ev_prior_lambda={a.search_ev_prior_lambda if ev else 0}
exact_lethal={lethal} lethal_k={lethal * a.search_lethal_k} lethal_ms={lethal * a.search_lethal_ms}
mull_draws=16 include_privileged={int(bool(getattr(a, 'include_privileged', False)))} end_turn_completion=0
deterministic_search={int(a.search_gumbel_scale == 0)}""".split()
    if a.search_random_prob > 0:
        flags.append(f"search_random_prob={a.search_random_prob}")
    return flags


def _digest(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def rollout_blocks(a):
    n = a.seeds_per_iter
    remaining = n
    blocks = []
    for kind, frac in (("self", a.self_frac), ("legacy", a.legacy_frac if a.legacy_opp_ckpt else 0),
                       ("v7", a.v7_opp_frac), ("v7_pure", a.v7_pure_frac)):
        # The CLI's fraction tolerance can amount to whole seeds in large runs.
        size = min(remaining, int(n * frac))
        blocks.append((kind, size))
        remaining -= size
    return [*blocks, ("pool", remaining)]


def verify_v7(engine_dll):
    if not goal60_eval.is_isolated_engine(engine_dll):
        raise ValueError("The v7 opponent requires an isolated engine")
    for entry in goal60_eval.V7_BASELINE["checkpoints"].values():
        if goal60_eval.sha256_file(goal60_eval.resolve_v7_path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"v7 checkpoint SHA256 mismatch: {entry['path']}")


def v7_opponent_flags(mode):
    baseline = goal60_eval.V7_BASELINE["opponent_flags"]
    if mode == "full":
        return baseline.copy()
    flags = dict(flag.split("=", 1) for flag in baseline)
    if mode in ("pure", "k4"):
        flags.update(flag.split("=", 1) for flag in (PURE_OPP if mode == "pure" else K4_OPP))
        flags.update(opp_ev_worlds=0, opp_ev_prior_lambda=0, opp_ev_max_per_root=0,
                     opp_ev_keep_policy_top=0, opp_end_turn_completion=0, opp_deterministic_search=1)
    elif mode in ("k8", "k12"):
        k, m, top, worlds = (8, 6, 4, 6) if mode == "k8" else (12, 8, 6, 8)
        flags.update(opp_rollout_k=k, opp_gumbel_m=m, opp_ev_rerank_top=top, opp_ev_worlds=worlds)
    else:
        raise ValueError(f"Unknown v7 opponent mode: {mode}")
    return [f"{key}={value}" for key, value in flags.items()]


def collect_iteration(a, it, cur, pool, device_type="cuda"):
    blocks = rollout_blocks(a)
    engine_dll = a.engine_dll or (GAP / "engine/Experiment.dll")
    if any(size for kind, size in blocks if kind in ("v7", "v7_pure")):
        engine_dll = a.engine_dll or goal60_eval.V7_ENGINE
        verify_v7(engine_dll)
    folder = a.out_dir / f"rollout_{it:02d}"
    folder.mkdir(exist_ok=True)
    first = a.start_seed + (it - 1) * a.seeds_per_iter
    opponent = random.Random(a.seed + it).choice([a.init_ckpt, *pool])
    files, stats = [], {"rollout_errors": 0}
    if a.zero_search:
        stats["zero_search"] = True
    else:
        stats.update(gate_triggered=0, gate_skipped=0, gate_random_triggered=0)
    started = time.perf_counter()

    def run(path, start, count, port, frozen_port):
        gpu = f"gpu:127.0.0.1:{port}"
        opp_model = f"gpu:127.0.0.1:{frozen_port}/0" if frozen_port else f"{gpu}/1"
        workers = (a.v7_rollout_workers if frozen_port else 0) or a.rollout_workers
        tmp = path.with_suffix(".partial.jsonl")
        tmp.unlink(missing_ok=True)
        cmd = [DOTNET, engine_dll, "autostone-rollout",
               f"first={start}", f"seeds={count}", f"workers={workers}",
               f"decks={decks}", f"group_k={a.group_k}",
               *([] if a.primary_decks == "all" else [f"primary_decks={a.primary_decks}"]),
               f"model={gpu}/0", "opp_model=self" if kind == "self" else f"opp_model={opp_model}",
               f"out={tmp}", f"temp={a.rollout_temp}",
               *([] if a.zero_search else [f"mull_temp={a.mull_temp}"]), *play_flags]
        if kind != "self" and not a.zero_search:
            cmd.append(f"opp_temp={a.opp_temp}")
        if frozen_port:
            cmd.extend(frozen_flags)
        elif kind != "self" and not a.zero_search:
            pool_search = kind == "pool" and a.pool_mode == "search"
            cmd.extend(LEGACY_MODES[a.legacy_mode] if kind == "legacy" else
                       V62_SEARCH_OPP if pool_search else PURE_OPP)
            if a.search_rollout_k > 1:
                if a.search_random_prob > 0:
                    cmd.append("opp_search_random_prob=0")
                cmd.extend(("opp_adv_spread_gate=0", "opp_prior_temp=1"))
                if not (pool_search or (kind == "legacy" and a.legacy_mode == "search")):
                    cmd.extend(("opp_ev_max_per_root=0", "opp_ev_keep_policy_top=0", "opp_ev_fresh_worlds=0"))
                if not pool_search and (kind != "legacy" or a.legacy_mode == "pure"):
                    cmd.append("opp_ev_prior_lambda=0")
        result = sp.run(cmd, cwd=EXP, env=ENV, stdout=sp.PIPE, check=True)
        summary = json.loads(next(line for line in reversed(result.stdout.splitlines())
                                  if line.lstrip().startswith(b"{")))
        expected = 2 * count * a.group_k
        verify_zero(summary, a.zero_search, a.rollout_temp)
        max_err = max(2, int(0.01 * expected))
        if summary["errors"] > max_err or summary["games"] + summary["errors"] != expected:
            raise RuntimeError((path, summary))
        if a.zero_search:
            with tmp.open("rb") as stream:
                digest = _digest(stream)
            save_json(path.with_suffix(".zero.json"), dict(summary=summary, sha256=digest))
        tmp.replace(path)
        return summary

    for kind, size in blocks:
        frozen = kind in ("v7", "v7_pure")
        extra = {"legacy": ["--legacy-ckpt1", a.legacy_opp_ckpt],
                 "pool": ["--v62-ckpt1", opponent]}.get(kind, [])
        decks = (GAP / "mirror.json" if kind in ("self", "pool") and a.self_decks == "mirror"
                 else resolve_decks_file(a.decks_file))
        end = first + size
        jobs = [(folder / f"{kind}-{s}.jsonl", s, min(a.shard_seeds, end - s))
                for s in range(first, end, a.shard_seeds)]
        pending = [job for job in jobs if not job[0].exists()]
        errors = 0
        for path, _, count in jobs:
            if path.exists():
                marker = path.with_suffix(".zero.json")
                if marker.exists() != a.zero_search:
                    raise ValueError(f"Different zero_search mode in cached shard: {path}")
                with path.open("rb") as stream:
                    if a.zero_search:
                        meta = json.loads(marker.read_bytes())
                        verify_zero(meta["summary"], True, a.rollout_temp)
                        if _digest(stream) != meta["sha256"]:
                            raise ValueError(f"Corrupt cached shard: {path}")
                        stream.seek(0)
                    expected = 2 * count * a.group_k
                    missing = expected - sum(1 for line in stream if line.strip())
                if not 0 <= missing <= max(2, int(0.01 * expected)):
                    raise ValueError(f"Incomplete cached shard: {path}")
                errors += missing
        if pending:
            play_flags = learner_flags(a)
            if frozen:
                frozen_flags = v7_opponent_flags("pure" if kind == "v7_pure" else a.v7_opp_mode)
            with ExitStack() as stack:
                ports = [stack.enter_context(server(cur, extra, device_type, a.server_max_batch,
                                                    a.server_coalesce_ms, eot_mask=a.eot_mask,
                                                    policy_logit_scale=a.policy_logit_scale, eval2x=a.eval2x))
                         for _ in range(a.local_servers)]
                frozen_port = stack.enter_context(v7_server(a, device_type)) if frozen else None
                with ThreadPoolExecutor(a.local_slots) as executor:
                    futures = [executor.submit(run, *job, ports[i % len(ports)], frozen_port)
                               for i, job in enumerate(pending)]
                    for future in futures:
                        summary = future.result()
                        errors += summary["errors"]
                        if not a.zero_search:
                            for key in ("gate_triggered", "gate_skipped", "gate_random_triggered"):
                                stats[key] += summary.get(key, 0)
        files.extend((path, kind) for path, _, _ in jobs)
        stats["rollout_errors"] += errors
        stats[kind + "_games"] = 2 * size * a.group_k - errors
        if kind != "self":
            scores = [reward(g, g["Seat"]) for path, _, _ in jobs for g in games(path)]
            if size and not scores:
                raise ValueError(f"Incomplete {kind} rollouts")
            stats[kind + "_winrate"] = sum(scores) / len(scores) if scores else None
        first = end
    wall = time.perf_counter() - started
    completed = 2 * a.seeds_per_iter * a.group_k - stats["rollout_errors"]
    if not a.zero_search:
        total_gated = max(1, stats["gate_triggered"] + stats["gate_skipped"])
        stats["gate_trigger_frac"] = stats["gate_triggered"] / total_gated
        stats["gate_random_frac"] = stats["gate_random_triggered"] / total_gated
        stats["gate_spread_frac"] = max(0, stats["gate_triggered"] - stats["gate_random_triggered"]) / total_gated
    stats.update(rollout_wall_s=wall, games_per_hr=3600 * completed / wall)
    return files, stats


@dataclass(slots=True)
class Row:
    step: object
    target_v: float
    row_kind: int = 1  # 0 policy, 1 turn zero, 2 end of turn, 3 value replay, 4 Q replay
    chosen: int = -100
    old_logp: float = 0.0
    adv: float = 0.0
    ref_lp: np.ndarray | None = None
    group_key: tuple = ("", 0)
    adv_target: np.ndarray | None = None
    adv_vis: np.ndarray | None = None
    target_q: float = -1.0
    # Only the first policy row owns the outcome and reverse-time (state, turn end) list.
    trajectory: tuple[float, list[tuple[object, bool]]] | None = None

    @property
    def q_target(self):
        return self.target_v if self.target_q < 0 else self.target_q


_OUTCOME = re.compile(
    rb'^\s*\{"Seed":(-?\d+),"Seat":(\d+),.*?"Winner":(-?\d+),'
)


def outcome_games(path):
    with path.open("rb") as stream:
        for line in stream:
            line = line.removeprefix(b"\xef\xbb\xbf")
            match = _OUTCOME.match(line[:512])
            if match:
                seed, seat, winner = map(int, match.groups())
                yield dict(Seed=seed, Seat=seat, Winner=winner)
            elif line.strip():
                yield json.loads(line)


def _refresh_gae(a):
    return getattr(a, "recompute_values", False) and a.rl_algo in PPO_ALGOS and a.adv_mode == "gae"


def _gae_step(a, boundary, delta, gae, gae_v):
    decay = a.gae_decay == "step" or boundary
    critic_lam = a.lam_turn if a.critic_lam < 0 else a.critic_lam
    return (delta + (a.lam_turn if decay else 1.0) * gae,
            delta + (critic_lam if decay else 1.0) * gae_v)


def _value_target(a, z, estimate):
    return min(1.0, max(0.0, (1 - a.td_weight) * z + a.td_weight * estimate))


def _encode_shard(file, enc, a):
    refresh = _refresh_gae(a)
    path, kind = file
    if isinstance(kind, bool):
        kind = "self" if kind else "pool"

    def actors(source):
        for game in source:
            if getattr(a, "zero_search", False) and any(
                    s.get(k) is not None for s in game.get("Steps", ())
                    for k in ("SearchQ", "SearchVisits", "RootValueLogit", "OppHandIds", "OppDeckCounts")):
                raise ValueError("Search or privileged data in zero-search shard")
            if game.get("Winner") in (0, 1, 2):
                for seat in (1, 2) if kind == "self" else (game["Seat"],):
                    yield game, seat, (kind, game["Seed"], game["Seat"], seat), reward(game, seat)

    # Keep only outcomes between passes: parsed shards can exceed a GB per process.
    outcomes = {}
    for _, _, key, z in actors(outcome_games(path)):
        outcomes.setdefault(key, []).append(z)
    means = {key: sum(zs) / len(zs) for key, zs in outcomes.items() if len(zs) >= 2}
    mixed = sum(min(zs) != max(zs) for zs in outcomes.values())
    rows = []
    for game, seat, key, z in actors(games(path)):
        group = (kind, seat)
        for rk, field, repeat in ((1, "Turn0Samples", a.turn0_repeat), (2, "EotSamples", 1)):
            for sample in game.get(field, ()):
                if sample["Seat"] == seat:
                    if rk == 2 and getattr(a, "eot_mask", True):
                        sample_game, fake = mask_v62_eot_jsonl(game, sample)
                    else:
                        sample_game = game
                        fake = dict(Seat=seat, EventCursor=sample.get("EventCursor", 0) if rk == 2 else 0,
                                    State=sample["State"], Actions=[])
                    encoded = enc.encode_jsonl_step(sample_game, fake)
                    rows.extend(Row(encoded, z, rk, group_key=group) for _ in range(repeat))
        relative = z - means.get(key, z)
        if a.rl_algo in PPO_ALGOS and a.adv_mode == "grpo_pos":
            pos_rel = max(0.0, relative)
            if a.drop_zero_adv and pos_rel < 1e-6:
                continue
            relative = pos_rel
        if a.rl_algo in PPO_ALGOS and a.adv_mode == "grpo" and a.drop_zero_adv and abs(relative) < 1e-6:
            continue
        # Forced decisions still contribute baselines and turn boundaries.
        next_v, gae, gae_v = z, 0.0, 0.0
        gae_q = 0.0
        gae_q_step = 0.0
        decisions = []
        trajectory = [] if refresh else None
        for s in reversed(game["Steps"]):
            if s["Seat"] != seat:
                continue
            acts, idx = s["Actions"], s["ChosenIdx"]
            valid = 0 <= idx < len(acts)
            boundary = valid and acts[idx]["ActionType"] == END_TURN
            v = s.get("OldValueProb")
            v = 0.5 if v is None else v
            gae, gae_v = _gae_step(a, boundary, next_v - v, gae, gae_v)
            if a.q_td_lam >= 0:
                decay_q = a.q_td_lam if (a.q_td_decay == "step" or boundary) else 1.0
                gae_q = next_v - v + decay_q * gae_q
            if a.q_step_weight > 0:
                gae_q_step = next_v - v + a.q_step_lam * gae_q_step
            next_v = v
            policy = valid and len(acts) > 1 and s.get("OldLogProb") is not None
            if policy or refresh:
                encoded = enc.encode_jsonl_step(game, s)
                if refresh:
                    trajectory.append((encoded, boundary))
            if policy:
                target = _value_target(a, z, v + gae_v)
                adv = gae if a.adv_mode == "gae" else relative
                adv_target = adv_vis = None
                result = None
                if a.rl_algo == "self_search":
                    result, best = search_q_target(s, 1.0, 0.0, dueling_advantage=True)
                if result is not None:
                    adv_target, adv_vis = result
                    # Recover the visit-weighted baseline from a visited action.
                    q = min(20.0, max(-20.0, s["SearchQ"][best]))
                    v_ref = 1 / (1 + math.exp(-q)) - float(adv_target[best])
                    target = min(1.0, max(0.0, (1 - a.td_weight) * z + a.td_weight * v_ref))
                    adv = 0.0
                elif a.rl_algo not in PPO_ALGOS:
                    raw_adv = (1 - a.td_weight) * (z - v) + a.td_weight * gae
                    adv = min(1.0, max(-1.0, raw_adv))
                elif a.adv_mode == "hybrid":
                    adv = (1 - a.gae_mix) * relative + a.gae_mix * gae
                if a.q_td_lam < 0:
                    target_q = target
                else:
                    mc_w = max(0.0, 1.0 - a.q_td_weight - a.q_step_weight)
                    mc_val = min(1.0, max(0.0, v + relative)) if (a.q_cf_mc and key in means) else z
                    td_main = min(1.0, max(0.0, v + gae_q))
                    td_step = min(1.0, max(0.0, v + gae_q_step)) if a.q_step_weight > 0 else 0.0
                    target_q = min(1.0, max(0.0, mc_w * mc_val + a.q_td_weight * td_main + a.q_step_weight * td_step))
                decisions.append(Row(encoded, target, 0,
                                     idx, s["OldLogProb"], adv, group_key=group,
                                     adv_target=adv_target, adv_vis=adv_vis,
                                     target_q=target_q))
        if decisions and refresh:
            decisions[-1].trajectory = (z, trajectory)
        rows.extend(reversed(decisions))
    return rows, len(means), mixed


def _init_encoder(merges, cards, cfg, args):
    global _worker_enc, _worker_args
    tok = V62Tokenizer(merges, cards)
    _worker_enc = V622Encoder(tok, cfg.n_card_tokens, categorical=cfg.categorical,
                              max_events=getattr(cfg, "max_events", 64),
                              canonical_hand_slot=cfg.canonical_hand_slot, comp_role_vocab=cfg.comp_role_vocab)
    _worker_args = args


def _encode_worker(file):
    result = _encode_shard(file, _worker_enc, _worker_args)
    cat = _worker_enc.catalog
    return (*result, {c: gid for c, gid in cat.ids.items() if gid > cat.size})


def _merge_oov(rows, oov, tok):
    # Workers allocate OOV IDs independently. Reconcile them in shard order.
    cat = catalog(tok)
    remap = np.arange(cat.size + len(oov) + 1, dtype=np.int32)
    for card, gid in oov.items():
        if card not in cat.ids:
            cat.ids[card] = len(cat.rows)
            cat.rows.append(tok.encode_text(card))
        remap[gid] = cat.ids[card]
    if any(remap[gid] != gid for gid in oov.values()):
        seen = set()

        def remap_step(step):
            if id(step) not in seen:
                seen.add(id(step))
                for ids in (step.card_gid, step.src_gid, step.tgt_gid):
                    ids[:] = remap[ids]

        for row in rows:
            remap_step(row.step)
            if row.trajectory is not None:
                for step, _ in row.trajectory[1]:
                    remap_step(step)


def _search_replay(a, it, rows, tok):
    if a.rl_algo != "self_search" or a.search_replay_window <= 1:
        return []
    cat = catalog(tok)
    save(a.out_dir / f"search_buf_{it:02d}.pt", dict(
        rows=[(r.step, r.target_v, r.chosen, r.old_logp, r.adv, r.ref_lp, r.adv_target, r.adv_vis)
              for r in rows if r.row_kind == 0 and r.adv_vis is not None],
        oov={card: gid for card, gid in cat.ids.items() if gid > cat.size}))

    replay_rows = []
    expired = it - a.search_replay_window
    for prev in range(max(1, expired + 1), it):
        path = a.out_dir / f"search_buf_{prev:02d}.pt"
        if not path.is_file():
            continue
        snap = torch.load(path, map_location="cpu", weights_only=False)
        prev_rows = [Row(step, target_v, 0, chosen, old_logp, adv,
                         ref_lp=ref_lp, adv_target=adv_target, adv_vis=adv_vis)
                     for step, target_v, chosen, old_logp, adv, ref_lp, adv_target, adv_vis in snap["rows"]]
        if snap["oov"]:
            _merge_oov(prev_rows, snap["oov"], tok)
        replay_rows.extend(prev_rows)
    if expired >= 1:
        (a.out_dir / f"search_buf_{expired:02d}.pt").unlink(missing_ok=True)
    return replay_rows


def _value_replay(a, it, rows, tok):
    if a.value_window == 1:
        return []
    cat = catalog(tok)
    steps = [(r.step, r.target_v) for r in rows if r.row_kind == 0]
    rng = random.Random(a.seed + 10000 + it)
    save(a.out_dir / f"val_buf_{it:02d}.pt", dict(
        turn0=[(r.step, r.target_v) for r in rows if r.row_kind == 1],
        eot=[(r.step, r.target_v) for r in rows if r.row_kind == 2],
        step=rng.sample(steps, int(len(steps) * a.value_replay_step_frac)),
        oov={card: gid for card, gid in cat.ids.items() if gid > cat.size}))

    replay_rows = []
    expired = it - a.value_window
    for prev in range(max(1, expired + 1), it):
        path = a.out_dir / f"val_buf_{prev:02d}.pt"
        if not path.is_file():
            continue
        snap = torch.load(path, map_location="cpu", weights_only=False)
        prev_rows = [Row(step, target_v, row_kind=rk)
                     for rk, key in enumerate(("turn0", "eot", "step"), 1)
                     for step, target_v in snap[key]]
        if snap.get("oov"):
            _merge_oov(prev_rows, snap["oov"], tok)
        replay_rows.extend(prev_rows)
    if expired >= 1:
        (a.out_dir / f"val_buf_{expired:02d}.pt").unlink(missing_ok=True)
    return replay_rows


def _q_replay(a, it, rows, tok):
    if a.rl_algo != "vqp" or a.q_replay_window <= 1 or a.q_replay_frac <= 0:
        return []
    cat = catalog(tok)
    steps = [(r.step, r.q_target, r.chosen) for r in rows if r.row_kind == 0 and r.chosen >= 0]
    rng = random.Random(a.seed + 20000 + it)
    save(a.out_dir / f"q_buf_{it:02d}.pt", dict(
        rows=rng.sample(steps, int(len(steps) * a.q_replay_frac)),
        oov={card: gid for card, gid in cat.ids.items() if gid > cat.size}))
    replay = []
    expired = it - a.q_replay_window
    for prev in range(max(1, expired + 1), it):
        path = a.out_dir / f"q_buf_{prev:02d}.pt"
        if not path.is_file():
            continue
        snap = torch.load(path, map_location="cpu", weights_only=False)
        prior = [Row(step, target, 4, chosen, target_q=target) for step, target, chosen in snap["rows"]]
        if snap.get("oov"):
            _merge_oov(prior, snap["oov"], tok)
        replay.extend(prior)
    if expired >= 1:
        (a.out_dir / f"q_buf_{expired:02d}.pt").unlink(missing_ok=True)
    return replay


def extract_rl_rows(files, tok, cfg, a):
    started = time.perf_counter()
    rows = []
    groups = mixed = 0
    with ExitStack() as stack:
        if a.encode_workers <= 1 or len(files) <= 1:
            enc = V622Encoder(tok, cfg.n_card_tokens, categorical=cfg.categorical,
                              max_events=getattr(cfg, "max_events", 64),
                              canonical_hand_slot=cfg.canonical_hand_slot, comp_role_vocab=cfg.comp_role_vocab)
            results = ((*_encode_shard(file, enc, a), {}) for file in files)
        else:
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=min(a.encode_workers, len(files)), initializer=_init_encoder,
                initargs=(list(tok.ranks), tok.card_tokens, cfg, a)))
            results = pool.map(_encode_worker, files)
        for shard, n, m, oov in results:
            if oov:
                _merge_oov(shard, oov, tok)
            rows.extend(shard)
            groups += n
            mixed += m

    counts = [0, 0, 0]
    for row in rows:
        counts[row.row_kind] += 1
    _normalize_advantages(rows, a)
    return rows, dict(grpo_groups=groups, grpo_mixed_groups=mixed,
                      grpo_mixed_frac=mixed / max(groups, 1), policy_rows=counts[0],
                      search_q_rows=sum(r.adv_vis is not None for r in rows),
                      turn0_rows=counts[1], eot_rows=counts[2],
                      encode_wall_s=time.perf_counter() - started)


def _normalize_advantages(rows, a):
    if a.rl_algo not in PPO_ALGOS:
        return
    buckets = {}
    for row in rows:
        if row.row_kind == 0 and (row.adv > 0 if a.adv_mode == "grpo_pos" else row.adv != 0):
            buckets.setdefault(row.group_key, []).append(row)
    for bucket in buckets.values():
        values = np.array([r.adv for r in bucket])
        if a.adv_mode == "grpo_pos":
            norm = np.clip(values / max(values.mean(), 1e-4), 0.0, 5.0)
        else:
            center = values.mean() if len(bucket) >= 32 else 0.
            norm = np.clip((values - center) / max(values.std(), 1e-4), -5, 5)
        for row, value in zip(bucket, norm):
            row.adv = float(value)


def _value_batches(steps, a):
    # Sorted lengths make the newest state the padded width of the batch.
    group = []
    for step in steps:
        if group and (len(group) == a.micro_batch or
                      (a.max_batch_tokens and (len(group) + 1) * len(step.token_ids) > a.max_batch_tokens)):
            yield group
            group = []
        group.append(step)
    if group:
        yield group


@torch.no_grad()
def recompute_values(model, rows, tok, a):
    trajectories = [r.trajectory for r in rows if r.trajectory is not None]
    if not trajectories:
        return
    # The encoder shares each policy state with its row, also after worker pickling.
    policy = {id(r.step): r for r in rows if r.row_kind == 0}
    steps = sorted((s for _, trace in trajectories for s, _ in trace), key=lambda s: len(s.token_ids))
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    values = {}
    try:
        model.build_card_cache(tok)
        for group in _value_batches(steps, a):
            batch = collate_steps_v2(group, tok, device, use_cache=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, logits = model(batch, value_only=True)
            values.update(zip(map(id, group), logits.float().sigmoid().tolist()))
    finally:
        model.train(was_training)

    for z, trace in trajectories:
        next_v, gae, gae_v = z, 0.0, 0.0
        for step, boundary in trace:
            v = values[id(step)]
            gae, gae_v = _gae_step(a, boundary, next_v - v, gae, gae_v)
            next_v = v
            row = policy.get(id(step))
            if row is not None:
                row.adv = gae
                row.target_v = _value_target(a, z, v + gae_v)
                if a.q_td_lam < 0:
                    row.target_q = row.target_v
    _normalize_advantages(rows, a)
    for row in rows:
        row.trajectory = None


def length(row):
    return len(row.step.token_ids)


@torch.inference_mode()
def precompute_ref_logp(rows, tok, init_ckpt, device, batch_size=256, *, rl_algo="ppo", temp=1.0):
    policy = sorted((r for r in rows if r.row_kind == 0), key=length)
    if not policy:
        return
    device = torch.device(device)
    ref, _ = load_v62(init_ckpt, None)
    ref.eval().requires_grad_(False).to(device)
    if device.type == "cuda":
        ref.bfloat16()
    ref.build_card_cache(tok)
    for i in range(0, len(policy), batch_size):
        group = policy[i:i + batch_size]
        batch = collate_steps_v2([r.step for r in group], tok, device, use_cache=True)
        if device.type == "cuda":
            for key, tensor in batch.items():
                if torch.is_tensor(tensor) and tensor.is_floating_point():
                    batch[key] = tensor.bfloat16()
        logits, _ = ref(batch)
        scores = logits.float()
        if rl_algo in PPO_ALGOS:
            scores = (scores / temp).log_softmax(-1)
        lp = scores.half().cpu().numpy()
        for r, values in zip(group, lp):
            r.ref_lp = values[:len(r.step.action_pos)].copy()
    del ref
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _need_ref(a):
    return a.kl_coef > 0 or (a.rl_algo == "self_search" and a.search_ref_kl_weight > 0)


def _pack(rows, tok, a):
    batch = collate_steps_v2([r.step for r in rows], tok, use_cache=a.freeze_reader)
    for name, dtype in (("chosen", torch.long), ("old_logp", torch.float32),
                        ("adv", torch.float32), ("target_v", torch.float32), ("row_kind", torch.long)):
        batch[name] = torch.tensor([getattr(r, name) for r in rows], dtype=dtype)
    batch["target_q"] = torch.tensor([r.q_target for r in rows], dtype=torch.float32)
    # Compute indices on CPU so CUDA never has to synchronize to size a masked selection.
    policy = (batch["row_kind"] == 0) & (batch["chosen"] >= 0)
    batch["policy_idx"] = policy.nonzero().flatten()
    if a.rl_algo == "vqp":
        replay = (batch["row_kind"] == 4) & (batch["chosen"] >= 0)
        batch["q_idx"] = (policy | replay).nonzero().flatten()
    if a.rl_algo == "self_search":
        targets = np.zeros(batch["action_pos"].shape, dtype=np.float32)
        visited = np.zeros(targets.shape, dtype=bool)
        for i in batch["policy_idx"].tolist():
            row = rows[i]
            if row.adv_vis is not None:
                n = len(row.adv_vis)
                targets[i, :n], visited[i, :n] = row.adv_target, row.adv_vis
        batch["adv_target"] = torch.from_numpy(targets)
        batch["adv_vis"] = torch.from_numpy(visited)
    if _need_ref(a):
        refs = np.zeros(batch["action_pos"].shape, dtype=np.float32)
        for i in batch["policy_idx"].tolist():
            lp = rows[i].ref_lp
            refs[i, :len(lp)] = lp
        batch["ref_lp"] = torch.from_numpy(refs)
    return batch


def _prefetch(batches, tok, a, dev):
    if dev.type != "cuda":
        for rows in batches:
            yield _pack(rows, tok, a)
        return
    queue = Queue(maxsize=4)
    stop = threading.Event()

    def send(item):
        while not stop.is_set():
            try:
                queue.put(item, timeout=0.1)
                return True
            except Full:
                pass
        return False

    def run():
        try:
            copy = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(copy):
                for rows in batches:
                    cpu = _pack(rows, tok, a)
                    gpu = {k: t.pin_memory().to(dev, non_blocking=True) for k, t in cpu.items()}
                    if not send((gpu, copy.record_event())):
                        return
        except BaseException as exc:
            send(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        stream = torch.cuda.current_stream(dev)
        for _ in batches:
            item = queue.get()
            if isinstance(item, BaseException):
                raise item
            batch, event = item
            stream.wait_event(event)
            for tensor in batch.values():
                tensor.record_stream(stream)
            yield batch
    finally:
        stop.set()
        thread.join()


ADV_STATS = ("adv_mse", "adv_mae_pp", "adv_spread_pp", "adv_mean_pi_pp", "ref_adv_mse")


def effective_policy_logit_scale(cfg, policy_logit_scale):
    if policy_logit_scale <= 0:
        return 30.0 if getattr(cfg, "dueling_advantage", False) else 1.0
    return float(policy_logit_scale)


def dueling_loss(scores, valid, chosen, target, ref, lp, a, totals, search_targets=None, logit_scale=1.0):
    align = search_targets is not None and a.search_align_prior and ref is not None
    scaled = a.search_ce_weight > 0 or a.search_ref_kl_weight > 0
    if align or scaled:
        empty = ~valid.any(-1, keepdim=True)
    if align:
        scores = scores.masked_fill(~valid & scores.isnan(), -torch.inf).masked_fill(empty, 0.0)
    safe = scores.masked_fill(~valid, 0.0)
    if scaled:
        logits = (scores * logit_scale).masked_fill(~valid, -torch.inf)
        scaled_logp = F.log_softmax(logits.masked_fill(empty, 0.0), dim=-1)
    if align or scaled:
        selected = safe.gather(1, chosen.clamp_min(0)[:, None]).squeeze(1)
        error = (selected - target).masked_fill(chosen < 0, 0.0)
    else:
        error = safe.gather(1, chosen[:, None]).squeeze(1) - target
    reg = error.square()
    action_loss = a.adv_loss_weight * reg
    temp = a.rollout_temp / logit_scale
    if search_targets is not None:
        temp = a.search_prior_temp / logit_scale
        targets, vis = search_targets
        has_vis = vis.any(-1)
        if align:
            vis = vis & valid
            has_vis = vis.any(-1)
            best_ref = ref.masked_fill(~valid, -torch.inf).amax(-1, keepdim=True)
            best_ref = best_ref.masked_fill(empty, 0.0)
            prior = ((ref.masked_fill(~valid, 0.0) - best_ref) / temp).clamp(-5, 0)
            raw = targets.masked_fill(~vis, 0.0)
            combined = raw + a.search_ev_prior_lambda * prior.masked_fill(~vis, 0.0)
            # Async rollouts may have chosen under an older prior.
            picked = vis & (torch.arange(vis.size(1), device=vis.device) == chosen[:, None])
            best = combined.masked_fill(~vis, -torch.inf).amax(-1, keepdim=True)
            combined = torch.where(picked, best, combined)
            count = vis.sum(-1, keepdim=True).clamp_min(1)
            comb_mean = combined.sum(-1, keepdim=True) / count
            tgt_mean = raw.sum(-1, keepdim=True) / count
            targets = (combined - comb_mean + tgt_mean).masked_fill(~vis, 0.0)
        delta_q = safe - targets
        if a.search_mse_decay_tau > 0:
            best = targets.masked_fill(~vis, -1e9).amax(-1, keepdim=True)
            weights = torch.exp(-(best - targets).clamp_min(0) / a.search_mse_decay_tau) * vis
            vis_err = (delta_q.square() * weights).sum(-1) / weights.sum(-1).clamp_min(1e-8)
        else:
            vis_err = (delta_q.square() * vis).sum(-1) / vis.sum(-1).clamp_min(1)
        floor = targets.masked_fill(~vis, 1.0).amin(-1, keepdim=True) - a.search_unvis_margin
        unvis = valid & ~vis & has_vis[:, None]
        hinge = (F.relu(safe - floor).square() * unvis).sum(-1) / unvis.sum(-1).clamp_min(1)
        search_term = a.adv_loss_weight * vis_err + a.search_unvis_weight * hinge
        if a.search_ce_weight > 0:
            ce_scale = a.search_ce_scale if a.search_ce_scale > 0 else logit_scale
            ce_logp = scaled_logp
            if ce_scale != logit_scale:
                ce_logits = (scores * ce_scale).masked_fill(~valid, -torch.inf)
                ce_logp = F.log_softmax(ce_logits.masked_fill(empty, 0.0), dim=-1)
            ce = -ce_logp.gather(1, chosen.clamp_min(0)[:, None]).squeeze(1)
            search_term = search_term + a.search_ce_weight * ce.masked_fill(chosen < 0, 0.0)
        if a.search_kl_weight > 0:
            target_logits = targets.masked_fill(~vis, -torch.inf) / a.search_kl_tau
            target_logits = torch.where(has_vis[:, None], target_logits, 0.0)
            score_logits = scores.masked_fill(~valid, -torch.inf) / a.search_kl_tau
            if align:
                score_logits = score_logits.masked_fill(empty, 0.0)
            target_logp = F.log_softmax(target_logits, dim=-1).masked_fill(~vis, 0.0)
            score_logp = F.log_softmax(score_logits, dim=-1).masked_fill(~vis, 0.0)
            target_prob = target_logp.exp().masked_fill(~vis, 0.0)
            kl = (target_prob * (target_logp - score_logp)).sum(-1)
            search_term = search_term + a.search_kl_weight * kl
        action_loss = torch.where(has_vis, search_term, a.search_fallback_weight * action_loss)
        lp = F.log_softmax(scores.detach() / temp, -1)
    pi = lp.detach().exp().nan_to_num(0.0)
    mean = (pi * safe).sum(-1)
    ref_mse = kl = torch.zeros_like(reg)
    log_pi = lp.detach().masked_fill(~valid, 0.0)
    if ref is not None:
        delta = safe - ref.masked_fill(~valid, 0.0)
        ref_mse = delta.square().sum(-1) / valid.sum(-1).clamp_min(1)
        ref_lp = F.log_softmax(ref.masked_fill(~valid, -torch.inf) / temp, -1)
        kl = (pi * (log_pi - ref_lp.masked_fill(~valid, 0.0))).sum(-1)
    ent = -(pi * log_pi).sum(-1)
    loss = action_loss
    if a.adv_loss_weight or not scaled:
        loss = loss + a.adv_loss_weight * (a.kl_coef * ref_mse + a.adv_consist_coef * mean.square())
    if a.search_ref_kl_weight > 0 and ref is not None:
        scaled_ref = (ref * logit_scale).masked_fill(~valid, -torch.inf)
        ref_lp_s = F.log_softmax(scaled_ref.masked_fill(empty, 0.0), dim=-1)
        ref_p_s = ref_lp_s.exp().nan_to_num(0.0)
        diff = ref_lp_s.masked_fill(~valid, 0.0) - scaled_logp.masked_fill(~valid, 0.0)
        fwd_kl = (ref_p_s * diff).sum(-1)
        # Avoid log-softmax backward roundoff at the exact KL minimum.
        fwd_kl = fwd_kl.masked_fill((diff == 0).all(-1), 0.0)
        loss = loss + a.search_ref_kl_weight * fwd_kl
        if not a.kl_coef or not a.adv_loss_weight:
            kl = fwd_kl
    if totals is not None:
        with torch.no_grad():
            # Policy rows always contain at least two legal actions.
            top = scores.topk(2).values
            spread = (top[:, 0] - top[:, 1]).masked_fill(valid.sum(-1) < 2, 0.0)
            mse, mae = reg.sum(), error.abs().sum()
            if search_targets is not None:
                visited = torch.stack([(delta_q.square() * vis).sum(), (delta_q.abs() * vis).sum(), vis.sum()])
                if totals.numel() > len(ADV_STATS):
                    totals[len(ADV_STATS):].add_(visited)
                else:
                    scale = len(reg) / visited[2].clamp_min(1)
                    mse, mae = torch.where(visited[2] > 0, visited[:2] * scale, torch.stack([mse, mae]))
            totals[:len(ADV_STATS)].add_(torch.stack([mse, mae * 100, spread.sum() * 100,
                                                      mean.sum() * 100, ref_mse.sum()]))
    return loss.sum(), kl, ent, reg if search_targets is None else action_loss


def ppo_loss(model, batch, a, pol_scale=1.0, adv_totals=None, q_totals=None, q_warmup=False,
             logit_scale=1.0):
    dev = batch["target_v"].device
    vqp = a.rl_algo == "vqp"
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        if vqp:
            logits, value, q = model(batch, return_q=True)
        else:
            logits, value = model(batch)
    logits, value = logits.float(), value.float()
    rk = batch["row_kind"]
    bce = F.binary_cross_entropy_with_logits(value, batch["target_v"], reduction="none")
    dueling = a.rl_algo not in PPO_ALGOS
    filtered_policy = not dueling and a.unbiased_value and (
        a.adv_mode == "grpo_pos" or (a.adv_mode == "grpo" and a.drop_zero_adv))
    step_vw = 0.0 if filtered_policy else a.value_weight
    vw = torch.where(rk == 1, a.turn0_weight, torch.where(
        rk == 2, a.eot_weight, torch.where(rk == 3, a.value_weight, step_vw)))
    idx = batch["policy_idx"]
    q_sum = 0.0
    if vqp:
        vw = vw.masked_fill(rk == 4, 0.)
        q = q.float()
        if a.q_dae_center:
            all_valid = batch["action_pos"] >= 0
            has_act = all_valid.any(-1, keepdim=True)
            pi_all = F.softmax(logits.detach().masked_fill(~has_act, 0.0) / a.rollout_temp, -1)
            pi_all = pi_all.masked_fill(~all_valid, 0.0)
            q_raw = (q - value.detach()[:, None]).masked_fill(~all_valid, 0.0)
            q = (value.detach()[:, None] + q_raw - (pi_all * q_raw).sum(-1, keepdim=True)).masked_fill(~all_valid, -torch.inf)
        qi = batch["q_idx"]
        cql_sum = 0.0
        if qi.numel():
            chosen = batch["chosen"][qi]
            taken = q[qi, chosen]
            raw = F.binary_cross_entropy_with_logits(taken, batch["target_q"][qi], reduction="sum")
            if a.q_cql_coef > 0:
                other = (batch["action_pos"][qi] >= 0) & ~F.one_hot(chosen, q.size(1)).bool()
                limit = (taken.detach().sigmoid() - a.q_cql_margin).clamp_min(0)
                penalty = F.relu(q[qi].sigmoid() - limit[:, None]).square()
                cql_sum = (penalty.masked_fill(~other, 0).sum(1) / other.sum(1).clamp_min(1)).sum()
        else:
            raw = q[:, :0].sum()
        q_sum = a.q_loss_weight * raw + a.q_cql_coef * cql_sum
        if q_totals is not None:
            q_totals[0] += raw.detach()
            q_totals[1] += qi.numel()
    pol_sum = logits[:, :0].sum()
    metrics = value.new_zeros(5)
    if idx.numel():
        valid = batch["action_pos"][idx] >= 0
        logits = logits[idx]
        chosen, old, adv = (batch[k][idx] for k in ("chosen", "old_logp", "adv"))
        scaled_lp = F.log_softmax((logits * logit_scale) / a.rollout_temp, -1)
        new = scaled_lp.gather(1, chosen[:, None]).squeeze(1)
        log_ratio = (new - old).clamp(-10., 10.)
        search_targets = None
        if a.rl_algo == "self_search":
            search_targets = batch["adv_target"][idx], batch["adv_vis"][idx]
            # Search records a placeholder OldLogProb, not a sampling probability.
            log_ratio = log_ratio.masked_fill(search_targets[1].any(-1), 0.0)
        ratio = log_ratio.exp()
        if dueling:
            ref = batch["ref_lp"][idx] if _need_ref(a) else None
            pol_sum, kl, ent, pg = dueling_loss(
                logits, valid, chosen, adv, ref, scaled_lp, a, adv_totals, search_targets,
                logit_scale=logit_scale)
        else:
            lp = scaled_lp if a.ppo_temp_scale else F.log_softmax(logits, -1)
            p, safe = lp.exp(), lp.masked_fill(~valid, 0.)
            if vqp:
                probs = q.detach()[idx].sigmoid()
                advantages = (probs - value.detach()[idx, None].sigmoid()).masked_fill(~valid, 0.)
                taken = advantages.gather(1, chosen[:, None]).squeeze(1)
                if q_totals is not None:
                    best, top = probs.masked_fill(~valid, -torch.inf).max(-1)
                    spread = best - probs.masked_fill(~valid, torch.inf).amin(-1)
                    agree = (top == logits.detach().masked_fill(~valid, -torch.inf).argmax(-1))
                    q_totals[2:5] += torch.stack((spread.sum() * 100, taken.abs().sum() * 100,
                                                  agree.sum()))
                    q_totals[5] += idx.numel()
                if a.q_actor_mode == "ppo_taken":
                    adv = torch.lerp(adv, a.q_adv_scale * taken, a.q_adv_mix)
            pg = -torch.minimum(ratio * adv, ratio.clamp(1 - a.clip_eps, 1 + a.clip_eps) * adv)
            if vqp and q_warmup:
                pg = torch.zeros_like(pg)
            elif vqp and a.q_actor_mode == "expected":
                expected = -a.q_adv_scale * (p * advantages).sum(-1)
                pg = torch.lerp(pg, expected, a.q_adv_mix)
            if a.kl_coef:
                ref = batch["ref_lp"][idx].masked_fill(~valid, 0.)
                kl = (p * (safe - ref)).sum(-1)
            else:
                kl = torch.zeros_like(pg)
            ent = -(p * safe).sum(-1)
            pol_sum = (pg + a.kl_coef * kl - a.ent_coef * ent).sum()
        approx = (ratio - 1) - log_ratio
        clip = ((ratio - 1).abs() > a.clip_eps).float()
        metrics = torch.stack([x.detach().sum() for x in (approx, kl, ent, clip, pg)])
    return pol_sum * pol_scale + (bce * vw).sum() + q_sum, metrics, value.detach().sigmoid()


class _StepLog:
    def __init__(self, path, total, started):
        self.path, self.total, self.started = path, total, started
        self.loss_sum = self.seen = 0
        if path is not None:
            try:
                path.write_text("", encoding="utf-8")
            except OSError as exc:
                self._disable(exc)

    def _disable(self, exc):
        with suppress(OSError, ValueError):
            print(f"Warning: disabling step log {self.path}: {exc}", file=sys.stderr)
        self.path = None

    def record(self, step, loss_sum, seen, lr, final=False):
        if self.path is None or seen == self.seen or (step % 5 and not final):
            return
        try:
            current = loss_sum.item()
            loss = (current - self.loss_sum) / (seen - self.seen)
            row = dict(step=step, loss=loss, total=self.total, lr=lr,
                       elapsed_s=time.perf_counter() - self.started)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.loss_sum, self.seen = current, seen
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            self._disable(exc)


def _epoch_groups(rows, a):
    random.shuffle(rows)
    batches = []
    bucket_size = 16384 if a.max_batch_tokens else 4096
    for i in range(0, len(rows), bucket_size):
        bucket = sorted(rows[i:i + bucket_size], key=length)
        if not a.max_batch_tokens:
            batches.extend(bucket[j:j + a.micro_batch] for j in range(0, len(bucket), a.micro_batch))
            continue
        cur = []
        for row in bucket:
            if cur and (len(cur) == a.micro_batch or (len(cur) + 1) * length(row) > a.max_batch_tokens):
                batches.append(cur)
                cur = []
            cur.append(row)
        batches.append(cur)
    random.shuffle(batches)
    if not a.max_batch_tokens:
        return [batches[i:i + a.grad_accum] for i in range(0, len(batches), a.grad_accum)]

    target = a.effective_batch or a.micro_batch * a.grad_accum
    groups, group, size = [], [], 0
    for batch in batches:
        group.append(batch)
        size += len(batch)
        if size >= target:
            groups.append(group)
            group, size = [], 0
    if group:
        groups.append(group)
    return groups


def _iteration_args(a, it):
    if a.kl_decay_iters <= 0:
        return a
    local = copy(a)
    local.kl_coef *= max(0., 1 - (it - 1) / a.kl_decay_iters)
    return local


def _step_lr(a, step, horizon):
    warmup = min(1., step / max(1, a.warmup_steps))
    if a.const_lr:
        return a.lr * warmup
    progress = min(1., max(0, step - a.warmup_steps) / max(1, horizon - a.warmup_steps))
    return warmup * (a.min_lr + (a.lr - a.min_lr) * (1 + math.cos(math.pi * progress)) / 2)


def _optimizer_state(a, it, cur, checkpoint_id):
    if it == 1:
        return {}
    state = json.loads((a.out_dir / "state.json").read_bytes())
    clock = dict(global_step=state["global_step"], lr_horizon=state["lr_horizon"])
    if not a.persistent_opt or state["rolled_back"]:
        return clock
    if not checkpoint_id or state["optimizer_id"] != checkpoint_id:
        raise ValueError("Current checkpoint does not match the committed optimizer")
    saved = torch.load(a.out_dir / "opt_state.pt", map_location="cpu", weights_only=True)
    if (saved["rl_iter"] != it - 1 or saved["checkpoint"] != str(cur)
            or saved["optimizer_id"] != checkpoint_id
            or any(saved[k] != v for k, v in clock.items())):
        raise ValueError("Optimizer state does not match the committed checkpoint")
    return saved


def train_iteration(model, rows, tok, a, step_log_path=None, replay_rows=None, it=1, logit_scale=1.0,
                    optimizer_state=None):
    if not rows:
        raise ValueError("No training rows")
    replay_rows = replay_rows or []
    all_rows = rows + replay_rows if replay_rows else rows
    pol_scale = len(all_rows) / max(len(rows), 1)
    started = time.perf_counter()
    if a.freeze_reader:
        model.reader.requires_grad_(False)
        model.build_card_cache(tok, allow_train=True)
    model.train()
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    decay = {m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)
             and m.weight.dim() >= 2}
    q_head = getattr(model, "q_head", None)
    q_params = set(q_head.parameters()) if q_head is not None else set()
    reader = set(model.reader.parameters()) - q_params
    other = set(params) - reader - q_params
    param_groups = []
    for members, scale in ((other, 1.0), (reader, a.reader_lr_scale), (q_params, a.q_lr_scale)):
        for use_decay, weight_decay in ((True, a.weight_decay), (False, 0.)):
            group_params = [p for p in params if p in members and (p in decay) == use_decay]
            if group_params:
                param_groups.append(dict(params=group_params, weight_decay=weight_decay, lr_scale=scale))
    opt = torch.optim.AdamW(param_groups, lr=a.lr, fused=(dev.type == "cuda"))
    if optimizer_state is None:
        optimizer_state = {}
    if a.persistent_opt and "optimizer" in optimizer_state:
        opt.load_state_dict(optimizer_state.pop("optimizer"))
    epochs = (_epoch_groups(all_rows, a) for _ in range(a.ppo_epochs))
    if a.max_batch_tokens:
        epochs = list(epochs)
        total = sum(map(len, epochs))
    else:
        total = a.ppo_epochs * math.ceil(len(all_rows) / (a.micro_batch * a.grad_accum))
    global_lr = a.persistent_opt or a.const_lr
    offset = optimizer_state.get("global_step", 0) if global_lr else 0
    horizon = optimizer_state.get("lr_horizon", total * a.iters) if global_lr else total
    step_log = _StepLog(step_log_path, total, started)
    steps = seen = count = stops = 0
    metric_dtype = torch.float32 if dev.type == "mps" else torch.float64
    sums = torch.zeros(5, device=dev, dtype=metric_dtype)
    # Extra sums keep visited-action metrics independent of microbatch composition.
    n_stats = len(ADV_STATS) + (3 if a.rl_algo == "self_search" else 0)
    adv_totals = sums.new_zeros(n_stats) if a.rl_algo not in PPO_ALGOS else None
    q_totals = sums.new_zeros(6) if a.rl_algo == "vqp" else None
    q_warmup = a.rl_algo == "vqp" and it <= a.q_warmup_iters
    early_stop = a.rl_algo in PPO_ALGOS and not q_warmup
    kl_idx = 1 if (a.rl_algo == "vqp" and a.q_actor_mode == "expected" and a.q_adv_mix >= 1.0 and a.kl_coef > 0) else 0
    loss_sum = torch.zeros((), device=dev, dtype=metric_dtype)
    predictions = []
    for groups in epochs:
        batches = [batch for group in groups for batch in group]
        prev_kl, prev_n = sums[kl_idx].clone(), count
        with closing(_prefetch(batches, tok, a, dev)) as prefetched:
            for group_num, group in enumerate(groups, 1):
                size = sum(map(len, group))
                opt.zero_grad(set_to_none=True)
                guard = early_stop and a.pre_update_kl_stop
                if guard:
                    group_kl, group_n = sums[0].clone(), count
                for _ in group:
                    batch = next(prefetched)
                    loss, metrics, values = ppo_loss(model, batch, a, pol_scale, adv_totals,
                                                     q_totals, q_warmup, logit_scale=logit_scale)
                    (loss / size).backward()
                    sums += metrics
                    count += batch["policy_idx"].numel()
                    loss_sum += loss.detach()
                    predictions.append(torch.stack((values, batch["target_v"], batch["row_kind"])))
                seen += size
                if guard and count > group_n and sums[0] - group_kl > 1.5 * a.target_kl * (count - group_n):
                    opt.zero_grad(set_to_none=True)
                    stops += 1
                    break
                steps += 1
                lr = _step_lr(a, offset + steps, horizon)
                for param_group in opt.param_groups:
                    param_group["lr"] = lr * param_group["lr_scale"]
                torch.nn.utils.clip_grad_norm_(params, a.grad_clip, error_if_nonfinite=True)
                opt.step()
                step_log.record(steps, loss_sum, seen, opt.param_groups[0]["lr"])
                if early_stop and group_num >= 20 and sums[kl_idx] - prev_kl > a.target_kl * (count - prev_n):
                    stops += 1
                    break
    step_log.record(steps, loss_sum, seen, opt.param_groups[0]["lr"], final=True)
    preds, labels, kinds = torch.cat(predictions, dim=1).cpu().numpy()
    names = ("approx_kl", "ref_kl", "entropy", "clip_frac", "pg")
    stats = dict(zip(names, (sums / max(count, 1)).tolist()))
    if q_totals is not None:
        raw, n, spread, absolute, agree, policies = q_totals.tolist()
        denom = max(1, policies)
        stats.update(q_bce=raw / max(1, n), q_spread_pp=spread / denom,
                     q_adv_abs_pp=absolute / denom, q_policy_agree=agree / denom)
    if adv_totals is not None:
        stats.update(zip(ADV_STATS, (adv_totals[:len(ADV_STATS)] / max(count, 1)).tolist()))
        if a.rl_algo == "self_search":
            sq, absolute, visits = adv_totals[-3:].tolist()
            if visits:
                stats.update(adv_mse=sq / visits, adv_mae_pp=100 * absolute / visits)
    if global_lr:
        stats.update(global_step=offset + steps, lr_horizon=horizon)
        if a.persistent_opt:
            optimizer_state["optimizer"] = opt.state_dict()
    stats.update(rows=len(rows), replay_rows=len(replay_rows), optimizer_steps=steps,
                 skipped_update=steps == 0, kl_coef=a.kl_coef,
                 early_stops=stops, loss=loss_sum.item() / seen,
                 turn0_auc=auc(preds[kinds == 1], labels[kinds == 1]),
                 eot_auc=auc(preds[kinds == 2], labels[kinds == 2]))
    wall = time.perf_counter() - started
    return dict(stats, train_wall_s=wall, train_steps_per_s=steps / wall)


def update(a, it, cur, pool, dest, device, rollout=None, executor=None):
    run_args = a
    a = _iteration_args(a, it)
    model, tok = load_v62(cur, None)
    cfg = model.config
    if a.rl_algo not in PPO_ALGOS and not getattr(cfg, "dueling_advantage", False):
        raise ValueError(f"--rl-algo {a.rl_algo} requires a checkpoint trained with --dueling-advantage")
    if cfg.version not in V622_VERSIONS:
        raise ValueError(cfg.version)
    if a.rl_algo == "vqp" and not getattr(cfg, "q_head", False):
        cfg = V622Config(**{**asdict(cfg), "q_head": True})
        upgraded = V622Model(cfg)
        missing, unexpected = upgraded.load_state_dict(model.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("q_head.") for k in missing), (missing, unexpected)
        if a.q_init_from_policy:
            upgraded.q_head.load_state_dict(upgraded.policy_head.state_dict())
            with torch.no_grad():
                scale = 3.0 if getattr(cfg, "dueling_advantage", False) else 1.0
                upgraded.q_head[-1].weight.mul_(scale)
                upgraded.q_head[-1].bias.mul_(scale)
        model = upgraded
    checkpoint = torch.load(cur, map_location="cpu", weights_only=False)
    source = checkpoint.get("tokenizer_path")
    checkpoint_id = checkpoint.get("rl_metrics", {}).get("optimizer_id")
    del checkpoint
    if source and not str(source).lstrip().startswith("{"):
        source = Path(source)
        source = str((source if source.is_file() else cur.parent / source).resolve())
    else:
        source = json.dumps(dict(merges=list(tok.ranks), cards=tok.card_tokens))
    files, stats = rollout if rollout is not None else collect_iteration(a, it, cur, pool, device.type)
    rows, encoding = extract_rl_rows(files, tok, cfg, a)
    stats.update(encoding, ref_wall_s=0.)
    logit_scale = effective_policy_logit_scale(cfg, a.policy_logit_scale)
    ref_temp = a.rollout_temp / logit_scale if a.ppo_temp_scale else 1.0
    if _need_ref(a) and a.ref_mode == "init":
        started = time.perf_counter()
        precompute_ref_logp(rows, tok, a.init_ckpt, device, rl_algo=a.rl_algo, temp=ref_temp)
        stats["ref_wall_s"] = time.perf_counter() - started
    search_rows = _search_replay(a, it, rows, tok)
    train_rows = rows + search_rows if search_rows else rows
    if _need_ref(a) and a.ref_mode == "cur":
        started = time.perf_counter()
        precompute_ref_logp(train_rows, tok, cur, device, rl_algo=a.rl_algo, temp=ref_temp)
        stats["ref_wall_s"] = time.perf_counter() - started
    stats["search_replay_rows"] = len(search_rows)
    if _refresh_gae(a):
        recompute_values(model.to(device), rows, tok, a)
    replay_rows = _value_replay(a, it, rows, tok)
    q_rows = _q_replay(a, it, rows, tok)
    stats["q_replay_rows"] = len(q_rows)
    replay_rows.extend(q_rows)
    pending = None
    if executor is not None and it < a.iters and not (a.out_dir / f"iter_{it + 1:02d}.pt").exists():
        pending = executor.submit(collect_iteration, run_args, it + 1, cur, list(pool), device.type)
    opt_state = _optimizer_state(a, it, cur, checkpoint_id) if a.persistent_opt or a.const_lr else {}
    stats.update(train_iteration(model.to(device), train_rows, tok, a, a.out_dir / f"steps_{it:02d}.jsonl",
                                 replay_rows=replay_rows, it=it, logit_scale=logit_scale,
                                 optimizer_state=opt_state))
    if a.persistent_opt:
        # Stage moments first. Until dest exists, the previous optimizer remains authoritative.
        stats["optimizer_id"] = os.urandom(16).hex()
        save(a.out_dir / "opt_state.pending.pt", dict(
            opt_state, checkpoint=str(dest), rl_iter=it, optimizer_id=stats["optimizer_id"],
            global_step=stats["global_step"], lr_horizon=stats["lr_horizon"]))
    save(dest, dict(version=cfg.version, config=asdict(cfg), model=model.cpu().state_dict(),
                    tokenizer_path=source, rl_iter=it, rl_metrics=stats))
    if a.persistent_opt:
        (a.out_dir / "opt_state.pending.pt").replace(a.out_dir / "opt_state.pt")
    del opt_state
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # Release rollout servers before evaluation starts its own servers.
    return pending.result() if pending is not None else None


def publish(src, dst):
    tmp = dst.with_suffix(".pt.tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def evaluate(a, it, ckpt, device_type="auto", stats=None):
    folder = a.out_dir / f"eval_iter_{it:02d}"
    v7 = a.eval_opp_preset == "v7"
    if v7:
        engine = a.eval_engine_dll or (a.engine_dll if a.engine_dll and goal60_eval.is_isolated_engine(a.engine_dll)
                                       else goal60_eval.V7_ENGINE)
        verify_v7(engine)
    else:
        opp = a.eval_opp_ckpt or (LEGACY if LEGACY.is_file() else a.legacy_opp_ckpt)
        if not opp or not opp.is_file():
            raise FileNotFoundError(opp or LEGACY)

    def _run_eval(mode, folder):
        if v7:
            flags = PURE if mode == "pure" else SEARCH_R12 if a.eval_exact_lethal else SEARCH_NO_LETHAL
            cmd = [PYTHON, EXP / "v62/goal60_eval.py", "--opp-preset", "v7", "--ckpt", ckpt,
                   "--engine-dll", engine, "--out-dir", folder, "--first", str(a.eval_first),
                   "--seeds", str(a.eval_seeds), "--primary-decks", a.eval_primary_decks,
                   "--decks-file", a.decks_file, "--cross-decks" if a.eval_cross_decks else "--no-cross-decks",
                   "--workers", str(a.eval_workers), "--local-slots", str(a.local_slots),
                   "--split-model-servers", f"{a.local_servers}:{a.local_servers}",
                   "--eval2x" if a.eval2x else "--no-eval2x",
                   "--v62-eot-mask-mode0", "legacy" if a.eot_mask else "none",
                   "--policy-logit-scale", str(a.eval_policy_logit_scale if mode == "search" else a.policy_logit_scale)]
            for flag in flags:
                cmd.extend(["--learner-flag", flag])
            if a.server_max_batch > 0:
                cmd.extend(["--server-max-batch", str(a.server_max_batch)])
            if a.server_coalesce_ms >= 0:
                cmd.extend(["--server-coalesce-ms", str(a.server_coalesce_ms)])
            sp.run(cmd, cwd=EXP, env=ENV, check=True)
            return float(json.loads((folder / "summary.json").read_bytes())["stats"]["overall"])
        flags = ["--mode", mode, "--v62-eot-mask" if a.eot_mask else "--no-v62-eot-mask"]
        if mode == "search":
            flags.extend(["--policy-logit-scale", str(a.eval_policy_logit_scale)])
            if a.eval_exact_lethal:
                flags.append("--exact-lethal")
        sp.run([PYTHON, EXP / "v62/eval_live.py", "eval-v6", "--ckpt", ckpt, *flags,
                *(["--zero-search"] if a.zero_search else []),
                *(["--opp-is-v62"] if a.eval_opp_is_v62 else []),
                *(["--use-q-head"] if a.eval_use_q_head else []),
                *(["--cross-decks"] if a.eval_cross_decks else []),
                "--opp-ckpt", opp, "--opp-mode", a.eval_opp_mode, "--device", device_type,
                *(["--server-max-batch", str(a.server_max_batch)] if a.server_max_batch > 0 else []),
                *(["--server-coalesce-ms", str(a.server_coalesce_ms)] if a.server_coalesce_ms >= 0 else []),
                "--primary-decks", a.eval_primary_decks,
                "--decks-file", a.decks_file,
                "--engine-dll", a.eval_engine_dll or a.engine_dll or (GAP / "engine/Experiment.dll"),
                "--out-dir", folder, "--first", str(a.eval_first), "--seeds", str(a.eval_seeds),
                "--workers", str(a.eval_workers), "--local-servers", str(a.local_servers),
                "--local-slots", str(a.local_slots)],
               cwd=EXP, env=ENV, check=True)
        result = json.loads((folder / "summary.json").read_bytes())
        if result.get("zero_search", False) is not a.zero_search:
            raise ValueError("Evaluation zero_search mismatch")
        return float(result["stats"]["overall"])

    if a.eval_mode != "both":
        return _run_eval(a.eval_mode, folder)
    pure = _run_eval("pure", folder)
    search = _run_eval("search", folder.with_name(folder.name + "_search"))
    if stats is not None:
        stats.update(eval_pure_overall=pure, eval_search_overall=search)
    return search


def prepare_state(a, state_path, log):
    out = a.out_dir
    resume = state_path.exists()
    state = json.loads(state_path.read_bytes()) if resume else None
    if a.engine_dll is None:
        v7 = a.v7_opp_frac or a.v7_pure_frac
        default_engine = goal60_eval.V7_ENGINE if v7 else RULES_ENGINE
        if resume:
            if state["settings"].get("engine_dll") == str(default_engine):
                if not default_engine.is_file():
                    raise FileNotFoundError(default_engine)
                a.engine_dll = default_engine
        elif v7 or (default_engine.is_file() and not any(out.iterdir())):
            a.engine_dll = default_engine
    settings = {k: str(v) for k, v in vars(a).items() if k not in ("iters", "keep_rollouts")}
    if resume:
        for key, default in RUN_DEFAULTS.items():
            state["settings"].setdefault(key, str(default))
        state["settings"].setdefault("zero_search", "False")
        state["settings"].setdefault("max_batch_tokens", "0")
        state["settings"].setdefault("rl_algo", "ppo")
        for key, default in Q_DEFAULTS.items():
            state["settings"].setdefault(key, str(default))
        state["settings"].setdefault("ppo_temp_scale", "False")
        state["settings"].setdefault("q_init_from_policy", "False")
        state["settings"].setdefault("q_dae_center", "False")
        state["settings"].setdefault("q_td_decay", "step")
        state["settings"].setdefault("q_cf_mc", "False")
        state["settings"].setdefault("eval_use_q_head", "False")
        state["settings"].setdefault("eot_mask", "False")
        state["settings"].setdefault("eval_mode", "pure")
        state["settings"].setdefault("eval_cross_decks", "False")
        state["settings"].setdefault("eval_exact_lethal", "False")
        state["settings"].setdefault("search_exact_lethal", "False")
        state["settings"].setdefault("search_ev_max_per_root", "-1")
        state["settings"].setdefault("search_ev_keep_policy_top", "None")
        state["settings"].setdefault("search_ev_fresh_worlds", "None")
        state["settings"].setdefault("ref_mode", "init")
        state["settings"].setdefault("reader_lr_scale", "1.0")
        state["settings"].setdefault("adv_loss_weight", "25.0")
        state["settings"].setdefault("adv_consist_coef", "0.05")
        state["settings"].setdefault("effective_batch", "0")
        state["settings"].setdefault("async_rollout", "False")
        state["settings"].setdefault("search_align_prior", "False")
        state["settings"].setdefault("gae_decay", "turn")
        state["settings"].setdefault("critic_lam", "-1.0")
        state["settings"].setdefault("eval_iters", "")
        state["settings"].setdefault("engine_dll", "None")
        state["settings"].setdefault("eval_engine_dll", "None")
        for name, default in SEARCH_DEFAULTS.items():
            state["settings"].setdefault(name, str(default))
        state["settings"].setdefault("eval_opp_ckpt", "None")
        state["settings"].setdefault("eval_opp_is_v62", "False")
        state["settings"].setdefault("pool_mode", "pure")
        state["settings"].setdefault("eval_opp_mode", "search")
        state["settings"].setdefault("eval_workers", "12")
        state["settings"].setdefault("server_max_batch", "0")
        state["settings"].setdefault("server_coalesce_ms", "-1.0")
        state["settings"].setdefault("value_window", "1")
        state["settings"].setdefault("search_replay_window", "1")
        state["settings"].setdefault("decks_file", DEFAULT_DECKS_FILE)
        state["settings"].setdefault("value_replay_step_frac", "0.3")
        state["settings"].setdefault("primary_decks", DEFAULT_PRIMARY_DECKS)
        state["settings"].setdefault("unbiased_value", settings["unbiased_value"])
        state["settings"].setdefault("eval_primary_decks", DEFAULT_PRIMARY_DECKS)
        if settings != state["settings"]:
            raise ValueError("Resume with the same settings or use a fresh output directory")
    else:
        if log.exists() or any(out.glob("iter_*.pt")):
            raise ValueError("Existing run without state.json")
        state = dict(settings=settings, rl_iter=0, pool=[], best_overall=a.baseline_overall,
                     cur_ckpt=str(a.init_ckpt), log_bytes=0)
        save_json(state_path, state)
    return state


def main():
    a = arguments()
    eval_iter_set = vars(a).pop("eval_iter_set")
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and torch.backends.mps.is_available():
        device = torch.device("mps")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.55 if a.async_rollout else 0.65)
    state_path, log = out / "state.json", out / "metrics.jsonl"
    state = prepare_state(a, state_path, log)
    best = out / "best.pt"
    if not best.exists():
        publish(a.init_ckpt, best)
    # The state commit owns the log prefix. Replay any interrupted gate from its immutable checkpoint.
    with log.open("a+b") as stream:
        if stream.tell() < state["log_bytes"]:
            raise ValueError("Truncated metrics log")
        stream.truncate(state["log_bytes"])
    executor = ThreadPoolExecutor(max_workers=1) if a.async_rollout else None
    try:
        _run_iterations(a, state, eval_iter_set, device, executor)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)


def _prune_checkpoints(out, state, dest):
    keep = {Path(path).resolve() for path in [*state["pool"], state["cur_ckpt"], dest]}
    for path in out.glob("iter_*.pt"):
        if re.fullmatch(r"iter_\d+\.pt", path.name) and path.resolve() not in keep:
            path.unlink(missing_ok=True)


def _run_iterations(a, state, eval_iter_set, device, executor):
    out = a.out_dir
    state_path, log, best = out / "state.json", out / "metrics.jsonl", out / "best.pt"
    rollout = None
    opt_path = out / "opt_state.pt"
    if a.persistent_opt and state.get("rolled_back"):
        opt_path.unlink(missing_ok=True)
    for it in range(state["rl_iter"] + 1, a.iters + 1):
        random.seed(a.seed + it)
        torch.manual_seed(a.seed + it)
        cur = Path(state["cur_ckpt"])
        dest = out / f"iter_{it:02d}.pt"
        if not dest.exists():
            rollout = update(a, it, cur, state["pool"], dest, device, rollout, executor)
        else:
            rollout = None
        stats = torch.load(dest, map_location="cpu", weights_only=False)["rl_metrics"]
        if stats.get("zero_search", False) is not a.zero_search:
            raise ValueError("Iteration zero_search mismatch")
        if a.persistent_opt:
            # A crash between checkpoint publication and the optimizer rename leaves both files.
            pending = out / "opt_state.pending.pt"
            if pending.exists():
                staged = torch.load(pending, map_location="cpu", weights_only=True)
                if (staged["optimizer_id"] != stats["optimizer_id"] or staged["rl_iter"] != it
                        or staged["checkpoint"] != str(dest)):
                    raise ValueError("Staged optimizer does not match the interrupted checkpoint")
                del staged
                pending.replace(opt_path)
            state["optimizer_id"] = stats["optimizer_id"]
        if a.persistent_opt or a.const_lr:
            state.update(global_step=stats["global_step"], lr_horizon=stats["lr_horizon"])
        publish(dest, out / "latest.pt")
        promoted = rolled_back = False
        scheduled = (it in eval_iter_set if eval_iter_set
                     else a.eval_every > 0 and it % a.eval_every == 0)
        if a.eval_seeds > 0 and scheduled:
            score = stats["overall"] = evaluate(a, it, dest, device.type, stats=stats)
            if score > state["best_overall"]:
                promoted = True
                publish(dest, best)
                state["best_overall"] = score
            elif score < state["best_overall"] - a.rollback_margin:
                rolled_back = True
        state["cur_ckpt"] = str(best if rolled_back else dest)
        stats.update(best_overall=state["best_overall"], rolled_back=rolled_back)
        if promoted or it % a.pool_every == 0:
            state["pool"] = [*state["pool"], str(dest)][-a.pool_size:]
        if a.persistent_opt or a.const_lr:
            state["rolled_back"] = rolled_back
            if rolled_back:
                state.pop("optimizer_id", None)
        line = json.dumps(dict(rl_iter=it, promoted=promoted, **stats), allow_nan=False)
        with log.open("ab") as stream:
            stream.write((line + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
            state.update(rl_iter=it, log_bytes=stream.tell())
        save_json(state_path, state)
        if a.persistent_opt and rolled_back:
            opt_path.unlink(missing_ok=True)
        if a.prune_old_ckpts:
            _prune_checkpoints(out, state, dest)
        print(line, flush=True)
        if not a.keep_rollouts:
            folder = out / f"rollout_{it:02d}"
            first = a.start_seed + (it - 1) * a.seeds_per_iter
            for kind, size in rollout_blocks(a):
                for s in range(first, first + size, a.shard_seeds):
                    (folder / f"{kind}-{s}.jsonl").unlink(missing_ok=True)
                    if a.zero_search:
                        (folder / f"{kind}-{s}.zero.json").unlink(missing_ok=True)
                first += size


if __name__ == "__main__":
    main()
