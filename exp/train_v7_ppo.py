"""Train StonePPO with offline behavior cloning or paired online PPO rollouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from eval_autostone import check_seed_args
from train_meta_net import BOARD_V5_FIELDS, HAND_V5_FIELDS, effect_attributes
from train_unistone import (
    ACTION_TYPES, BOARD_V63_FIELDS, SOURCE_ZONES, TARGET_ZONES, PreLNBlock, iter_games,
)
from v7_card_text_emb import read_catalog
from v6_rl_gpu_server import rpc


HAND_ATTR_DIM, BOARD_ATTR_DIM, EFFECT_ATTR_DIM = 9, 20, 10
GLOBAL_RULES_DIM, DENSE_SIZE, ACTION_DIM = 20, 84, 14
HAND_FIELDS = ("Cost", "CostDelta", "Playable", *HAND_V5_FIELDS)
BOARD_FIELDS = ("Atk", "Hp", "Taunt", "Shield", "Frozen", "Deathrattle", "IsLoc",
                *BOARD_V5_FIELDS, *BOARD_V63_FIELDS)
ZONES = (("Hand", HAND_ATTR_DIM), ("OwnBoard", BOARD_ATTR_DIM), ("EnemyBoard", BOARD_ATTR_DIM),
         ("OwnEffects", EFFECT_ATTR_DIM), ("EnemyEffects", EFFECT_ATTR_DIM))
COUNT_GROUPS = ("OwnDeck", "OppPlayed")
ACTION_TYPES = {**ACTION_TYPES, "ACTIVATE_LOCATION": 8, "PREPARE_CARD": 9}
LEGACY_POSITION = re.compile(r":p(-?\d+)$")


@dataclass(frozen=True)
class Architecture:
    emb_dim: int = 64
    d_model: int = 128
    n_heads: int = 4
    ffn_dim: int = 256
    layers: int = 3
    policy_hidden: int = 128
    value_hidden: int = 64
    ln_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self):
        if min(self.emb_dim, self.d_model, self.n_heads, self.ffn_dim, self.layers,
               self.policy_hidden, self.value_hidden) < 1:
            raise ValueError("Architecture dimensions must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")
        if self.d_model % self.n_heads or not math.isfinite(self.ln_eps) or self.ln_eps <= 0:
            raise ValueError("DModel must be divisible by NHeads and LnEps must be finite and positive")


class V7StoneNet(nn.Module):
    def __init__(self, vocab_size, config=Architecture(), semantic=None):
        super().__init__()
        self.config = config
        e, d, p, v = config.emb_dim, config.d_model, config.policy_hidden, config.value_hidden
        self.card_emb = nn.Embedding(vocab_size, e)
        nn.init.normal_(self.card_emb.weight, std=0.02)
        if semantic is not None:
            if semantic.ndim != 2 or semantic.shape[0] != vocab_size:
                raise ValueError("Card text embedding matrix does not match the vocabulary")
            text_dim = semantic.shape[1]
            if not 0 < text_dim <= e:
                raise ValueError(f"Card text dimension {text_dim} must fit embedding width {e}")
            with torch.no_grad():
                self.card_emb.weight[:, :text_dim].copy_(torch.as_tensor(semantic))
        self.hand_attr = nn.Linear(HAND_ATTR_DIM, e)
        self.board_attr = nn.Linear(BOARD_ATTR_DIM, e)
        self.effect_attr = nn.Linear(EFFECT_ATTR_DIM, e)
        self.cls_proj = nn.Linear(DENSE_SIZE + len(COUNT_GROUPS) * e, d)
        self.tok_proj = nn.Linear(e, d)
        self.zone_emb = nn.Embedding(6, d)
        self.blocks = nn.ModuleList(PreLNBlock(d, config.n_heads, config.ffn_dim, dropout=config.dropout)
                                    for _ in range(config.layers))
        for block in self.blocks:
            block.ln1.eps = block.ln2.eps = config.ln_eps
        self.ln_out = nn.LayerNorm(d, eps=config.ln_eps)
        self.val_fc1 = nn.Linear(d, v)
        self.val_fc2 = nn.Linear(v, 1)
        self.pol_act = nn.Linear(ACTION_DIM + 2 * d, p)
        self.pol_head1 = nn.Linear(d + p, p)
        self.pol_head2 = nn.Linear(p, 1)
        self.head_dropout = nn.Dropout(config.dropout) if config.dropout else nn.Identity()
        self.register_buffer("dense_mean", torch.zeros(DENSE_SIZE))
        self.register_buffer("dense_std", torch.ones(DENSE_SIZE))

    def encode(self, dense, groups, counts):
        projections = (self.hand_attr, self.board_attr, self.board_attr, self.effect_attr, self.effect_attr)
        normalized = (dense - self.dense_mean) / self.dense_std
        means = [(self.card_emb(ids) * weights[..., None]).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1)
                 for ids, weights in counts]
        cls_input = torch.cat((normalized, *means), dim=-1)
        tokens = [(self.cls_proj(cls_input) + self.zone_emb.weight[0]).unsqueeze(1)]
        masks = [torch.ones_like(dense[:, :1], dtype=torch.bool)]
        for zone, (projection, (ids, attrs, valid)) in enumerate(zip(projections, groups), 1):
            tokens.append(self.tok_proj(self.card_emb(ids) + projection(attrs)) + self.zone_emb.weight[zone])
            masks.append(valid)
        x, valid = torch.cat(tokens, dim=1), torch.cat(masks, dim=1)
        for block in self.blocks:
            x = block(x, valid)
        return self.ln_out(x)

    def forward(self, dense, groups, counts, actions=None):
        context = self.encode(dense, groups, counts)
        cls = context[:, 0]
        value = self.val_fc2(self.head_dropout(F.relu(self.val_fc1(cls)))).squeeze(-1)
        if actions is None:
            return value, None
        ids, positions, present, features, valid = actions
        rows = torch.arange(len(dense), device=dense.device)[:, None, None]
        matched = context[rows, positions]
        fallback = self.tok_proj(self.card_emb(ids))
        pointers = torch.where(positions[..., None] > 0, matched, fallback)
        source, target = pointers.masked_fill(~present[..., None], 0.0).unbind(dim=2)
        action = self.head_dropout(F.relu(self.pol_act(torch.cat((features, source, target), dim=-1))))
        joint = torch.cat((cls[:, None].expand(-1, action.size(1), -1), action), dim=-1)
        hidden = self.head_dropout(F.relu(self.pol_head1(joint)))
        logits = self.pol_head2(hidden).squeeze(-1)
        return value, logits.masked_fill(~valid, -torch.inf)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def forward_model(model, inputs, bf16):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext():
        value, logits = model(*inputs)
    return value.float(), logits.float() if logits is not None else None


def dense_features(sample):
    rules = sample.get("GlobalRules20")
    if rules is None:
        rules = sample.get("GlobalRules12", sample.get("GlobalRules"))
    dense = sample["Dense64"]
    if len(dense) != 64:
        raise ValueError("A StonePPO sample must provide 64 dense features")
    if rules is None:
        rules = [1.0, 1.0, *np.clip(np.asarray(dense[21:23]) / 3, 0, 2)]
    rules = rules[:GLOBAL_RULES_DIM]
    values = np.asarray([*dense, *rules, *([0.0] * (GLOBAL_RULES_DIM - len(rules)))], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite dense feature")
    return values


def position(entry):
    if entry.get("Position") is not None:
        return int(entry["Position"])
    match = LEGACY_POSITION.search(entry.get("ActionKey") or "")
    return int(match[1]) if match else -1


def targets_hero(entry, hero_ids):
    target = entry.get("TargetCardId")
    return bool(entry.get("TargetIsHero", target in hero_ids))


def action_features(entry, hero_ids, own_board):
    vector = np.zeros(ACTION_DIM, dtype=np.float32)
    action_type = ACTION_TYPES.get(entry.get("ActionType"), 9)
    vector[action_type] = 1.0
    vector[13] = targets_hero(entry, hero_ids)
    vector[10] = bool(entry.get("TargetCardId")) or bool(vector[13])
    choice = int(entry.get("ChooseOne", -1))
    vector[11] = (choice + 1) / 4 if choice >= 0 else 0
    if action_type == 0 and own_board:
        vector[12] = max(0, position(entry)) / 7
    return vector


def pack(samples, policies, vocab, hero_ids, device):
    def tensor(array):
        return torch.from_numpy(array).to(device)

    batch_size = len(samples)
    dense = tensor(np.stack([dense_features(sample) for sample in samples]))
    groups, starts = [], {}
    token_start = 1
    for zone, width in ZONES:
        rows = [sample.get(zone) or [] for sample in samples]
        length = max(map(len, rows))
        shape = (batch_size, length)
        starts[zone] = token_start
        token_start += length
        ids = np.zeros(shape, dtype=np.int64)
        attrs = np.zeros((*shape, width), dtype=np.float32)
        valid = np.zeros(shape, dtype=bool)
        for i, atoms in enumerate(rows):
            for j, atom in enumerate(atoms):
                ids[i, j] = vocab.get(atom.get("Id"), 0)
                if zone.endswith("Effects"):
                    attrs[i, j] = effect_attributes(atom, EFFECT_ATTR_DIM - 2)
                else:
                    fields = HAND_FIELDS if zone == "Hand" else BOARD_FIELDS
                    attrs[i, j] = [atom.get(key, 0.0) for key in fields]
                valid[i, j] = True
        groups.append(tuple(map(tensor, (ids, attrs, valid))))
    counts = []
    for key in COUNT_GROUPS:
        rows = [sample.get(key) or [] for sample in samples]
        shape = (batch_size, max(map(len, rows)))
        ids = np.zeros(shape, dtype=np.int64)
        weights = np.zeros(shape, dtype=np.float32)
        for i, atoms in enumerate(rows):
            for j, atom in enumerate(atoms):
                ids[i, j] = vocab.get(atom.get("Id"), 0)
                weights[i, j] = max(0, atom.get("Count", 0))
        counts.append(tuple(map(tensor, (ids, weights))))
    if policies is None:
        return dense, groups, counts, None

    shape = (batch_size, max(map(len, policies)))
    ids = np.zeros((*shape, 2), dtype=np.int64)
    positions = np.zeros_like(ids)
    present = np.zeros_like(ids, dtype=bool)
    features = np.zeros((*shape, ACTION_DIM), dtype=np.float32)
    valid = np.zeros(shape, dtype=bool)
    for i, (sample, policy) in enumerate(zip(samples, policies)):
        lookups = []
        # Compare raw card IDs before mapping to <UNK>.
        for order in (SOURCE_ZONES, TARGET_ZONES):
            lookup = {}
            for zone in order:
                for j, atom in enumerate(sample.get(zone) or [], starts[zone]):
                    lookup.setdefault(atom.get("Id"), j)
            lookups.append(lookup)
        for j, entry in enumerate(policy):
            valid[i, j] = True
            features[i, j] = action_features(entry, hero_ids, bool(sample.get("OwnBoard")))
            for side, key in enumerate(("SourceCardId", "TargetCardId")):
                card = entry.get(key)
                if card:
                    ids[i, j, side] = vocab.get(card, 0)
                    positions[i, j, side] = lookups[side].get(card, 0)
                    present[i, j, side] = True
    return dense, groups, counts, tuple(map(tensor, (ids, positions, present, features, valid)))


def write_json(path, obj, *, indent=None):
    path.write_text(json.dumps(obj, allow_nan=False, indent=indent) + "\n", encoding="utf-8")


def export_model(model, vocab, path):
    def flat(tensor):
        return tensor.detach().cpu().reshape(-1).tolist()

    def weights(module, linear, norms=(), scalars=()):
        obj = {}
        for prefix, name in linear:
            layer = getattr(module, name)
            obj[prefix + "W"] = flat(layer.weight)
            obj[prefix + "B"] = float(layer.bias.item()) if prefix in scalars else flat(layer.bias)
        for prefix, name in norms:
            layer = getattr(module, name)
            obj[prefix + "Gamma"], obj[prefix + "Beta"] = flat(layer.weight), flat(layer.bias)
        return obj

    config = model.config
    obj = {
        "EmbDim": config.emb_dim, "DModel": config.d_model, "NHeads": config.n_heads,
        "FfnDim": config.ffn_dim, "Layers": config.layers, "PolicyHidden": config.policy_hidden,
        "ValueHidden": config.value_hidden, "LnEps": config.ln_eps, "HandAttrDim": HAND_ATTR_DIM,
        "BoardAttrDim": BOARD_ATTR_DIM, "EffectAttrDim": EFFECT_ATTR_DIM, "GlobalRulesDim": GLOBAL_RULES_DIM,
        "ActionDim": ACTION_DIM, "DenseSize": DENSE_SIZE, "Vocab": vocab,
        "CardEmb": flat(model.card_emb.weight), "ZoneEmb": flat(model.zone_emb.weight),
        "DenseMean": flat(model.dense_mean), "DenseStd": flat(model.dense_std),
        "Blocks": [weights(block, (("Qkv", "qkv"), ("Out", "out"), ("Ffn1", "ffn1"), ("Ffn2", "ffn2")),
                           (("Ln1", "ln1"), ("Ln2", "ln2"))) for block in model.blocks],
    }
    obj.update(weights(model, (
        ("HandAttr", "hand_attr"), ("BoardAttr", "board_attr"), ("EffectAttr", "effect_attr"),
        ("ClsProj", "cls_proj"), ("TokProj", "tok_proj"), ("ValFc1", "val_fc1"), ("ValFc2", "val_fc2"),
        ("PolAct", "pol_act"), ("PolHead1", "pol_head1"), ("PolHead2", "pol_head2"),
    ), (("LnOut", "ln_out"),), ("ValFc2", "PolHead2")))
    write_json(path, obj)


def save_checkpoint(path, model, vocab, hero_ids):
    temporary = path.with_suffix(".pt.tmp")
    try:
        torch.save({"architecture": asdict(model.config), "model": model.state_dict(),
                    "vocab": vocab, "hero_ids": sorted(hero_ids)}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_bc_games(dirs, weights, root):
    games = []
    for game, weight, is_train in iter_games(dirs, weights):
        rows = []
        for sample in game.get("Samples") or []:
            if root:
                if len(sample.get("MctsPolicy") or []) < 2:
                    continue
            elif sample.get("IsRoot") or int(sample["Turn"]) < 0:
                continue
            winner, seat = int(game["Winner"]), int(sample["Seat"])
            outcome = (1 + result_for_seat(winner, seat)) / 2
            rows.append((sample, outcome, weight))
        if rows:
            games.append((int(game["Seed"]), is_train, rows))
    if dirs and not games:
        raise ValueError(f"No valid rows in the {'Root Policy' if root else 'EOT'} datasets")
    return games


def iter_expert_games(dirs, weights):
    for i, directory in enumerate(dirs):
        weight = weights[i] if i < len(weights) else 1.0
        merged = directory / "games.jsonl"
        paths = [merged] if merged.is_file() else sorted(directory.glob("shard-*.jsonl"))
        if not paths:
            raise ValueError(f"No games.jsonl or shard-*.jsonl in {directory}")
        for path in paths:
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    game = json.loads(line)
                    if game.get("Winner") in (0, 1, 2):
                        yield game, weight


def expert_game_steps(game, weight):
    for step in game.get("Steps") or []:
        if not isinstance(step, dict):
            continue
        actions, chosen = step.get("Actions"), step.get("ChosenIdx")
        sample, seat = step.get("MetaSample"), step.get("Seat")
        if (not isinstance(actions, list) or len(actions) < 2
                or type(chosen) is not int or not 0 <= chosen < len(actions)
                or not isinstance(sample, dict) or seat not in (1, 2)):
            continue
        outcome = (1 + result_for_seat(game["Winner"], seat)) / 2
        yield sample, actions, chosen, outcome, weight


def iter_expert_steps(dirs, weights=()):
    for game, weight in iter_expert_games(dirs, weights):
        yield from expert_game_steps(game, weight)


def load_expert_bc_games(dirs, weights):
    games = []
    for game, weight in iter_expert_games(dirs, weights):
        rows = []
        for sample, actions, chosen, outcome, weight in expert_game_steps(game, weight):
            for j, action in enumerate(actions):
                action["Prob"] = float(j == chosen)
            sample["MctsPolicy"] = actions
            rows.append((sample, outcome, weight))
        if rows:
            try:
                seed = int(game["Seed"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("Expert games need a valid Seed for the BC holdout split") from error
            games.append((seed, seed % 20 != 0, rows))
    if dirs and not games:
        raise ValueError("No valid decision steps in the expert datasets")
    return games


def split_bc_games(*streams):
    # A holdout decision in either format applies to every occurrence of that seed.
    held_out = {seed for games in streams for seed, is_train, _ in games if not is_train}
    for games in streams:
        train, val = [], []
        for seed, _, rows in games:
            (val if seed in held_out else train).extend(rows)
        yield train, val


def result_for_seat(winner, seat):
    return 0 if winner == 0 else 1 if winner == seat else -1


def init_vocab(embeddings, row_sets, catalog, text_dim):
    ids = set(embeddings) | set(catalog)
    for rows in row_sets:
        for sample, _, _ in rows:
            for zone, _ in ZONES:
                ids.update(atom.get("Id") for atom in sample.get(zone) or [])
            for key in COUNT_GROUPS:
                ids.update(atom.get("Id") for atom in sample.get(key) or [])
            for action in sample.get("MctsPolicy") or []:
                ids.update(action.get(key) for key in ("SourceCardId", "TargetCardId"))
    ids.difference_update((None, "", "<UNK>"))
    vocab = {card_id: i for i, card_id in enumerate(("<UNK>", *sorted(ids)))}
    semantic = np.zeros((len(vocab), text_dim), dtype=np.float32)
    for card_id, vector in embeddings.items():
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (text_dim,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid semantic vector for {card_id}")
        semantic[vocab[card_id]] = vector
    return vocab, semantic


def minibatches(size, batch_size, rng):
    order = rng.permutation(size)
    for start in range(0, size, batch_size):
        yield order[start:start + batch_size]


def policy_distribution(entries):
    counts = np.asarray([float(entry.get("Prob", 0)) for entry in entries], dtype=np.float32)
    counts[~np.isfinite(counts) | (counts < 0)] = 0
    mass = counts.sum(dtype=np.float64)
    return counts / mass if mass > 0 else np.full(len(entries), 1 / len(entries), dtype=np.float32)


def bc_log_weights(rows, awr_beta=0.0):
    outcomes = np.asarray([outcome for _, outcome, _ in rows], dtype=np.float64)
    weights = np.asarray([weight for _, _, weight in rows], dtype=np.float64)
    # A draw is the baseline for the offline advantage.
    return np.log(weights) + awr_beta * (outcomes - 0.5)


def bc_batch_weights(log_weights, device):
    weights = np.exp(log_weights - log_weights.max()).astype(np.float32)
    weight = torch.as_tensor(weights, device=device)
    return weight / weight.mean().clamp_min(1e-6)


def bc_batch_metrics(model, rows, vocab, hero_ids, device, bf16, *, policy, label_smoothing=0.0):
    samples, outcomes, _ = zip(*rows)
    policies = [sample["MctsPolicy"] for sample in samples] if policy else None
    inputs = pack(samples, policies, vocab, hero_ids, device)
    value, scores = forward_model(model, inputs, bf16)
    if not policy:
        outcome = torch.tensor(outcomes, dtype=torch.float32, device=device)
        per_row = F.binary_cross_entropy_with_logits(value, outcome, reduction="none")
        return per_row, per_row, None

    mask = inputs[-1][-1]
    target = np.zeros(mask.shape, dtype=np.float32)
    for i, entries in enumerate(policies):
        target[i, :len(entries)] = policy_distribution(entries)
    target = torch.from_numpy(target).to(device)
    log_prob = scores.log_softmax(dim=-1).masked_fill(~mask, 0.0)
    ce = -(target * log_prob).sum(dim=-1)
    objective = ce
    if label_smoothing:
        uniform_ce = -log_prob.sum(dim=-1) / mask.sum(dim=-1)
        objective = ce.lerp(uniform_ce, label_smoothing)
    correct = None if model.training else scores.argmax(dim=-1) == target.argmax(dim=-1)
    return objective, ce, correct


@torch.inference_mode()
def evaluate_bc(model, value_rows, root_rows, expert_rows, vocab, hero_ids, batch_size, device, bf16):
    model.eval()
    metrics = {}
    for name, rows in (("value", value_rows), ("root", root_rows), ("expert", expert_rows)):
        if not rows:
            continue
        policy = name != "value"
        totals = torch.zeros(2, device=device)
        for start in range(0, len(rows), batch_size):
            _, loss, correct = bc_batch_metrics(
                model, rows[start:start + batch_size], vocab, hero_ids, device, bf16, policy=policy)
            totals[0] += loss.sum()
            if policy:
                totals[1] += correct.sum()
        metrics[name] = (totals / len(rows)).tolist()
    val_ce, val_top1 = metrics["expert" if expert_rows else "root"]
    result = {"val_vf": metrics["value"][0], "val_ce": val_ce, "val_top1": val_top1}
    if root_rows and expert_rows:
        result["val_root_ce"], result["val_root_top1"] = metrics["root"]
    return result


@torch.inference_mode()
def export_verification(model, vocab, hero_ids, samples, out, device):
    model.eval()
    values, logits = [], []
    with (out / "verify-samples.jsonl").open("w", encoding="utf-8") as stream:
        for sample in samples:
            actions = []
            for entry in sample.get("MctsPolicy") or []:
                action = {key: value if not isinstance(value, float) or math.isfinite(value) else 0.0
                          for key, value in entry.items()}
                action.setdefault("ChooseOne", -1)
                action["Position"] = position(entry)
                action["TargetIsHero"] = targets_hero(entry, hero_ids)
                actions.append(action)
            sample = {**sample, "GlobalRules12": dense_features(sample)[64:].tolist()}
            sample.pop("MctsPolicy", None)
            value, policy = model(*pack([sample], [actions] if actions else None, vocab, hero_ids, device))
            values.append(float(value.item()))
            logits.append(policy[0].tolist() if actions else [])
            stream.write(json.dumps({"Sample": sample, "Actions": actions}, allow_nan=False) + "\n")
    write_json(out / "verify-refs.json", {"ValueLogits": values, "PolicyLogits": logits})


def train_bc(args, device, rng):
    (eot, val_eot), (root, val_root), (expert, val_expert) = split_bc_games(
        load_bc_games(args.eot_dirs or [], args.eot_weights, root=False),
        load_bc_games(args.root_dirs or [], args.root_weights, root=True),
        load_expert_bc_games(args.expert_dirs or [], args.expert_weights),
    )
    policy_source = "expert" if args.expert_dirs else "root"
    if not (val_expert if args.expert_dirs else val_root):
        holdout = "0" if args.expert_dirs else "17, 18 or 19"
        raise ValueError(f"No held-out {policy_source} policy rows; include games with Seed % 20 of {holdout}")
    row_info = (f"eot={len(eot)} root={len(root)} expert={len(expert)} "
                f"val_eot={len(val_eot)} val_root={len(val_root)} val_expert={len(val_expert)}")
    verify_rows = [rows[:50] for rows in (val_eot or eot, val_root or root, val_expert)]
    eot.extend(expert)
    root.extend(expert)
    if not eot or not root:
        raise ValueError("BC requires training rows for both value and policy after the game holdout split")
    val_value = val_eot + val_expert or val_root
    with args.card_text_emb.open(encoding="utf-8-sig") as stream:
        embedding_file = json.load(stream)
    text_dim = embedding_file["dim"]
    if type(text_dim) is not int or not 0 < text_dim <= args.architecture.emb_dim:
        raise ValueError(f"Card text dimension {text_dim} must fit --emb-dim={args.architecture.emb_dim}")
    catalog_path = args.card_catalog or args.card_text_emb.with_name("card_catalog.json")
    if not args.card_catalog and not catalog_path.is_file():
        catalog_path = args.card_text_emb.parent.parent / "v7-assets" / "card_catalog.json"
    catalog = read_catalog(catalog_path) if args.card_catalog or catalog_path.is_file() else {}
    hero_ids = {card_id for card_id, card in catalog.items()
                if str(card.get("Type", card.get("CardType"))).upper() in ("HERO", "3")}
    vocab, semantic = init_vocab(embedding_file["embeddings"], (eot, root), catalog, text_dim)
    model = V7StoneNet(len(vocab), args.architecture, semantic).to(device)
    params = parameter_count(model)
    print(f"params={params / 1e6:.2f}M", flush=True)
    bf16 = args.bf16 and device.type == "cuda"
    dense = np.stack([dense_features(sample) for sample, _, _ in eot])
    scale = np.maximum(dense.std(axis=0), 1e-3)
    scale[64:] = np.maximum(scale[64:], 0.5)
    model.dense_mean.copy_(torch.as_tensor(dense.mean(axis=0), device=device))
    model.dense_std.copy_(torch.as_tensor(scale, device=device))
    del dense
    train_streams = (eot, root)
    stream_weights = (bc_log_weights(eot), bc_log_weights(root, args.awr_beta))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - 1), eta_min=args.lr_end)
    checkpoint = args.out / "v7-bc.pt"
    history = []
    best = None
    print(f"bc device={device} {row_info} val_policy_source={policy_source} vocab={len(vocab)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        # Shuffle stream batches together so neither objective is left until the end of the epoch.
        batches = [(kind, index) for kind, rows in enumerate(train_streams)
                   for index in minibatches(len(rows), args.batch, rng)]
        rng.shuffle(batches)
        totals = torch.zeros(2, device=device)
        for kind, index in batches:
            rows = [train_streams[kind][i] for i in index]
            weight = bc_batch_weights(stream_weights[kind][index], device)
            objective, raw_loss, _ = bc_batch_metrics(
                model, rows, vocab, hero_ids, device, bf16,
                policy=bool(kind), label_smoothing=args.label_smoothing)
            loss = (objective * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            totals[kind] += raw_loss.detach().sum()
        train_vf, train_ce = (totals / torch.tensor([len(eot), len(root)], device=device)).tolist()
        val = evaluate_bc(model, val_value, val_root, val_expert, vocab, hero_ids, args.batch, device, bf16)
        if not all(map(math.isfinite, val.values())):
            raise ValueError(f"Nonfinite BC validation metrics at epoch {epoch}")
        metrics = {"epoch": epoch, "lr": lr, "train_vf": train_vf, "train_ce": train_ce, **val}
        history.append(metrics)
        print("bc epoch={epoch} lr={lr:.6g} train_vf={train_vf:.6f} train_ce={train_ce:.6f} "
              "val_vf={val_vf:.6f} val_ce={val_ce:.6f} val_top1={val_top1:.6f}".format(**metrics), flush=True)
        if best is None or metrics["val_ce"] < best["val_ce"]:
            save_checkpoint(checkpoint, model, vocab, hero_ids)
            best = metrics
        if epoch < args.epochs:
            scheduler.step()
    write_json(args.out / "bc-summary.json", {
        "best_epoch": best["epoch"], "params": params, "best_val_ce": best["val_ce"],
        "best_val_top1": best["val_top1"], "best_val_vf": best["val_vf"],
        "val_policy_source": policy_source, "history": history,
    }, indent=2)
    if not args.skip_json_export:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
        export_model(model, vocab, args.out / "v7-bc.json")
        verify = [sample for rows in verify_rows for sample, _, _ in rows]
        export_verification(model, vocab, hero_ids, verify, args.out, device)


@dataclass(frozen=True)
class RolloutJob:
    first: int
    seeds: int
    opponent: Path | str | None
    shard: Path


def rollout_jobs(args, iteration, pool, temp, rng):
    count = args.seeds_per_iter
    first = args.first_seed + (iteration - 1) * count
    v6_seeds = math.floor(count * args.opp_v6fast_frac + 0.5)
    count -= v6_seeds
    # At least one pair goes to each matchup when there are enough seeds.
    if count > 1:
        historical = count // 2
    elif count == 1:
        historical = int(iteration % 2 == 0)
    else:
        historical = 0
    modes = [(count - historical, False), (historical, True)]
    min_slots = 3 if args.golden_frac > 0 and count >= 3 else sum(n > 0 for n, _ in modes)
    slots = max(min_slots, min(args.procs, count))
    jobs = []
    for seeds, vs_pool in modes:
        if not seeds:
            continue
        if historical and historical < count:
            part = max(1, slots // 2) if vs_pool else slots - max(1, slots // 2)
        else:
            part = slots
        part = min(seeds, part)
        opponents = rng.sample(pool, min(len(pool), part)) if vs_pool else [None]
        for j in range(part):
            size = seeds // part + (j < seeds % part)
            jobs.append(RolloutJob(first, size, opponents[j % len(opponents)],
                                   temp / f"rollout-{len(jobs)}.jsonl"))
            first += size
    if jobs and args.golden_frac > 0:
        golden_count = max(1, math.floor(len(jobs) * args.golden_frac + 0.5))
        candidates = range(len(jobs))
        if len(jobs) - golden_count >= 2:
            # Keep the first self-play shard and the last historical shard.
            candidates = range(1, len(jobs) - 1)
        for j in range(golden_count):
            index = candidates[(iteration - 1 + j * len(candidates) // golden_count) % len(candidates)]
            jobs[index] = replace(jobs[index], opponent="golden")
    if v6_seeds:
        parts = min(v6_seeds, args.procs)
        for j in range(parts):
            size = v6_seeds // parts + (j < v6_seeds % parts)
            jobs.append(RolloutJob(first, size, "v6fast", temp / f"rollout-{len(jobs)}.jsonl"))
            first += size
    return jobs


def run_worker(args, latest, job, opponent=None):
    worker_count = 1
    if args.gpu_server:
        cpu_count = min(os.cpu_count() or 1, 64)
        worker_count = min(2 * job.seeds, max(1, cpu_count // args.procs))
    command = [args.dotnet, str(args.dll), "v7-ppo-rollout", f"model={latest}",
               f"opp_model={opponent or job.opponent or 'self'}", f"first={job.first}", f"seeds={job.seeds}",
               f"out={job.shard}", f"workers={worker_count}", "temp=1", "lethal_ms=0"]
    if job.opponent == "v6fast":
        command.extend((f"opp_unistone={args.opp_v6_unistone}", f"opp_budget={args.opp_v6_budget}"))
    if args.decks:
        command.append(f"decks={args.decks}")
    if args.allow_locked_test_seeds:
        command.append("allow_locked_test_seeds=1")
    if args.deck_schedule != "legacy":
        command.append(f"deck_schedule={args.deck_schedule}")
    try:
        result = subprocess.run(command, cwd=Path(__file__).resolve().parent, capture_output=True,
                                encoding="utf-8", errors="replace", check=False)
    except OSError as error:
        print(f"Warning: could not start rollout for seed range starting {job.first}: {error}", file=sys.stderr)
        return
    shard_exists = job.shard.is_file()
    if result.returncode or not shard_exists:
        detail = (result.stderr.strip() + "\n" + result.stdout.strip()).strip()[-2500:]
        print(f"Warning: v7-ppo-rollout for seed range starting {job.first} "
              f"(exit {result.returncode}, shard={shard_exists})\n{detail}", file=sys.stderr)
    elif result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)


def gae(old_values, terminal_reward, gamma, lam):
    """Compute GAE within a single seat's decisions using values in probability space."""
    signed_values = 2 * np.asarray(old_values, dtype=np.float64) - 1
    advantages = np.empty(len(signed_values), dtype=np.float64)
    next_value = next_advantage = 0.0
    for i in reversed(range(len(signed_values))):
        reward = terminal_reward if i == len(signed_values) - 1 else 0.0
        delta = reward + gamma * next_value - signed_values[i]
        next_advantage = delta + gamma * lam * next_advantage
        advantages[i] = next_advantage
        next_value = signed_values[i]
    targets = np.clip((advantages + signed_values + 1) / 2, 0, 1)
    return advantages.tolist(), targets.tolist()


@dataclass
class RolloutStep:
    sample: dict
    actions: list
    chosen: int
    log_prob: float
    value: float
    advantage: float = 0.0
    target: float = 0.0


def steps_by_seat(game, learner):
    """Read actor-perspective steps in game order, keeping only learner actions."""
    seats = {1: [], 2: []} if learner is None else {learner: []}
    for row in game["Steps"]:
        seat = int(row["Seat"])
        if seat not in (1, 2):
            raise ValueError(f"Invalid rollout seat {seat}")
        if seat not in seats:
            raise ValueError("Non-self-play rollouts must only contain learner decisions")
        actions, chosen = row["Actions"], int(row["ChosenIdx"])
        if not 0 <= chosen < len(actions):
            raise ValueError("ChosenIdx is outside the legal Actions array")
        log_prob, value = float(row["OldLogProb"]), float(row["OldValueProb"])
        if not math.isfinite(log_prob) or log_prob > 1e-6 or not 0 <= value <= 1:
            raise ValueError("Invalid behavior log-probability or value probability")
        seats[seat].append(RolloutStep(row["MetaSample"], actions, chosen, log_prob, value))
    return seats


def read_rollouts(jobs, gamma, lam):
    steps, turns, pool_wins, golden_wins, v6fast_wins = [], [], [], [], []
    for job in jobs:
        pairs = set()
        try:
            stream = job.shard.open("rb")
        except OSError as error:
            print(f"Warning: could not read {job.shard.name}: {error}", file=sys.stderr)
            continue
        with stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    game = json.loads(line)
                    seed, primary, winner = int(game["Seed"]), int(game["Seat"]), int(game["Winner"])
                    if winner < 0:
                        continue
                    if not job.first <= seed < job.first + job.seeds or primary not in (1, 2) or winner not in (0, 1, 2):
                        raise ValueError(f"Unexpected seed, seat or winner ({seed}, {primary}, {winner})")
                    if (seed, primary) in pairs:
                        raise ValueError(f"Duplicate seed and seat ({seed}, {primary})")
                    learner = primary if job.opponent is not None else None
                    game_turns = int(game["Turns"])
                    trajectories = steps_by_seat(game, learner)
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    print(f"Warning: skipped rollout in {job.shard.name}:{line_no}: {error}", file=sys.stderr)
                    continue
                pairs.add((seed, primary))
                turns.append(game_turns)
                if learner is not None:
                    wins = {"golden": golden_wins, "v6fast": v6fast_wins}.get(job.opponent, pool_wins)
                    wins.append(winner == learner)
                for seat, trajectory in trajectories.items():
                    advantage, target = gae([step.value for step in trajectory], result_for_seat(winner, seat), gamma, lam)
                    for step, a, t in zip(trajectory, advantage, target):
                        step.advantage, step.target = a, t
                    steps.extend(trajectory)
        if len(pairs) != 2 * job.seeds:
            print(f"Warning: {job.shard.name} provided {len(pairs)} of {2 * job.seeds} valid games", file=sys.stderr)
    if not turns:
        raise ValueError("The rollout iteration produced no valid games across all shards")
    return steps, {"games": len(turns), "steps": len(steps), "avg_turns": sum(turns) / len(turns),
                   "winrate_vs_pool": sum(pool_wins) / len(pool_wins) if pool_wins else None,
                   "winrate_vs_golden": sum(golden_wins) / len(golden_wins) if golden_wins else None,
                   "winrate_vs_v6fast": sum(v6fast_wins) / len(v6fast_wins) if v6fast_wins else None}


def ppo_update(model, anchor, optimizer, steps, vocab, hero_ids, args, device, rng, expert=()):
    # Match rollout log probabilities. Expert supervision still uses dropout.
    model.eval()
    bf16 = args.bf16 and device.type == "cuda"
    names = ("pg_loss", "vf_loss", "entropy", "kl_bc", "approx_kl", "clip_frac")
    if expert:
        names += ("bc_aux_loss",)
    totals = torch.zeros(len(names), device=device)
    seen = 0

    def make_tensor(values, dtype=torch.float32):
        return torch.tensor(values, dtype=dtype, device=device)

    for _ in range(args.ppo_epochs):
        for indices in minibatches(len(steps), args.batch, rng):
            rows = [steps[i] for i in indices]
            inputs = pack([row.sample for row in rows], [row.actions for row in rows], vocab, hero_ids, device)
            value, logits = forward_model(model, inputs, bf16)
            valid = inputs[-1][-1]
            log_probs = logits.log_softmax(dim=-1).masked_fill(~valid, 0)
            prob = log_probs.exp().masked_fill(~valid, 0)
            chosen = make_tensor([row.chosen for row in rows], dtype=torch.long)
            log_prob = log_probs.gather(1, chosen[:, None]).squeeze(1)
            log_ratio = log_prob - make_tensor([row.log_prob for row in rows])
            ratio = log_ratio.exp()
            advantage = make_tensor([row.advantage for row in rows])
            if len(rows) > 1:
                advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
            clipped = ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps)
            pg_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
            vf_loss = F.mse_loss(value.sigmoid(), make_tensor([row.target for row in rows]))
            entropy = -(prob * log_probs).sum(dim=-1).mean()
            with torch.no_grad():
                _, anchor_logits = forward_model(anchor, inputs, bf16)
                anchor_log_probs = anchor_logits.log_softmax(dim=-1).masked_fill(~valid, 0)
            kl_bc = (prob * (log_probs - anchor_log_probs)).sum(dim=-1).mean()
            loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * entropy + args.kl_bc_coef * kl_bc
            if expert:
                sampled = [expert[i] for i in rng.integers(len(expert), size=len(rows))]
                expert_samples, expert_actions, expert_chosen = zip(*sampled)
                expert_inputs = pack(expert_samples, expert_actions, vocab, hero_ids, device)
                model.train()
                _, expert_logits = forward_model(model, expert_inputs, bf16)
                model.eval()
                bc_aux = F.cross_entropy(expert_logits, make_tensor(expert_chosen, dtype=torch.long))
                loss = loss + args.bc_aux_weight * bc_aux
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                approx_kl = (ratio - 1 - log_ratio).mean()
                clip_frac = ((ratio - 1).abs() > args.clip_eps).float().mean()
                metrics = (pg_loss, vf_loss, entropy, kl_bc, approx_kl, clip_frac)
                totals += torch.stack(metrics + (bc_aux,) if expert else metrics) * len(rows)
                seen += len(rows)
    return dict(zip(names, (totals / seen).tolist()))


@contextmanager
def rollout_server(enabled, bf16):
    if not enabled:
        yield None
        return
    command = [sys.executable, str(Path(__file__).with_name("v6_rl_gpu_server.py")), "--port", "0"]
    if bf16:
        command.append("--bf16")
    with subprocess.Popen(command, stdout=subprocess.PIPE, encoding="utf-8") as process:
        port = None
        try:
            ready = process.stdout.readline().split()
            if len(ready) != 2 or ready[0] != "READY":
                raise RuntimeError("StonePPO GPU server failed to announce its port")
            port = int(ready[1])
            yield port
        finally:
            if process.poll() is None:
                try:
                    if port is not None:
                        rpc(port, {"op": "shutdown"})
                        process.wait(timeout=10)
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                    print(f"Warning: GPU server shutdown failed: {error}", file=sys.stderr)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()


def train_ppo(args, device, rng):
    checkpoint = torch.load(args.init_ckpt, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    hero_ids = set(checkpoint.get("hero_ids", []))
    config = Architecture(**checkpoint["architecture"])
    model = V7StoneNet(len(vocab), config).to(device)
    print(f"params={parameter_count(model) / 1e6:.2f}M", flush=True)
    anchor = V7StoneNet(len(vocab), config).to(device)
    model.load_state_dict(checkpoint["model"])
    anchor.load_state_dict(checkpoint["model"])
    anchor.requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    expert = []
    if args.bc_aux_weight:
        expert = [(sample, actions, chosen) for sample, actions, chosen, _, _ in iter_expert_steps(args.bc_aux_dirs)]
        if not expert:
            raise ValueError("No valid decision steps in the BC auxiliary datasets")
        print(f"bc_aux_rows={len(expert)} weight={args.bc_aux_weight}", flush=True)
    latest = args.out / "v7-latest.json"
    latest_ckpt = latest.with_suffix(".pt")
    base = args.out / ("v7-iter0.pt" if args.gpu_server else "v7-iter0.json")
    if args.gpu_server:
        publish_latest(args.init_ckpt, base)
    else:
        export_model(model, vocab, base)
        publish_latest(base, latest)
    pool = [base]
    pool_rng = random.Random(args.seed)
    loaded_opponent = None
    with rollout_server(args.gpu_server, args.bf16) as port, ThreadPoolExecutor(max_workers=args.procs) as workers:
        learner_spec = f"gpu:127.0.0.1:{port}/0" if port else latest
        opponent_spec = f"gpu:127.0.0.1:{port}/1" if port else None
        for iteration in range(1, args.iters + 1):
            start = perf_counter()
            with TemporaryDirectory(prefix="v7-rollouts-", dir=args.out) as folder:
                # All historical games in a GPU iteration share slot 1.
                candidates = [pool_rng.choice(pool)] if port else pool
                jobs = rollout_jobs(args, iteration, candidates, Path(folder), pool_rng)
                if port:
                    ckpt = base if iteration == 1 else latest_ckpt
                    rpc(port, {"op": "reload", "slot": 0, "ckpt": str(ckpt)})
                    historical = next((job.opponent for job in jobs if isinstance(job.opponent, Path)), None)
                    if historical is not None and historical != loaded_opponent:
                        rpc(port, {"op": "reload", "slot": 1, "ckpt": str(historical)})
                        loaded_opponent = historical
                futures = [
                    workers.submit(run_worker, args, learner_spec, job,
                                   opponent_spec if isinstance(job.opponent, Path) else None)
                    for job in jobs
                ]
                # Finish every worker before the temporary directory is removed, even on failures.
                errors = [future.exception() for future in futures]
                for error in errors:
                    if error is not None:
                        raise error
                rollout_sec = perf_counter() - start
                steps, stats = read_rollouts(jobs, args.gamma, args.gae_lambda)
            lr = args.lr
            if args.lr_end is not None and args.iters > 1:
                progress = (iteration - 1) / (args.iters - 1)
                lr = args.lr_end + (args.lr - args.lr_end) * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = lr
            ppo_stats = {}
            if steps:
                ppo_stats = ppo_update(model, anchor, optimizer, steps, vocab, hero_ids, args, device, rng, expert)
            else:
                print("Warning: valid games contained no learner decisions; skipping PPO update", file=sys.stderr)
            del steps
            save_checkpoint(latest_ckpt, model, vocab, hero_ids)
            if port:
                model_path = args.out / f"v7-iter{iteration}.pt"
                if iteration % 2 == 0:
                    publish_latest(latest_ckpt, model_path)
            else:
                model_path = args.out / f"v7-iter{iteration}.json"
                export_model(model, vocab, model_path)
                if iteration % 10 == 0:
                    publish_latest(latest_ckpt, model_path.with_suffix(".pt"))
                publish_latest(model_path, latest)
            if iteration % 2 == 0:
                pool = [*pool, model_path][-args.pool_size:]
            metrics = {"iter": iteration, **stats, "rollout_sec": rollout_sec,
                       "games_per_sec": stats["games"] / rollout_sec, "lr": lr, **ppo_stats}
            line = json.dumps(metrics, allow_nan=False)
            with (args.out / "ppo-log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
            print(line, flush=True)


def publish_latest(source, latest):
    temporary = latest.with_suffix(latest.suffix + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(latest)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Rollout workers emit paired JSONL game records with Seed, Seat, Winner, Turns and Steps. "
               "Each step contains MetaSample, Seat, Actions, ChosenIdx, OldLogProb and OldValueProb.",
    )
    parser.add_argument("command", nargs="?", choices=("bc", "ppo"))
    parser.add_argument("--mode", choices=("bc", "ppo"))
    parser.add_argument("--out", type=Path, default=Path("runs/v7"))
    parser.add_argument("--device", default="auto", help="auto selects CUDA when available")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-end", type=float,
                        help="Final cosine-annealed learning rate (defaults: BC 0.1 * LR, PPO constant LR)")
    parser.add_argument("--wd", type=float, default=0.02)
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 CUDA forward passes")

    bc = parser.add_argument_group("BC warmstart")
    bc.add_argument("--eot-dirs", nargs="+", type=Path)
    bc.add_argument("--eot-weights", nargs="+", default=[], help="Space- or comma-separated directory weights")
    bc.add_argument("--root-dirs", nargs="+", type=Path)
    bc.add_argument("--root-weights", nargs="+", default=[], help="Space- or comma-separated directory weights")
    bc.add_argument("--expert-dirs", nargs="+", type=Path,
                    help="Full-turn expert rollout directories containing games.jsonl or shard-*.jsonl")
    bc.add_argument("--expert-weights", nargs="+", default=[], help="Space- or comma-separated directory weights")
    bc.add_argument("--card-text-emb", type=Path, default=Path("card_text_emb.json"))
    bc.add_argument("--card-catalog", type=Path, help="Optional catalog to identify hero targets in older rows")
    bc.add_argument("--epochs", type=int, default=10)
    bc.add_argument("--awr-beta", type=float, default=0.0)
    bc.add_argument("--label-smoothing", type=float, default=0.0)
    bc.add_argument("--skip-json-export", action="store_true")
    for name, default in asdict(Architecture()).items():
        bc.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=None,
                        help=f"Warmstart default: {default}. PPO uses checkpoint dimensions.")

    ppo = parser.add_argument_group("Online PPO")
    ppo.add_argument("--init-ckpt", type=Path)
    ppo.add_argument("--dotnet", default="dotnet")
    ppo.add_argument("--dll", type=Path)
    ppo.add_argument("--decks", type=Path, help="Optional deck list for rollout workers")
    ppo.add_argument("--first-seed", type=int, default=6_000_000)
    ppo.add_argument("--allow-locked-test-seeds", action="store_true")
    ppo.add_argument("--deck-schedule", choices=("legacy", "balanced"), default="legacy")
    ppo.add_argument("--iters", type=int, default=10)
    ppo.add_argument("--procs", type=int, default=4)
    ppo.add_argument("--seeds-per-iter", type=int, default=64)
    ppo.add_argument("--pool-size", type=int, default=4)
    ppo.add_argument("--golden-frac", type=float, default=0.0,
                     help="Fraction of rollout shards against golden (at least one shard when positive)")
    ppo.add_argument("--ppo-epochs", type=int, default=4)
    ppo.add_argument("--gpu-server", action="store_true", help="Run rollouts against a local CUDA inference server")
    ppo.add_argument("--bc-aux-dirs", nargs="+", type=Path, default=[])
    ppo.add_argument("--bc-aux-weight", type=float, default=0.0)
    ppo.add_argument("--opp-v6fast-frac", type=float, default=0.0)
    ppo.add_argument("--opp-v6-unistone", default="")
    ppo.add_argument("--opp-v6-budget", default="fast")
    ppo.add_argument("--clip-eps", type=float, default=0.2)
    ppo.add_argument("--vf-coef", type=float, default=0.5)
    ppo.add_argument("--ent-coef", type=float, default=0.01)
    ppo.add_argument("--kl-bc-coef", type=float, default=0.01)
    ppo.add_argument("--gamma", type=float, default=1.0)
    ppo.add_argument("--gae-lambda", type=float, default=0.95, help="Use 1 with gamma=1 for Monte Carlo returns")
    args = parser.parse_args(argv)

    if (not args.command and not args.mode) or (args.command and args.mode and args.command != args.mode):
        parser.error("Choose bc or ppo as a subcommand or with --mode")
    args.mode = args.mode or args.command
    arch = {name: getattr(args, name) for name in asdict(Architecture()) if getattr(args, name) is not None}
    args.lr = args.lr if args.lr is not None else (1e-3 if args.mode == "bc" else 3e-4)
    if args.batch < 1 or args.seed < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--batch and --lr must be positive and --seed must be nonnegative")
    if args.lr_end is not None and (not math.isfinite(args.lr_end) or args.lr_end < 0):
        parser.error("--lr-end must be finite and nonnegative")
    if any(not math.isfinite(value) or value < 0 for value in
           (args.wd, args.awr_beta, args.vf_coef, args.ent_coef, args.kl_bc_coef, args.bc_aux_weight)):
        parser.error("Weight decay, AWR beta, and loss coefficients must be finite and nonnegative")
    if args.mode == "bc":
        if args.lr_end is None:
            args.lr_end = 0.1 * args.lr
        if not 0 <= args.label_smoothing <= 1:
            parser.error("--label-smoothing must be in [0, 1]")
        if args.epochs < 1 or (not args.expert_dirs and not (args.eot_dirs and args.root_dirs)):
            parser.error("BC requires positive --epochs and either --expert-dirs or both --eot-dirs and --root-dirs")
        try:
            args.architecture = Architecture(**arch)
            args.dropout = args.architecture.dropout
            for stream in ("eot", "root", "expert"):
                dirs = getattr(args, f"{stream}_dirs") or []
                weights = [float(w) for group in getattr(args, f"{stream}_weights") for w in group.split(",")]
                if len(weights) > len(dirs) or any(not math.isfinite(w) or w <= 0 for w in weights):
                    raise ValueError(f"--{stream}-weights must be positive and correspond to input directories")
                setattr(args, f"{stream}_weights", weights)
        except ValueError as error:
            parser.error(str(error))
    else:
        if not args.init_ckpt or not args.dll:
            parser.error("PPO requires --init-ckpt and --dll")
        if arch:
            parser.error("PPO architecture comes from --init-ckpt")
        if min(args.iters, args.procs, args.seeds_per_iter, args.pool_size, args.ppo_epochs) < 1:
            parser.error("PPO iteration, process, seed, pool and epoch counts must be positive")
        if not 0 <= args.golden_frac <= 1:
            parser.error("--golden-frac must be in [0, 1]")
        if not 0 <= args.opp_v6fast_frac <= 1:
            parser.error("--opp-v6fast-frac must be in [0, 1]")
        if args.opp_v6fast_frac and not args.opp_v6_unistone.strip():
            parser.error("--opp-v6fast-frac requires --opp-v6-unistone")
        if args.opp_v6_unistone and Path(args.opp_v6_unistone).is_file():
            args.opp_v6_unistone = str(Path(args.opp_v6_unistone).resolve())
        if args.bc_aux_weight and not args.bc_aux_dirs:
            parser.error("--bc-aux-weight requires --bc-aux-dirs")
        if not (0 < args.clip_eps < 1 and 0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1):
            parser.error("PPO requires 0 < clip-eps < 1 and gamma and gae-lambda in [0, 1]")
        check_seed_args(parser, args, (args.first_seed, args.iters * args.seeds_per_iter))
        args.dll = args.dll.resolve()
        if not args.dll.is_file():
            parser.error(f"Missing worker DLL: {args.dll}")
        if args.decks:
            args.decks = args.decks.resolve()
            if not args.decks.is_file():
                parser.error(f"Missing deck list: {args.decks}")
        if Path(args.dotnet).is_file():
            args.dotnet = str(Path(args.dotnet).resolve())
    args.out = args.out.resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "bc":
        train_bc(args, device, rng)
    else:
        train_ppo(args, device, rng)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"StonePPO: {error}")
