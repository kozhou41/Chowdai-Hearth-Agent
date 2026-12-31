"""AutoStone v7.1 model, trajectory data, and training entry point."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import dataclass, asdict, field, replace
from itertools import zip_longest
import json
import math
import multiprocessing
from pathlib import Path
import random
from queue import Empty, Queue
from statistics import mean, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from autostone_objectives import action_q_loss, crn_loss, fair_metrics

from autostone_shard_loader import Shard
from v62.protected_seeds import FORBID, seed_ranges
from eval_autostone import (DEFAULT_DOTNET, DEFAULT_WORKER, EXP, add_reply_search_options, add_worker_options,
                            check_seed_args, nondefault_search_options, run_sharded_workers, validate_dev_seed_range)


DEFAULT_EMBEDDINGS = EXP / "runs/v82-assets/card_text_emb_256.json"
END_TURN = 5
ACTION_FLAGS = ("HasTarget", "TargetIsOwnHero", "TargetIsEnemyHero", "IsMinionPlayWithBoard")
HISTORY_MODES = ("full", "prev_turns", "none")
GLOBAL_DEAD_COUNTER_TAGS = ("TAG_394", "TAG_418")
GLOBAL_DEAD_COUNTER_TAGS_V3 = (*GLOBAL_DEAD_COUNTER_TAGS, "GLOBAL_SPELLS_PLAYED", "GLOBAL_SPELL_SCHOOLS")
EOT_DEAD_TURN_TAGS = ("TAG_406", "TAG_417", "TAG_368", "TAG_398", "TAG_821")


@dataclass(frozen=True)
class AutoConfig:
    sem_dim: int = 256
    emb_dim: int = 256
    d_model: int = 256
    n_heads: int = 8
    ffn_dim: int = 1024
    history_layers: int = 3
    state_layers: int = 3
    n_plan_tokens: int = 2
    policy_hidden: int = 256
    value_hidden: int = 192
    dropout: float = 0.10
    value_dropout: float = 0.30
    max_events: int = 256
    dense_dim: int = 128
    tok_attr_dim: int = 44
    max_comp: int = 6
    event_delta_dim: int = 6
    ev_type_vocab: int = 16
    use_omniscient_critic: bool = True
    arch_version: int = 3
    use_delta_head: bool = False
    delta_arch: int = 1
    mask_eot_dead_features: bool = False
    use_clock_head: bool = False
    history_mode: str = "full"
    eot_mask_version: int = 1
    comp_role_vocab: int = 8

    def __post_init__(self):
        if self.comp_role_vocab not in (8, 9):
            raise ValueError("comp_role_vocab must be 8 or 9")
        if self.eot_mask_version not in (1, 2, 3):
            raise ValueError(f"Unsupported eot_mask_version: {self.eot_mask_version}")
        if self.eot_mask_version in (2, 3) and not self.mask_eot_dead_features:
            raise ValueError(f"eot_mask_version {self.eot_mask_version} requires mask_eot_dead_features")
        if self.history_mode not in HISTORY_MODES:
            raise ValueError(f"Unsupported history_mode: {self.history_mode}")
        if self.arch_version not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported AutoStone architecture version: {self.arch_version}")
        if self.delta_arch not in (1, 2):
            raise ValueError(f"Unsupported delta_arch: {self.delta_arch}")
        sizes = (self.sem_dim, self.emb_dim, self.d_model, self.n_heads, self.ffn_dim, self.history_layers,
                 self.state_layers, self.policy_hidden, self.value_hidden, self.max_events)
        if min(sizes) < 1 or self.d_model % self.n_heads or self.n_plan_tokens < 0 or self.max_events > 512:
            raise ValueError("Invalid AutoStone model dimensions")
        if not all(0 <= p < 1 for p in (self.dropout, self.value_dropout)):
            raise ValueError("Dropout must be in [0, 1)")
        widths = (108, 20, 0, 6, 12) if self.arch_version < 3 else (128, 44, 6, 6, 16)
        if (self.dense_dim, self.tok_attr_dim, self.max_comp, self.event_delta_dim, self.ev_type_vocab) != widths:
            raise ValueError(f"Feature widths must match AutoStone architecture {self.arch_version}")


def model_config(settings):
    settings = dict(settings)
    if settings.get("arch_version", 3) < 3:
        defaults = dict(dense_dim=108, tok_attr_dim=20, max_comp=0, ev_type_vocab=12,
                        sem_dim=settings.get("emb_dim", 128))
        settings = defaults | settings
    return AutoConfig(**settings)


class Attention(nn.Module):
    def __init__(self, config, cross=False):
        super().__init__()
        d = config.d_model
        self.heads = config.n_heads
        self.dropout = config.dropout
        self.cross = cross
        self.qkv = nn.Linear(d, (1 if cross else 3) * d)
        if cross:
            self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, memory=None, mask=None, causal=False):
        def heads(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        if self.cross:
            q = self.qkv(x)
            k, v = self.kv(memory).chunk(2, dim=-1)
        else:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        if mask is not None and mask.ndim == 2:
            mask = mask[:, None, None]
        y = F.scaled_dot_product_attention(
            heads(q), heads(k), heads(v), attn_mask=mask,
            is_causal=causal and mask is None, dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).flatten(2))


class PreLNBlock(nn.Module):
    def __init__(self, config, cross=False):
        super().__init__()
        d = config.d_model
        self.attn_norm = nn.LayerNorm(d)
        self.attn = Attention(config)
        self.cross = Attention(config, cross=True) if cross else None
        if cross:
            self.cross_norm = nn.LayerNorm(d)
        self.ffn_norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, config.ffn_dim), nn.GELU(),
                                 nn.Dropout(config.dropout), nn.Linear(config.ffn_dim, d))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask=None, memory=None, hist_mask=None, causal=False):
        x = x + self.dropout(self.attn(self.attn_norm(x), mask=mask, causal=causal))
        if self.cross is not None and memory is not None:
            x = x + self.dropout(self.cross(self.cross_norm(x), memory, hist_mask))
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


class DeltaTokenCrossAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(d)
        self.fwd_attn = Attention(config, cross=True)
        self.bwd_attn = Attention(config, cross=True)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * d), nn.Dropout(config.value_dropout), nn.Linear(4 * d, config.value_hidden),
            nn.GELU(), nn.Dropout(config.value_dropout), nn.Linear(config.value_hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def _pooled_diff(self, query, query_mask, memory, memory_mask, attention):
        has_keys = memory_mask.any(dim=1, keepdim=True)
        safe_mask = memory_mask.clone()
        safe_mask[:, :1] |= ~has_keys
        context = attention(self.q_norm(query), self.kv_norm(memory), mask=safe_mask)
        diff = (query - context.masked_fill(~has_keys.unsqueeze(-1), 0)).float()
        valid = query_mask.unsqueeze(-1)
        count = valid.sum(dim=1)
        mean = diff.masked_fill(~valid, 0).sum(dim=1) / count.clamp_min(1)
        maximum = diff.masked_fill(~valid, torch.finfo(diff.dtype).min).amax(dim=1)
        return mean, maximum.masked_fill(count == 0, 0)

    def forward(self, root_tok, root_mask, eot_tok, eot_mask):
        if root_tok.shape[1] == 0 or eot_tok.shape[1] == 0:
            return eot_tok.new_zeros(eot_tok.shape[0], dtype=torch.float32)
        fwd_mean, fwd_max = self._pooled_diff(eot_tok, eot_mask, root_tok, root_mask, self.fwd_attn)
        bwd_mean, bwd_max = self._pooled_diff(root_tok, root_mask, eot_tok, eot_mask, self.bwd_attn)
        features = torch.cat((fwd_mean, fwd_max, bwd_mean, bwd_max), dim=-1).to(eot_tok.dtype)
        return self.head(features).squeeze(-1).float()


class ClockMeasureHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, hidden = 2 * config.d_model, config.value_hidden
        self.features = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(config.value_dropout), nn.Linear(width, hidden), nn.GELU(),
            nn.Dropout(config.value_dropout), nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.goldfish = nn.Linear(hidden, 10)
        self.survival = nn.Linear(hidden, 10)
        self.outcomes = nn.Linear(hidden, 4)

    def forward(self, h_eot):
        hidden = self.features(h_eot)
        output = dict(zip(("survived_logit", "next_hp", "next_board_cnt", "next_board_atk"),
                          self.outcomes(hidden).float().unbind(-1)))
        output["goldfish_logits"] = self.goldfish(hidden).float()
        output["survival_logits"] = self.survival(hidden).float()
        return output


class ClockMetrics(NamedTuple):
    goldfish_expected: torch.Tensor
    survival_expected: torch.Tensor
    goldfish_cdf: torch.Tensor
    survival_cdf: torch.Tensor
    pwin_race: torch.Tensor


def clock_metrics(goldfish, survival):
    """Summarize ten-bin probabilities for turns 0..8 and the censored bin 9."""
    turns = torch.arange(10, device=goldfish.device, dtype=goldfish.dtype)
    # Sum only products for which the survival turn is strictly later.
    later = survival[..., 1:].flip((-1,)).cumsum(-1).flip((-1,))
    return ClockMetrics((goldfish * turns).sum(-1), (survival * turns).sum(-1),
                        goldfish.cumsum(-1)[..., 1:9], survival.cumsum(-1)[..., 1:9],
                        (goldfish[..., :-1] * later).sum(-1))


def clock_metrics_from_logits(goldfish_logits, survival_logits):
    """Summarize predicted clocks from their ten-bin logits."""
    return clock_metrics(goldfish_logits.softmax(-1), survival_logits.softmax(-1))


class AutoStoneNet(nn.Module):
    def __init__(self, vocab_size, config=AutoConfig(), semantic=None):
        super().__init__()
        self.config = c = config
        self.unknown_card_id_start = None
        e, d = c.emb_dim, c.d_model
        if semantic is not None:
            semantic = torch.as_tensor(semantic)
            if semantic.ndim != 2 or semantic.shape[0] != vocab_size:
                raise ValueError("Card text embedding matrix does not match vocabulary")
        if c.arch_version >= 3:
            self.register_buffer("sem_emb", torch.zeros(vocab_size, c.sem_dim))
            self.sem_proj = nn.Linear(c.sem_dim, e)
            self.sem_norm = nn.LayerNorm(e)
            self.card_delta = nn.Embedding(vocab_size, e, padding_idx=0)
            nn.init.zeros_(self.card_delta.weight)
            self.comp_role_emb = nn.Embedding(config.comp_role_vocab, e, padding_idx=0)
            self.comp_proj = nn.Linear(e, e)
            if semantic is not None:
                if semantic.shape[1] != c.sem_dim:
                    raise ValueError("Card text embedding width does not match sem_dim")
                self.sem_emb[1:].copy_(semantic[1:].detach())
        else:
            self.init_legacy_embeddings(vocab_size, e, semantic)
        self.ev_type_emb = nn.Embedding(c.ev_type_vocab, e)
        self.actor_emb = nn.Embedding(2, e)
        self.tgt_side_emb = nn.Embedding(7, e)
        self.turn_step_emb = nn.Embedding(16, e)
        self.turn_emb = nn.Embedding(64, e)
        self.ev_delta_proj = nn.Linear(c.event_delta_dim, e)
        if c.arch_version >= 2:
            self.ev_src_proj = nn.Linear(e, e)
            self.ev_tgt_proj = nn.Linear(e, e)
        self.hist_proj = nn.Linear(e, d)
        self.hist_bos = nn.Parameter(torch.empty(1, 1, d))
        self.history_blocks = nn.ModuleList(PreLNBlock(c) for _ in range(c.history_layers))
        self.history_norm = nn.LayerNorm(d)

        self.register_buffer("dense_mean", torch.zeros(c.dense_dim))
        self.register_buffer("dense_std", torch.ones(c.dense_dim))
        self.cls_proj = nn.Linear(c.dense_dim + 2 * e + d, d)
        self.zone_attr_proj = nn.Linear(c.tok_attr_dim, e)
        self.tok_proj = nn.Linear(e, d)
        self.zone_emb = nn.Embedding(9, d)
        self.slot_emb = nn.Embedding(256, d)
        self.plan_tokens = nn.Parameter(torch.empty(1, c.n_plan_tokens, d))
        self.state_blocks = nn.ModuleList(PreLNBlock(c, cross=True) for _ in range(c.state_layers))
        self.state_norm = nn.LayerNorm(d)
        nn.init.normal_(self.hist_bos, std=0.02)
        nn.init.normal_(self.plan_tokens, std=0.02)

        self.pol_act = nn.Linear(18 + 2 * d, c.policy_hidden)
        self.pol_head1 = nn.Linear(2 * d + c.policy_hidden, c.policy_hidden)
        self.pol_head2 = nn.Linear(c.policy_hidden, 1)
        self.delta_head = nn.Linear(c.policy_hidden, c.event_delta_dim) if c.arch_version >= 2 else None
        self.value_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(c.value_dropout),
                                        nn.Linear(2 * d, c.value_hidden), nn.GELU(),
                                        nn.Dropout(c.value_dropout), nn.Linear(c.value_hidden, 3))
        self.priv_critic = None
        if c.use_omniscient_critic:
            self.priv_critic = nn.Sequential(nn.LayerNorm(2 * d + 2 * e),
                                             nn.Linear(2 * d + 2 * e, c.value_hidden), nn.GELU(),
                                             nn.Linear(c.value_hidden, 1))
        self.delta_adv_head = None
        if c.use_delta_head:
            self.delta_adv_head = nn.Sequential(
                nn.LayerNorm(6 * d), nn.Dropout(c.value_dropout), nn.Linear(6 * d, c.value_hidden),
                nn.GELU(), nn.Dropout(c.value_dropout), nn.Linear(c.value_hidden, 1))
        self.delta_xattn = DeltaTokenCrossAttn(c) if c.use_delta_head and c.delta_arch == 2 else None
        self.clock_head = ClockMeasureHead(c) if c.use_clock_head else None

    def predict_clock(self, state_rep):
        if self.clock_head is None:
            raise ValueError("Checkpoint has no clock head")
        return self.clock_head(state_rep)

    def predict_delta_adv(self, h_root, h_eot, root_tok=None, root_mask=None, eot_tok=None, eot_mask=None):
        if self.delta_adv_head is None:
            raise ValueError("Checkpoint has no delta advantage head")
        feat = torch.cat((h_eot, h_eot - h_root, h_eot * h_root), dim=-1)
        base = self.delta_adv_head(feat).squeeze(-1).float()
        if self.delta_xattn is not None:
            if any(x is None for x in (root_tok, root_mask, eot_tok, eot_mask)):
                raise ValueError("delta_arch>=2 requires root/eot token representations and masks")
            base = base + self.delta_xattn(root_tok, root_mask, eot_tok, eot_mask)
        return base

    def init_legacy_embeddings(self, vocab_size, width, semantic):
        self.card_emb = nn.Embedding(vocab_size, width, padding_idx=0)
        nn.init.normal_(self.card_emb.weight, std=0.02)
        with torch.no_grad():
            if semantic is not None:
                self.card_emb.weight[1:].zero_()
                if semantic.shape[1] > width:
                    projection = torch.empty(semantic.shape[1], width)
                    nn.init.orthogonal_(projection)
                    semantic = semantic @ projection
                self.card_emb.weight[1:, :semantic.shape[1]].copy_(semantic[1:])
            self.card_emb.weight[0].zero_()

    def _map_unknown_card_ids(self, ids):
        if self.unknown_card_id_start is not None:
            return ids.masked_fill(ids >= self.unknown_card_id_start, 0)
        return ids

    def embed_card(self, ids):
        ids = self._map_unknown_card_ids(ids)
        if self.config.arch_version < 3:
            return self.card_emb(ids)
        sem = F.embedding(ids, self.sem_emb).to(self.sem_proj.weight.dtype)
        out = self.sem_norm(self.sem_proj(sem)) + self.card_delta(ids)
        return out.masked_fill(ids.eq(0).unsqueeze(-1), 0)

    def mean_cards(self, ids, counts):
        ids = self._map_unknown_card_ids(ids)
        weights = counts * ids.ne(0)
        return (self.embed_card(ids) * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)

    def project_components(self, ids, roles):
        return self.comp_proj(self.embed_card(ids) + self.comp_role_emb(roles))

    def project_fallback(self, ids):
        return self.tok_proj(self.embed_card(ids))

    def encode_history(self, history):
        src, tgt, metadata, delta = (history[key] for key in ("ev_src", "ev_tgt", "ev_meta", "ev_delta"))
        src, tgt = self._map_unknown_card_ids(src), self._map_unknown_card_ids(tgt)
        kind, actor, side, step, turn = metadata.unbind(-1)
        source, target = self.embed_card(src), self.embed_card(tgt)
        if self.config.arch_version >= 2:
            source = self.ev_src_proj(source).masked_fill(src.eq(0).unsqueeze(-1), 0)
            target = self.ev_tgt_proj(target).masked_fill(tgt.eq(0).unsqueeze(-1), 0)
        embedded = (source + target + self.ev_type_emb(kind) +
                    self.actor_emb(actor) + self.tgt_side_emb(side) + self.turn_step_emb(step) +
                    self.turn_emb(turn) + self.ev_delta_proj(delta))
        events = self.hist_proj(embedded)
        memory = torch.cat((self.hist_bos.to(events.dtype).expand(src.shape[0], -1, -1), events), dim=1)
        # Right padding is invisible to every valid query under causal attention.
        mask = None
        if memory.shape[1] > self.config.max_events + 1:
            index = torch.arange(memory.shape[1], device=memory.device)
            distance = index[:, None] - index
            mask = ((distance >= 0) & ((distance < self.config.max_events) | (index == 0)))[None, None]
        for block in self.history_blocks:
            memory = block(memory, mask=mask, causal=True)
        return self.history_norm(memory)

    def predict_omniscient_value(self, cls, hist_last, batch, detach=True):
        if self.priv_critic is None:
            raise ValueError("Checkpoint has no omniscient critic")
        if detach:
            cls, hist_last = cls.detach(), hist_last.detach()
        hand = self.mean_cards(batch["priv_hand"], batch["priv_hand"].ne(0))
        deck = self.mean_cards(batch["priv_deck"], batch["priv_counts"])
        return self.priv_critic(torch.cat((cls, hist_last, hand, deck), dim=-1)).squeeze(-1).float()

    def score_states(self, batch, memory, hist_last, hist_mask, privileged=False, return_aux=False, return_rep=False):
        own = self.mean_cards(batch["deck"], batch["deck_counts"])
        if hist_last is None:
            hist_last = own.new_zeros((own.shape[0], self.config.d_model))
        played = self.mean_cards(batch["played"], batch["played_counts"])
        dense = (batch["dense"] - self.dense_mean) / self.dense_std
        cls = self.cls_proj(torch.cat((dense, own, played, hist_last), dim=-1))
        cls = cls + self.zone_emb.weight[0].to(cls.dtype)
        base = self.embed_card(batch["tok_ids"])
        if self.config.max_comp and "tok_comp_ids" in batch:
            ids, roles = batch["tok_comp_ids"], batch["tok_comp_roles"]
            ids = self._map_unknown_card_ids(ids)
            mask = ids.ne(0)
            components = self.project_components(ids, roles)
            components = components.masked_fill(~mask.unsqueeze(-1), 0)
            denom = mask.sum(-1, keepdim=True).clamp_min(1).to(components.dtype).sqrt()
            base = base + components.sum(-2) / denom
        tok = self.tok_proj(base + self.zone_attr_proj(batch["tok_attrs"]))
        tok = tok + self.zone_emb(batch["tok_zone"]).to(tok.dtype) + self.slot_emb(batch["tok_slot"]).to(tok.dtype)
        n_plan = self.config.n_plan_tokens
        plan = self.plan_tokens.to(tok.dtype).expand(tok.shape[0], -1, -1)
        state = torch.cat((cls.unsqueeze(1), tok, plan), dim=1)
        valid = batch["tok_mask"]
        state_mask = torch.cat((valid.new_ones((len(valid), 1)), valid,
                                valid.new_ones((len(valid), n_plan))), dim=1)
        for block in self.state_blocks:
            state = block(state, state_mask, memory, hist_mask)
        state = self.state_norm(state)
        cls = state[:, 0]
        state_rep = torch.cat((cls, hist_last), dim=-1)
        value = self.value_head(state_rep).float()
        output = dict(zip(("value_logit", "aux_hp_diff", "aux_turns_left"), value.unbind(-1)))
        if return_rep:
            output["state_rep"] = state_rep
            output["tok_rep"] = state[:, 1:1 + tok.shape[1]]
            output["tok_mask"] = valid
        if batch["act_info"].shape[1]:
            kind, src, tgt, pos, choice = batch["act_info"].unbind(-1)
            src_id, tgt_id = batch["act_ids"].unbind(-1)

            def pointer(index, fallback):
                fallback = self._map_unknown_card_ids(fallback)
                row = torch.arange(len(state), device=state.device)[:, None]
                entity = state[row, index.clamp(0, tok.shape[1])]
                card = self.project_fallback(fallback)
                return torch.where(index.unsqueeze(-1) > 0, entity,
                                   card * fallback.ne(0).unsqueeze(-1))

            feature = torch.cat((F.one_hot(kind, 12), pos.unsqueeze(-1) / 7.0,
                                 choice.unsqueeze(-1) / 3.0, batch["act_flags"]), dim=-1)
            action = self.pol_act(torch.cat((feature.to(state.dtype), pointer(src, src_id),
                                             pointer(tgt, tgt_id)), dim=-1)).relu()
            plan_summary = state[:, -n_plan:].mean(1) if n_plan else cls
            context = torch.cat((cls, plan_summary), dim=-1).unsqueeze(1).expand(-1, action.shape[1], -1)
            action_context = self.pol_head1(torch.cat((context, action), dim=-1)).relu()
            logits = self.pol_head2(action_context).squeeze(-1)
            output["policy_logits"] = logits.float().masked_fill(~batch["act_mask"], -torch.inf)
            if return_aux and self.delta_head is not None:
                output["pred_delta6"] = self.delta_head(action_context).float()
        else:
            output["policy_logits"] = value.new_empty((len(value), 0))
        if privileged:
            output["priv_value_logit"] = self.predict_omniscient_value(cls, hist_last, batch)
        return output

    def forward(self, batch, return_aux=False, return_rep=False):
        if self.config.history_mode == "none":
            return self.score_states(batch, None, None, None, return_aux=return_aux, return_rep=return_rep)
        lengths = batch["ev_lengths"]
        if self.config.history_mode == "prev_turns":
            lengths = prev_turns_lengths(batch["ev_meta"], lengths)
        width = self.config.max_events
        row = torch.arange(len(lengths), device=lengths.device)
        history = batch
        if batch["ev_src"].shape[1] > width:
            start = (lengths - width).clamp_min(0)
            indices = start[:, None] + torch.arange(width, device=lengths.device)
            history = {key: batch[key][row[:, None], indices] for key in EVENT_FIELDS}
            lengths = lengths.clamp_max(width)
        memory = self.encode_history(history)
        mask = torch.arange(memory.shape[1], device=memory.device)[None, :] <= lengths[:, None]
        return self.score_states(batch, memory, memory[row, lengths], mask, return_aux=return_aux, return_rep=return_rep)

    def forward_game_trajectory(self, batch, history, history_rows, event_cursors, privileged=False, return_aux=False):
        if self.config.history_mode == "none":
            return self.score_states(batch, None, None, None, privileged=privileged, return_aux=return_aux)
        if self.config.history_mode == "prev_turns":
            event_cursors = prev_turns_lengths(history["ev_meta"][history_rows], event_cursors)
        width = min(self.config.max_events, history["ev_src"].shape[1])
        memory = self.encode_history({key: history[key][:, :width] for key in EVENT_FIELDS})
        cursors = event_cursors.clamp_max(width)
        shifts = torch.arange(width + 1, device=memory.device)
        valid = shifts <= cursors[:, None]
        selected = memory[history_rows]
        if history["ev_src"].shape[1] > width:
            # Re-encode each late prefix's retained window so deeper layers cannot
            # carry context that is absent from the inference request.
            late = (event_cursors > width).nonzero(as_tuple=True)[0]
            windows, inverse = torch.stack((history_rows[late], event_cursors[late]), dim=1).unique(
                dim=0, return_inverse=True)
            if len(windows):
                encoded = []
                for chunk in windows.split(64):
                    rows, ends = chunk.unbind(1)
                    indices = ends[:, None] - width + shifts[1:] - 1
                    window = {key: history[key][rows[:, None], indices] for key in EVENT_FIELDS}
                    encoded.append(checkpoint(self.encode_history, window, use_reentrant=False)
                                   if torch.is_grad_enabled() else self.encode_history(window))
                selected = selected.index_copy(0, late, torch.cat(encoded)[inverse])
        row = torch.arange(len(cursors), device=memory.device)
        return self.score_states(batch, selected, selected[row, cursors], valid, privileged, return_aux)


def load_semantic(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))["embeddings"]
    vocab = {card: i + 1 for i, card in enumerate(sorted(data.keys() | {"UNKNOWN_SECRET"}))}
    dim = len(next(iter(data.values())))
    embedding = np.zeros((len(vocab) + 1, dim), dtype=np.float32)
    for card, vector in data.items():
        embedding[vocab[card]] = vector
    return vocab, embedding


@torch.no_grad()
def _resize_card_embeddings(model, old_n, new_n, *, semantic_vectors=None):
    legacy = model.config.arch_version < 3
    attr = "card_emb" if legacy else "card_delta"
    old = getattr(model, attr)
    weight = old.weight.new_zeros((new_n, old.embedding_dim))
    weight[:old_n].copy_(old.weight)
    embedding = nn.Embedding(new_n, old.embedding_dim, padding_idx=0, _weight=weight,
                             _freeze=not old.weight.requires_grad).train(old.training)
    if not legacy:
        semantic = model.sem_emb.new_zeros((new_n, model.config.sem_dim))
        semantic[:old_n].copy_(model.sem_emb)
        if semantic_vectors is not None:
            vectors = semantic.new_tensor(semantic_vectors)
            if vectors.shape != semantic[old_n:].shape:
                raise ValueError("New card text embedding width does not match sem_dim")
            semantic[old_n:].copy_(vectors)
        model.sem_emb = semantic
    setattr(model, attr, embedding)


def align_reference_vocab(reference, ref_vocab, target_vocab):
    if ref_vocab == target_vocab:
        return reference

    old_n, new_n = len(ref_vocab) + 1, len(target_vocab) + 1
    if (old_n >= new_n
            or any(target_vocab.get(card) != idx for card, idx in ref_vocab.items())
            or {target_vocab[card] for card in target_vocab.keys() - ref_vocab.keys()} != set(range(old_n, new_n))):
        raise ValueError("Reference vocabulary must be an exact prefix of the target vocabulary")

    _resize_card_embeddings(reference, old_n, new_n)
    # Reference models must treat appended IDs as padding, including ID-based masks.
    if reference.unknown_card_id_start is None:
        reference.unknown_card_id_start = old_n
    return reference


def expand_model_vocab(model, vocab, new_embeddings, *, zero_new=False):
    added = sorted(new_embeddings.keys() - vocab.keys())
    if not added:
        return model, vocab

    old_n = len(vocab) + 1
    new_n = old_n + len(added)
    new_vocab = dict(vocab)
    new_vocab.update(zip(added, range(old_n, new_n)))
    if zero_new:
        return align_reference_vocab(model, vocab, new_vocab), new_vocab

    semantic_vectors = [new_embeddings[card] for card in added] if model.config.arch_version >= 3 else None
    _resize_card_embeddings(model, old_n, new_n, semantic_vectors=semantic_vectors)
    return model, new_vocab


def expand_vocab_from_embeddings(model, vocab, extra_embs, *references):
    model, expanded_vocab = expand_model_vocab(model, vocab, extra_embs)
    if expanded_vocab is not vocab:
        for reference in dict.fromkeys(references):
            if reference is not None:
                expand_model_vocab(reference, vocab, extra_embs, zero_new=True)
    return model, expanded_vocab


def save_checkpoint(path, model, vocab, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    config = asdict(model.config)
    if not model.config.use_delta_head:
        del config["use_delta_head"]
    if not model.config.use_delta_head or model.config.delta_arch == 1:
        del config["delta_arch"]
    if not model.config.mask_eot_dead_features:
        del config["mask_eot_dead_features"]
    if model.config.eot_mask_version == 1:
        del config["eot_mask_version"]
    if not model.config.use_clock_head:
        del config["use_clock_head"]
    if model.config.history_mode == "full":
        del config["history_mode"]
    if model.unknown_card_id_start is not None:
        extra["unknown_card_id_start"] = model.unknown_card_id_start
    torch.save(dict(config=config, vocab=vocab, state_dict=model.state_dict(), **extra), tmp)
    tmp.replace(path)


def load_checkpoint(path, device, *, attach_delta_head=False, delta_arch=None, mask_eot_dead_features=None,
                    attach_clock_head=False, history_mode=None, eot_mask_version=None):
    if history_mode is not None and history_mode not in HISTORY_MODES:
        raise ValueError(f"Unsupported history_mode: {history_mode}")
    if delta_arch is not None and delta_arch not in (1, 2):
        raise ValueError(f"Unsupported delta_arch: {delta_arch}")
    if eot_mask_version not in (None, 1, 2, 3):
        raise ValueError(f"Unsupported eot_mask_version: {eot_mask_version}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    if sorted(vocab.values()) != list(range(1, len(vocab) + 1)):
        raise ValueError("AutoStone vocabulary must use consecutive positive IDs")
    config = model_config({"arch_version": 1, **checkpoint["config"]})
    if history_mode is not None:
        config = replace(config, history_mode=history_mode)
    if eot_mask_version is not None:
        if eot_mask_version < config.eot_mask_version:
            raise ValueError("Cannot downgrade eot_mask_version checkpoint")
        if eot_mask_version > config.eot_mask_version:
            config = replace(config, mask_eot_dead_features=True, eot_mask_version=eot_mask_version)
    if mask_eot_dead_features is False and config.mask_eot_dead_features:
        raise ValueError("Cannot downgrade mask_eot_dead_features checkpoint")
    if mask_eot_dead_features is True and not config.mask_eot_dead_features:
        config = replace(config, mask_eot_dead_features=True)
    if delta_arch is not None and delta_arch < config.delta_arch:
        raise ValueError("Cannot downgrade delta_arch checkpoint")
    target_use_delta = config.use_delta_head or attach_delta_head or delta_arch == 2
    target_delta_arch = max(config.delta_arch, delta_arch or 1)
    upgrade_v1 = target_use_delta and not config.use_delta_head
    upgrade_v2 = target_use_delta and target_delta_arch == 2 and config.delta_arch < 2
    if upgrade_v1 or upgrade_v2:
        config = replace(config, use_delta_head=target_use_delta, delta_arch=target_delta_arch)
    upgrade_clock = attach_clock_head and not config.use_clock_head
    if upgrade_clock:
        config = replace(config, use_clock_head=True)
    upgrade = upgrade_v1 or upgrade_v2 or upgrade_clock
    model = AutoStoneNet(len(vocab) + 1, config)
    state_dict = checkpoint["state_dict"]
    if upgrade or attach_clock_head:
        expected = set()
        if upgrade_v1:
            expected.update("delta_adv_head." + name for name in model.delta_adv_head.state_dict())
        if upgrade_v2:
            expected.update("delta_xattn." + name for name in model.delta_xattn.state_dict())
        if upgrade_clock:
            expected.update("clock_head." + name for name in model.clock_head.state_dict())
        model_keys, stored_keys = set(model.state_dict()), set(state_dict)
        missing, unexpected = model_keys - stored_keys, stored_keys - model_keys
        if missing != expected or unexpected:
            raise ValueError(f"Cannot upgrade AutoStone checkpoint: missing={sorted(missing)}, "
                             f"unexpected={sorted(unexpected)}, "
                             f"expected_missing={sorted(expected)}")
    model.load_state_dict(state_dict, strict=not upgrade)
    model.unknown_card_id_start = checkpoint.get("unknown_card_id_start")
    return model.to(device), vocab


STATE_FIELDS = {
    "deck": (np.int32, ()), "deck_counts": (np.float32, ()),
    "played": (np.int32, ()), "played_counts": (np.float32, ()),
    "tok_ids": (np.int32, ()), "tok_zone": (np.int32, ()), "tok_slot": (np.int32, ()),
    "act_info": (np.int32, (5,)),
    "act_ids": (np.int32, (2,)), "act_flags": (np.float32, (4,)),
}


def state_fields(config, privileged):
    fields = STATE_FIELDS | {"tok_attrs": (np.float32, (config.tok_attr_dim,))}
    if config.max_comp:
        fields |= {"tok_comp_ids": (np.int32, (config.max_comp,)),
                   "tok_comp_roles": (np.int32, (config.max_comp,))}
    return fields | PRIVATE_FIELDS if privileged else fields


EVENT_FIELDS = {
    "ev_src": (np.int32, ()), "ev_tgt": (np.int32, ()),
    "ev_meta": (np.int32, (5,)), "ev_delta": (np.float32, (6,)),
}
PRIVATE_FIELDS = {"priv_hand": (np.int32, ()), "priv_deck": (np.int32, ()), "priv_counts": (np.float32, ())}


def prev_turns_lengths(ev_meta, lengths):
    width = ev_meta.shape[1]
    if width == 0:
        return torch.zeros_like(lengths)
    pos = torch.arange(width, device=ev_meta.device)[None, :]
    valid = pos < lengths[:, None]
    kind, is_own, turn = ev_meta[..., 0], ev_meta[..., 1], ev_meta[..., 4]
    opp_or_zero = valid & ((turn == 0) | ((is_own == 0) & (kind != 13)))
    last_opp_turn = turn.masked_fill(~opp_or_zero, -1).amax(dim=1)
    keep = valid & (last_opp_turn[:, None] >= 0) & (turn <= last_opp_turn[:, None])
    return (pos + 1).masked_fill(~keep, 0).amax(dim=1)


def pad_fields(rows, fields, device):
    result = {}
    for key, (dtype, shape) in fields.items():
        width = max((len(row.get(key, ())) for row in rows), default=0)
        target = np.zeros((len(rows), width, *shape), dtype=dtype)
        for i, row in enumerate(rows):
            values = row.get(key)
            if values is not None and len(values):
                target[i, :len(values)] = values
        tensor = torch.from_numpy(target)
        result[key] = tensor.to(device=device, dtype=torch.long if dtype == np.int32 else torch.float32)
    return result


def pack_states(rows, device, privileged=False, config=AutoConfig()):
    rows = normalize_comp_roles_rows(rows, config)
    batch = pad_fields(rows, state_fields(config, privileged), device)
    batch["dense"] = torch.from_numpy(np.stack([row["dense"] for row in rows])).to(device)
    for field, key in (("tok_ids", "tok_mask"), ("act_info", "act_mask")):
        valid = np.arange(batch[field].shape[1])[None, :] < np.array([len(r.get(field, ())) for r in rows])[:, None]
        batch[key] = torch.from_numpy(valid).to(device)
    return batch


def pack_history(rows, device):
    batch = pad_fields(rows, EVENT_FIELDS, device)
    batch["ev_lengths"] = torch.tensor([len(row["ev_src"]) for row in rows], device=device)
    batch["ev_mask"] = (torch.arange(batch["ev_src"].shape[1], device=device)[None, :]
                        < batch["ev_lengths"][:, None])
    return batch


def mask_own_current_turn_actions(batch, state_turns):
    """Compact current-turn own ordinary actions out of a history batch."""
    masked = dict(batch)
    meta = batch["ev_meta"]
    lengths = batch.get("ev_lengths")
    valid = batch.get("ev_mask")
    if valid is None:
        if lengths is None:
            valid = torch.ones(meta.shape[:2], dtype=torch.bool, device=meta.device)
        else:
            valid = torch.arange(meta.shape[1], device=meta.device)[None, :] < lengths[:, None]
    turns = torch.as_tensor(state_turns, device=meta.device, dtype=meta.dtype)
    if turns.ndim != 1 or turns.shape[0] != meta.shape[0]:
        raise ValueError("state_turns must have one value per history row")
    turns = torch.where(turns < 0, turns, turns.clamp_max(63))
    drop = (valid & (meta[..., 4] == turns[:, None]) & meta[..., 1].eq(1)
            & meta[..., 0].ge(1) & meta[..., 0].le(11))
    keep = valid & ~drop
    new_lengths = keep.sum(dim=1)
    width = int(new_lengths.max().item()) if len(new_lengths) else 0
    if width:
        dest = keep.cumsum(dim=1) - 1
        row_idx, src_idx = keep.nonzero(as_tuple=True)
        dst_idx = dest[row_idx, src_idx]
    for key in EVENT_FIELDS:
        values = batch[key]
        compact = values.new_zeros((values.shape[0], width, *values.shape[2:]))
        if width and len(row_idx):
            compact[row_idx, dst_idx] = values[row_idx, src_idx]
        masked[key] = compact
    masked["ev_lengths"] = new_lengths
    masked["ev_mask"] = (torch.arange(width, device=meta.device)[None, :] < new_lengths[:, None])
    if "ev_cursors" in batch:
        cursors = batch["ev_cursors"].clamp_min(0).clamp_max(meta.shape[1])
        prefix = torch.cat((keep.new_zeros((keep.shape[0], 1)), keep.cumsum(dim=1)), dim=1)
        masked["ev_cursors"] = prefix.gather(1, cursors[:, None]).squeeze(1)
    return masked


def encode_counts(items, vocab):
    return [vocab.get(item["Id"], 0) for item in items], [item["Count"] for item in items]


def feature_vector(values, width):
    return [*values[:width], *([0] * max(0, width - len(values)))]


def dense_features(state):
    return state["Dense128"] if "Dense128" in state else state["Dense108"]


def eot_mask_tag_ids(vocab, config):
    if not config.mask_eot_dead_features:
        return frozenset(), frozenset()
    if config.eot_mask_version == 1:
        tag_id = vocab.get("TAG_406", 0)
        return frozenset(), frozenset((tag_id,)) if tag_id > 0 else frozenset()
    global_tags = GLOBAL_DEAD_COUNTER_TAGS_V3 if config.eot_mask_version == 3 else GLOBAL_DEAD_COUNTER_TAGS
    global_ids = frozenset(vocab[tag] for tag in global_tags if vocab.get(tag, 0) > 0)
    eot_ids = global_ids.union(vocab[tag] for tag in EOT_DEAD_TURN_TAGS if vocab.get(tag, 0) > 0)
    return global_ids, eot_ids


def strip_global_dead_tags_row(row, strip_ids, *, version=1):
    canonicalize_slots = version >= 3
    if not strip_ids:
        return _canonicalize_global_slots(row) if canonicalize_slots else row
    removed = [i for i, (card_id, zone) in enumerate(zip(row["tok_ids"], row["tok_zone"]))
               if zone in (6, 7) and card_id in strip_ids]
    if removed:
        row = _remove_global_dead_tokens(row, removed, compact_slots=not canonicalize_slots)
    return _canonicalize_global_slots(row) if canonicalize_slots else row


def _remove_global_dead_tokens(row, removed, *, compact_slots):
    zones = row["tok_zone"]
    removed_set = set(removed)
    slots = row["tok_slot"]
    keep = [i for i in range(len(slots)) if i not in removed_set]
    stripped = row.copy()
    for key in ("tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles"):
        if key in row:
            values = row[key]
            stripped[key] = values[keep] if isinstance(values, np.ndarray) else [values[i] for i in keep]
    if compact_slots:
        removed_slots = {zone: [slots[i] for i in removed if zones[i] == zone] for zone in (6, 7)}
        for j, i in enumerate(keep):
            zone = zones[i]
            if zone in removed_slots:
                stripped["tok_slot"][j] = int(slots[i]) - sum(slots[i] > slot for slot in removed_slots[zone])
    if "act_info" in row:
        # Action pointers are 1-based. Leave invalid out-of-range pointers visible to validation.
        remap = dict.fromkeys((i + 1 for i in removed), -1)
        remap.update((i + 1, j + 1) for j, i in enumerate(keep))
        info = row["act_info"]
        actions = info.copy() if isinstance(info, np.ndarray) else [action.copy() for action in info]
        for action in actions:
            for col in (1, 2):
                action[col] = remap.get(action[col], action[col])
        stripped["act_info"] = actions
    return stripped


def _canonicalize_global_slots(row):
    slots, attrs = row["tok_slot"], row["tok_attrs"]
    slot_rows = [i for i, zone in enumerate(row["tok_zone"]) if zone in (3, 6, 7) and slots[i] != 0]
    hand_rows = [i for i, zone in enumerate(row["tok_zone"])
                 if zone == 3 and (attrs[i][9] != 0 or np.signbit(attrs[i][9]))]
    if not slot_rows and not hand_rows:
        return row
    canonical = row.copy()
    if slot_rows:
        canonical["tok_slot"] = slots.copy()
        for i in slot_rows:
            canonical["tok_slot"][i] = 0
    if hand_rows:
        canonical["tok_attrs"] = attrs.copy()
        for i in hand_rows:
            if not isinstance(attrs, np.ndarray):
                canonical["tok_attrs"][i] = attrs[i].copy()
            canonical["tok_attrs"][i][9] = 0
    return canonical


def mask_eot_dead_features_row(row, tag406_id=0, *, version=1, strip_ids=None, global_strip_ids=()):
    """Return an EOT row with copy-on-write edits to its dense and token fields."""
    if strip_ids is None:
        strip_ids = {tag406_id} if tag406_id > 0 else ()
    if version >= 3 and global_strip_ids:
        strip_ids = frozenset(strip_ids).union(global_strip_ids)
    if version >= 2:
        stripped = strip_global_dead_tags_row(row, strip_ids, version=version)
        masked = stripped.copy()
        masked["dense"] = stripped["dense"].copy()
        masked["dense"][76] = masked["dense"][107] = 0
        attrs = stripped["tok_attrs"]
        masked["tok_attrs"] = attrs.copy()
        for i, (zone, token) in enumerate(zip(stripped["tok_zone"], attrs)):
            if zone == 1:
                attr_index = 11
            elif zone == 3:
                attr_index = 2
            elif zone == 6 and token[0] > .5 and token[3] != 1:
                attr_index = 9
            else:
                continue
            if not isinstance(attrs, np.ndarray):
                masked["tok_attrs"][i] = token.copy()
            masked["tok_attrs"][i][attr_index] = 0
        return masked

    masked = row.copy()
    masked["dense"] = row["dense"].copy()
    masked["dense"][76] = 0
    attrs = row["tok_attrs"]
    zones = row["tok_zone"]
    slots = row["tok_slot"]
    removed = {i for i, (card_id, zone) in enumerate(zip(row["tok_ids"], zones))
               if zone == 6 and card_id in strip_ids}
    removed_slots = [slots[i] for i in removed]
    keep = [i for i in range(len(slots)) if i not in removed]
    for key in ("tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles"):
        if key in row and (removed or key == "tok_attrs"):
            values = row[key]
            masked[key] = values[keep] if isinstance(values, np.ndarray) else [values[i] for i in keep]
    for j, i in enumerate(keep):
        zone = zones[i]
        if zone == 6 and removed_slots:
            masked["tok_slot"][j] = int(slots[i]) - sum(slots[i] > slot for slot in removed_slots)
        attr_index = 11 if zone == 1 else 9 if zone == 6 and attrs[i][0] > .5 else None
        if attr_index is not None:
            if not isinstance(attrs, np.ndarray):
                masked["tok_attrs"][j] = attrs[i].copy()
            masked["tok_attrs"][j][attr_index] = 0
    return masked


def normalize_comp_roles_row(row, comp_role_vocab=8):
    """Fold only the new second-half role for legacy models, without mutating the wire row."""
    # Native slim rows have already been validated against the old 8-role ABI.
    if comp_role_vocab == 8 and isinstance(row, dict) and (raw := row.get("tok_comp_roles")) is not None:
        roles = np.asarray(raw)
        if np.any(roles == 8):
            return {**row, "tok_comp_roles": np.where(roles == 8, 2, roles)}
    return row


def normalize_comp_roles_rows(rows, config):
    if not config.max_comp or config.comp_role_vocab != 8:
        return rows
    return [normalize_comp_roles_row(row, 8) for row in rows]


def encode_state(sample, vocab, actions=True, privileged=False, config=AutoConfig()):
    state = sample["State"]
    deck, deck_counts = encode_counts(state["OwnDeck"], vocab)
    played, played_counts = encode_counts(state["OppPlayed"], vocab)
    tokens = state["Tokens"]
    row = dict(dense=np.asarray(feature_vector(dense_features(state), config.dense_dim), dtype=np.float32),
               deck=deck, deck_counts=deck_counts,
               played=played, played_counts=played_counts, tok_ids=[vocab.get(t["CardId"], 0) for t in tokens],
               tok_zone=[t["Zone"] for t in tokens], tok_slot=[t["Slot"] for t in tokens],
               tok_attrs=[feature_vector(t["Attrs"], config.tok_attr_dim) for t in tokens])
    if config.max_comp:
        row["tok_comp_ids"] = [feature_vector([vocab.get(card, 0) for card in t.get("CompIds", ())],
                                              config.max_comp) for t in tokens]
        row["tok_comp_roles"] = [feature_vector(t.get("CompRoles", ()), config.max_comp) for t in tokens]
    if actions:
        legal = sample.get("Actions", ())
        row["act_info"] = [[a[k] for k in ("ActionType", "SourceTokenIdx", "TargetTokenIdx", "Position", "ChooseOne")]
                           for a in legal]
        row["act_ids"] = [[vocab.get(a.get(k), 0) for k in ("SourceCardId", "TargetCardId")] for a in legal]
        row["act_flags"] = [[a[k] for k in ACTION_FLAGS] for a in legal]
    if privileged and "OppHandIds" in sample and "OppDeckCounts" in sample:
        row["priv_hand"] = [vocab.get(card, 0) for card in sample["OppHandIds"]]
        row["priv_deck"], row["priv_counts"] = encode_counts(sample["OppDeckCounts"], vocab)
    return normalize_comp_roles_row(row, config.comp_role_vocab)


def encode_events(events, vocab):
    return dict(ev_src=[vocab.get(e.get("SourceCardId"), 0) for e in events],
                ev_tgt=[vocab.get(e.get("TargetCardId"), 0) for e in events],
                ev_meta=[[e["EventType"], e["IsOwn"], e["TargetSide"], min(15, max(0, e["TurnStep"])),
                          min(63, max(0, e["Turn"]))] for e in events],
                ev_delta=[e["Delta6"] for e in events])


def _data_files(directory, *patterns):
    # The worker can emit both representations. Never double-count a converted shard.
    by_stem = {}
    for suffix in (".jsonl", ".bin"):
        for pattern in patterns:
            for path in directory.glob(pattern + suffix):
                if path.is_file():
                    by_stem[path.stem] = path
    return sorted(by_stem.values())


def game_directory_files(path):
    v7_folder = path / "shards" if (path / "shards").is_dir() else path
    return (_data_files(path, "games") or _data_files(path, "shard-*")
            or _data_files(v7_folder, "v7_sp_*_s[01]")
            or [f for f in _data_files(path, "*") if not f.stem.endswith(".partial")])


def _data_paths(paths, *, all_files=False):
    if isinstance(paths, (str, Path)):
        paths = [paths]
    result = {}
    for path in map(Path, paths):
        if path.is_dir():
            files = _data_files(path, "*") if all_files else game_directory_files(path)
            if not files:
                raise ValueError(f"No game records found in {path} (expected .bin or .jsonl shards)")
        elif path.is_file():
            files = [path]
        else:
            raise ValueError(f"Expected a shard directory, .bin or .jsonl file: {path}")
        for file in files:
            result[file.resolve()] = None
    return result


@dataclass(frozen=True)
class OfflineGame:
    path: Path
    offset: int  # JSONL byte offset or HPSH row number
    seed: int
    prior_key: Path | None
    # Keep each verified mmap alive for its index lifetime, never redo CRCs per batch.
    shard: Shard | None = field(default=None, repr=False, compare=False)


def _shard_rows(path, prior_key, *, fair=False, require_eot=False, allow_locked_test_seeds=False, forbid=()):
    """Yield local rank, index entry, and an already parsed JSON row when available."""
    with path.open("rb") as stream:
        if stream.read(4) == b"HPSH":
            shard = Shard(path, privileged=not fair)
            if shard.record_kind != (2 if fair else 1):
                raise ValueError(f"Unexpected HPSH record kind in {path}: {shard.root}")
            table = shard.tables[shard.root]
            for i, rank in enumerate(table["NestedRank"]):
                seed = int(table["Seed"][i])
                usable = fair or (table["Winner"][i] in (0, 1, 2) and
                                  (not require_eot or table["EotSamples"][i, 1] > 0))
                entry = (OfflineGame(path, i, seed, prior_key, shard)
                         if usable and not any(lo <= seed <= hi for lo, hi in forbid) else None)
                yield int(rank), entry, None
            return
        if path.suffix.lower() == ".bin":
            raise ValueError(f"Invalid HPSH magic in {path}")

        stream.seek(0)
        number = 0
        while raw := stream.readline():
            if not raw.strip():
                continue
            offset = stream.tell() - len(raw)
            row = json.loads(raw)
            if require_eot and (not isinstance(row, dict) or "Winner" not in row):
                continue  # Legacy value-ft directories may also contain metrics logs.
            seed = row.get("seed") if fair and "seed" in row else row.get("Seed")
            rank = row.get("NestedRank", row.get("nested_rank", number))
            if type(rank) is not int or rank < 0:
                raise ValueError(f"Invalid NestedRank {rank!r} in {path}")
            if type(seed) is int and any(lo <= seed <= hi for lo, hi in forbid):
                yield rank, None, None
                number += 1
                continue
            validate_dev_seed_range(seed, 1, allow_locked_test_seeds=allow_locked_test_seeds)
            usable = fair or (row["Winner"] in (0, 1, 2) and (not require_eot or row.get("EotSamples")))
            yield rank, OfflineGame(path, offset, seed, prior_key) if usable else None, row
            number += 1


def _index_records(shards, *, fair=False, require_eot=False, nested_limit=None, transform=None,
                   unsplit=False, forbid=()):
    # HPSH v1 resets NestedRank to zero at every file. Use canonical path order
    # for nested runs and check explicit JSONL ranks before applying any filters.
    parts = []
    for path in sorted(shards) if nested_limit is not None else shards:
        rows = {}
        for rank, entry, row in _shard_rows(path, shards[path], fair=fair, require_eot=require_eot, forbid=forbid):
            if rank in rows:
                raise ValueError(f"Duplicate NestedRank {rank} in {path}")
            if entry is not None and transform is not None:
                entry = transform(entry, row if row is not None else entry.shard.training_record(entry.offset))
            rows[rank] = entry
        parts.append(rows)
    if any(rows and max(rows) >= len(rows) for rows in parts):
        # JSONL exports may instead carry one explicit rank space across files.
        merged = {rank: entry for rows in parts for rank, entry in rows.items()}
        if len(merged) != sum(map(len, parts)) or max(merged) >= len(merged):
            raise ValueError("NestedRank must cover 0..N-1 without duplicates or gaps")
        parts = [merged]
    entries = [rows[i] for rows in parts for i in range(len(rows))]
    if unsplit and nested_limit is not None:
        prefix = _nested_prefix(entries, nested_limit)
        if any(entry is None for entry in prefix):
            raise ValueError("Unusable record inside the requested NestedRank prefix")
        return prefix
    return [entry for entry in entries if entry is not None]


def _nested_prefix(entries, limit):
    if limit is None:
        return entries
    if type(limit) is not int or not 0 < limit <= len(entries):
        raise ValueError(f"--nested-limit must be a positive integer <= available records ({len(entries)})")
    return entries[:limit]


def index_shard_records(paths, *, fair=False, nested_limit=None):
    """Index unsplit action-Q games or fair roots. Validation sources are supplied separately."""
    entries = _index_records(_data_paths(paths), fair=fair, nested_limit=nested_limit, unsplit=True)
    if not entries:
        raise ValueError("No usable shard records found")
    return entries


def read_games(paths, *, allow_locked_test_seeds=False, nested_limit=None, val_mod=None, forbid=()):
    files = _data_paths(paths)

    if nested_limit is None:
        for path in files:
            for _, entry, row in _shard_rows(path, None, allow_locked_test_seeds=allow_locked_test_seeds, forbid=forbid):
                if entry is not None:
                    yield row if row is not None else entry.shard.training_record(entry.offset)
        return
    entries = _index_records(files, nested_limit=nested_limit, forbid=forbid)
    train = [e for e in entries if val_mod is None or e.seed % val_mod]
    yield from load_indexed_games(_nested_prefix(train, nested_limit))
    if val_mod is not None:
        yield from load_indexed_games(e for e in entries if e.seed % val_mod == 0)


def offline_rollout_shards(directory):
    if directory.is_file():
        return [directory]
    return _data_files(directory, "rollout-*", "sibling-*") or game_directory_files(directory)


def parse_offline_pair(value):
    directory, sep, checkpoint_path = value.partition("=")
    if not sep or not directory or not checkpoint_path:
        raise argparse.ArgumentTypeError("expected DIR=PRIOR_CKPT")
    directory, checkpoint_path = Path(directory), Path(checkpoint_path)
    if not offline_rollout_shards(directory):
        raise argparse.ArgumentTypeError(f"no rollout or sibling .bin/.jsonl shards in {directory}")
    if not checkpoint_path.is_file():
        raise argparse.ArgumentTypeError(f"checkpoint file does not exist: {checkpoint_path}")
    return directory, checkpoint_path


def index_offline_games(pairs, *, nested_limit=None, allow_locked_test_seeds=False):
    shards = {}
    for directory, prior_path in pairs:
        prior_key = prior_path.resolve() if prior_path is not None else None
        for path in offline_rollout_shards(Path(directory)):
            path = path.resolve()
            if shards.setdefault(path, prior_key) != prior_key:
                raise ValueError(f"Conflicting collector checkpoints for {path}")
    if not shards:
        raise ValueError("No rollout or sibling .bin/.jsonl shards found")
    entries = _index_records(shards, nested_limit=nested_limit)
    return _nested_prefix([e for e in entries if e.seed % 10], nested_limit), [e for e in entries if not e.seed % 10]


def _fair_pascal(value):
    if isinstance(value, dict):
        return {"".join(p[:1].upper() + p[1:] for p in key.split("_")): _fair_pascal(item)
                for key, item in value.items()}
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return [_fair_pascal(item) for item in value]
    return value


def load_indexed_games(entries):
    games = []
    for entry in entries:
        if entry.shard is not None:
            row = entry.shard.training_record(entry.offset)
        else:
            with entry.path.open("rb") as stream:
                stream.seek(entry.offset)
                row = json.loads(stream.readline())
            if "root_state" in row or "RootState" in row:
                row = _fair_pascal(row)
        validate_dev_seed_range(row.get("Seed"), 1)
        if row["Seed"] != entry.seed:
            raise ValueError(f"Indexed seed changed in {entry.path} at {entry.offset}")
        if "RootState" in row:
            if row.get("LabelMode") == "first_action" or not row.get("Candidates"):
                raise ValueError("Expected fair sibling labels with candidate endpoint states")
            for candidate in row["Candidates"]:
                if "EndpointState" not in candidate and "EotState" in candidate:
                    candidate["EndpointState"] = candidate.pop("EotState")
        games.append(row)
    return games


def value_game_shards(paths):
    return _data_paths(paths, all_files=True)


def index_value_games(paths, val_mod, *, val_paths=None, nested_limit=None, allow_locked_test_seeds=False):
    train_shards = value_game_shards(paths)
    val_shards = train_shards if val_paths is None else value_game_shards(val_paths)
    entries = _index_records(train_shards, require_eot=True, nested_limit=nested_limit)
    train = [e for e in entries if e.seed % val_mod]
    val = [e for e in entries if not e.seed % val_mod and e.path in val_shards]
    val_only = {path: None for path in val_shards if path not in train_shards}
    if val_only:
        val.extend(e for e in _index_records(val_only, require_eot=True) if not e.seed % val_mod)
    if not train:
        raise ValueError(f"No usable value-ft training games with Seed % {val_mod} != 0")
    if not val:
        raise ValueError(f"No usable value-ft validation games with Seed % {val_mod} == 0")
    return _nested_prefix(train, nested_limit), val


def sample_offline_games(entries, limit, seed):
    by_directory = defaultdict(list)
    for entry in entries:
        by_directory[entry.path.parent].append(entry)
    rng = random.Random(seed)
    pools = deque(by_directory.values())
    for pool in pools:
        rng.shuffle(pool)
    sample = []
    while pools and len(sample) < limit:
        pool = pools.popleft()
        sample.append(pool.pop())
        if pool:
            pools.append(pool)
    return sample


def outcome(game, seat):
    return 0.5 if game["Winner"] == 0 else float(game["Winner"] == seat)


def matchup_keys(game, seat, sample):
    decks = (game["Primary"], game["Opponent"])
    if game["Seat"] != seat:
        decks = decks[::-1]
    dense = dense_features(sample["State"])
    classes = (int(np.argmax(dense[42:53])), int(np.argmax(dense[53:64])))
    return classes, decks[0], decks


def compute_hierarchical_matchup_offsets(games):
    """Fit a class/deck/matchup prior with one observation per game and seat."""
    tables = [defaultdict(lambda: np.zeros(2)) for _ in range(3)]
    wins = count = 0
    for game in games:
        for sample in game["Turn0Samples"]:
            seat = sample["Seat"]
            target = outcome(game, seat)
            for table, key in zip(tables, matchup_keys(game, seat, sample)):
                table[key] += (target, 1)
            wins += target
            count += 1
    mean = (wins + 0.5) / (count + 1)

    def offset(game, seat, sample):
        cls, deck, pair = matchup_keys(game, seat, sample)
        cw, cn = tables[0].get(cls, (0, 0))
        dw, dn = tables[1].get(deck, (0, 0))
        pw, pn = tables[2].get(pair, (0, 0))
        prior = 0.5 * ((cw + 10 * mean) / (cn + 10) + (dw + 10 * mean) / (dn + 10))
        probability = float(np.clip((pw + 12 * prior) / (pn + 12), 0.03, 0.97))
        return math.log(probability / (1 - probability))

    return offset


def set_dense_stats(model, games):
    width = model.config.dense_dim
    total = np.zeros(width, dtype=np.float64)
    squares = np.zeros_like(total)
    count = 0
    for game in games:
        for key in ("Steps", "EotSamples", "Turn0Samples"):
            values = np.asarray([feature_vector(dense_features(s["State"]), width)
                                 for s in game.get(key, ())], dtype=np.float64)
            if len(values):
                if key == "EotSamples" and model.config.mask_eot_dead_features:
                    values[:, 76] = 0
                    if model.config.eot_mask_version in (2, 3):
                        values[:, 107] = 0
                total += values.sum(0)
                squares += np.square(values).sum(0)
                count += len(values)
    mean = total / count
    std = np.sqrt(np.maximum(0, squares / count - mean**2))
    model.dense_mean.copy_(torch.from_numpy(mean))
    model.dense_std.copy_(torch.from_numpy(np.where(std < 0.05, 1, std)))


def encode_trajectory(game, vocab, args, offsets=None, privileged=False, config=AutoConfig()):
    seat_events = [game[f"EventsSeat{seat}"] for seat in (1, 2)]
    histories = [encode_events(events, vocab) for events in seat_events]
    for history in histories:
        for key, (dtype, _) in EVENT_FIELDS.items():
            history[key] = np.asarray(history[key], dtype=dtype)

    rows = []
    fields = state_fields(config, privileged)
    global_strip_ids, eot_strip_ids = eot_mask_tag_ids(vocab, config)
    in_turn = args.in_turn_vf_weight / math.sqrt(max(1, len(game["Steps"])))
    eot_weight = getattr(args, "eot_vf_weight", 1.0)
    for kind, key, weight in ((0, "Steps", in_turn), (1, "EotSamples", eot_weight),
                              (2, "Turn0Samples", args.turn0_weight)):
        for step_index, sample in enumerate(game.get(key, ()) or ()):
            seat = sample["Seat"]
            cursor = sample.get("EventCursor", 0)
            if not 0 <= cursor <= len(histories[seat - 1]["ev_src"]):
                raise ValueError(f"Invalid EventCursor in seed {game['Seed']}, seat {seat}")
            state = encode_state(sample, vocab, actions=kind == 0, privileged=privileged, config=config)
            if kind == 1 and config.mask_eot_dead_features:
                state = mask_eot_dead_features_row(state, version=config.eot_mask_version, strip_ids=eot_strip_ids)
            elif kind != 1 and (global_strip_ids or config.eot_mask_version == 3):
                state = strip_global_dead_tags_row(state, global_strip_ids, version=config.eot_mask_version)
            for field, (dtype, _) in fields.items():
                if field in state:
                    state[field] = np.asarray(state[field], dtype=dtype)
            chosen, soft, delta6 = None, None, None
            search = (None, None, None)
            if kind == 0:
                q, visits, root = (sample.get(key) for key in ("SearchQ", "SearchVisits", "RootValueLogit"))
                n_actions = len(sample["Actions"])
                if q is not None and (len(q) != n_actions or not all(map(math.isfinite, q))):
                    raise ValueError(f"Invalid SearchQ in seed {game['Seed']}, seat {seat}")
                if visits is not None and (len(visits) != n_actions or
                                           any(type(n) is not int or n < 0 for n in visits)):
                    raise ValueError(f"Invalid SearchVisits in seed {game['Seed']}, seat {seat}")
                if root is not None and not math.isfinite(root):
                    raise ValueError(f"Invalid RootValueLogit in seed {game['Seed']}, seat {seat}")
                if q is not None and visits is not None and sum(visits) > 0 and root is None:
                    raise ValueError(f"Missing RootValueLogit in seed {game['Seed']}, seat {seat}")
                search = (q, visits, root)
            if kind == 0 and len(state["act_info"]):
                chosen = sample["ChosenIdx"]
                events = seat_events[seat - 1]
                if cursor < len(events):
                    event = events[cursor]
                    if 1 <= event["EventType"] <= 11 and event["IsOwn"] and event["Turn"] == sample["Turn"]:
                        delta6 = histories[seat - 1]["ev_delta"][cursor]
                probs = sample.get("SoftProbs")
                if len(state["act_info"]) >= 2 and probs is not None:
                    if (len(probs) != len(state["act_info"]) or min(probs) < 0
                            or not math.isclose(sum(probs), 1, abs_tol=1e-5)):
                        raise ValueError("Invalid SoftProbs in expert record")
                    probs = np.asarray(probs, dtype=np.float32)
                    if probs.argmax() == chosen:
                        soft = probs
            hp = (sample.get("OwnHp", 30) - sample.get("OppHp", 30)) / 30
            turns = math.log1p(max(0, game["Turns"] - sample["State"]["Turn"])) / 3
            offset = offsets(game, seat, sample) if offsets else 0
            rows.append((state, seat, cursor, outcome(game, seat), hp, turns, weight,
                         max(0, sample["State"].get("Turn", 0)),
                         offset, kind, step_index, chosen, soft, delta6, search))
    return histories, rows


def trajectory_batch(games, vocab, device, args, offsets=None, privileged=False, config=AutoConfig()):
    encoded = (encode_trajectory(game, vocab, args, offsets, privileged, config) for game in games)
    return pack_trajectories(encoded, device, privileged, config)


def eot_history_batch(inputs, targets, rows):
    """Build one causal history prefix per EOT state row."""
    state, history, history_rows, cursors = inputs
    rows = torch.as_tensor(rows, dtype=torch.long, device=history["ev_src"].device)
    state_batch = {key: value.index_select(0, rows) if torch.is_tensor(value) and value.ndim else value
                   for key, value in state.items()}
    source_rows = history_rows.index_select(0, rows)
    source_cursors = cursors.index_select(0, rows).clamp_min(0).clamp_max(history["ev_src"].shape[1])
    width = int(source_cursors.max().item()) if len(source_cursors) else 0
    if width:
        indices = torch.arange(width, device=history["ev_src"].device)[None, :]
        indices = torch.minimum(indices, source_cursors[:, None].clamp_min(1) - 1)
        prefix = {key: history[key][source_rows[:, None], indices] for key in EVENT_FIELDS}
    else:
        prefix = {key: history[key].new_empty((len(rows), 0, *history[key].shape[2:]))
                  for key in EVENT_FIELDS}
    prefix["ev_lengths"] = source_cursors
    prefix["ev_mask"] = (torch.arange(width, device=source_cursors.device)[None, :] < source_cursors[:, None])
    return state_batch, prefix


def build_enemy_damage_counterfactuals(eot_state, eot_history, state_turns, *, max_events,
                                       include_hero_attack, dmg_values=(1, 2)):
    """Create paired EOT views with a small, armor-first enemy damage perturbation."""
    dense = eot_state["dense"]
    enemy_life = torch.round(dense[:, 3].float() * 10).to(torch.long)
    eligible = torch.nonzero(enemy_life.ge(4), as_tuple=False).flatten()
    if not len(eligible):
        empty_state = {key: value[:0] if torch.is_tensor(value) and value.ndim else value
                       for key, value in eot_state.items()}
        empty_history = {key: value[:0] if torch.is_tensor(value) and value.ndim else value
                         for key, value in eot_history.items()}
        return empty_state, empty_history, eligible, dense.new_empty((0,), dtype=torch.long)

    values = tuple(int(value) for value in dmg_values)
    if values == (1, 2):
        choices = (torch.rand(len(eligible), device=dense.device) >= 0.70).to(torch.long)
    else:
        choices = torch.randint(len(values), (len(eligible),), device=dense.device)
    damages = torch.as_tensor(values, device=dense.device, dtype=torch.long).index_select(0, choices)
    cf_state = {key: value.clone() if torch.is_tensor(value) else value for key, value in eot_state.items()}
    cf_dense = cf_state["dense"]
    selected_dense = cf_dense.index_select(0, eligible)
    armor = torch.round(selected_dense[:, 35].float() * 10).to(torch.long).clamp_min(0)
    armor_hit = torch.minimum(armor, damages)
    hp_hit = damages - armor_hit
    new_life = enemy_life.index_select(0, eligible) - damages
    own_ready = torch.round(selected_dense[:, 31].float() * 5).to(torch.long)
    selected_dense[:, 3] -= damages.to(selected_dense.dtype) / 10
    selected_dense[:, 35] -= armor_hit.to(selected_dense.dtype) / 10
    selected_dense[:, 37] -= hp_hit.to(selected_dense.dtype) / 10
    selected_dense[:, 5] = torch.clamp(12 - new_life, min=0).to(selected_dense.dtype) / 10
    selected_dense[:, 30] = torch.clamp(own_ready - new_life + 1, min=0).to(selected_dense.dtype) / 5
    cf_dense[eligible] = selected_dense

    tok_attrs = cf_state.get("tok_attrs")
    tok_zone = cf_state.get("tok_zone")
    if tok_attrs is not None and tok_zone is not None:
        enemy_mask = tok_zone.index_select(0, eligible).eq(2)
        enemy_index = enemy_mask.to(torch.long).argmax(dim=1)
        attrs = tok_attrs[eligible, enemy_index]
        attrs[:, 1] -= armor_hit.to(attrs.dtype) / 10
        attrs[:, 0] -= hp_hit.to(attrs.dtype) / 10
        tok_attrs[eligible, enemy_index] = attrs

    history = {key: value.index_select(0, eligible).clone() for key, value in eot_history.items()
               if torch.is_tensor(value)}
    if include_hero_attack:
        old_width = history["ev_src"].shape[1]
        target_width = min(max_events, old_width + 1)
        for key in EVENT_FIELDS:
            values_tensor = history[key]
            history[key] = values_tensor.new_zeros((len(eligible), target_width, *values_tensor.shape[2:]))
        old = {key: eot_history[key].index_select(0, eligible) for key in EVENT_FIELDS}
        old_lengths = eot_history["ev_lengths"].index_select(0, eligible).clamp_min(0).clamp_max(old_width)
        if old_width:
            last_is_end = old_lengths.gt(0) & old["ev_meta"][:, :, 0].gather(
                1, (old_lengths.clamp_min(1) - 1)[:, None]).squeeze(1).eq(6)
        else:
            last_is_end = torch.zeros_like(old_lengths, dtype=torch.bool)
        insert_at = torch.where(last_is_end, old_lengths - 1, old_lengths)
        source_start = (old_lengths - (target_width - 1)).clamp_min(0)
        kept_length = (old_lengths - source_start).clamp_max(target_width - 1)
        insert = (insert_at - source_start).clamp_min(0).minimum(kept_length)
        if old_width:
            positions = torch.arange(target_width, device=dense.device)[None, :]
            source = (source_start[:, None] + positions - positions.gt(insert[:, None]).to(torch.long))
            source = source.clamp_max(old_width - 1)
            valid = positions.le(kept_length[:, None]) & positions.ne(insert[:, None])
            for key in EVENT_FIELDS:
                values_tensor = old[key]
                gather_index = source.view(len(eligible), target_width, *([1] * (values_tensor.ndim - 2)))
                history[key] = values_tensor.gather(1, gather_index.expand(-1, -1, *values_tensor.shape[2:]))
                history[key].masked_fill_(~valid.view(len(eligible), target_width, *([1] * (values_tensor.ndim - 2))), 0)
        row_indices = torch.arange(len(eligible), device=dense.device)
        zones = cf_state["tok_zone"][eligible]
        ids = cf_state["tok_ids"][eligible]
        own_ids = ids.gather(1, zones.eq(1).to(torch.long).argmax(dim=1)[:, None]).squeeze(1)
        enemy_ids = ids.gather(1, zones.eq(2).to(torch.long).argmax(dim=1)[:, None]).squeeze(1)
        turns = (torch.as_tensor(state_turns, device=dense.device, dtype=torch.long)[eligible] - 1).clamp(0, 63)
        history["ev_src"][row_indices, insert] = own_ids
        history["ev_tgt"][row_indices, insert] = enemy_ids
        history["ev_meta"][row_indices, insert] = torch.stack((
            turns.new_full(turns.shape, 3), turns.new_full(turns.shape, 1),
            turns.new_full(turns.shape, 2), turns.new_zeros(turns.shape), turns), dim=1)
        history["ev_delta"][row_indices, insert, 2] = -damages.to(history["ev_delta"].dtype) / 10
        history["ev_lengths"] = kept_length + 1
        history["ev_mask"] = (torch.arange(target_width, device=dense.device)[None, :]
                              < history["ev_lengths"][:, None])
    else:
        history["ev_lengths"] = eot_history["ev_lengths"].index_select(0, eligible)
        history["ev_mask"] = eot_history["ev_mask"].index_select(0, eligible)
    cf_state = {key: value.index_select(0, eligible) if torch.is_tensor(value) and value.ndim else value
                for key, value in cf_state.items()}
    return cf_state, history, eligible, damages


def eot_mask_settings(config):
    return config.mask_eot_dead_features, config.eot_mask_version


def reference_trajectory_inputs(reference, config, inputs, games, vocab, args, *, privileged=False):
    if eot_mask_settings(reference.config) == eot_mask_settings(config):
        return inputs
    return trajectory_batch(games, vocab, args.device, args, privileged=privileged, config=reference.config)[0]


def pack_trajectories(games, device, privileged=False, config=AutoConfig()):
    rows, histories, history_rows, cursors = [], [], [], []
    targets, hp, turns, state_turns, weights, offsets_by_row, kinds = [], [], [], [], [], [], []
    step_rows, eot_rows, policy_rows, chosen, soft_targets, private_rows = [], [], [], [], [], []
    searches = []
    delta_rows, delta_chosen, delta_targets = [], [], []
    row_offsets = [0]
    for game_index, (game_histories, game_rows) in enumerate(games):
        history_base = len(histories)
        histories.extend(game_histories)
        for (state, seat, cursor, target, hp_target, turn_target, weight, state_turn, offset, kind,
             step_index, action, soft, delta6, search) in game_rows:
            index = len(rows)
            rows.append(state)
            cursors.append(cursor)
            history_rows.append(history_base + seat - 1)
            targets.append(target)
            hp.append(hp_target)
            turns.append(turn_target)
            state_turns.append(state_turn)
            weights.append(weight)
            offsets_by_row.append(offset)
            kinds.append(kind)
            if kind == 0:
                step_rows.append((index, game_index, step_index))
                if privileged and "priv_hand" in state:
                    private_rows.append(index)
                if action is not None and len(state["act_info"]) >= 2:
                    policy_rows.append(index)
                    chosen.append(action)
                    soft_targets.append(soft)
                    searches.append(search)
                if delta6 is not None:
                    delta_rows.append(index)
                    delta_chosen.append(action)
                    delta_targets.append(delta6)
            elif kind == 1:
                eot_rows.append((index, game_index, step_index))
        row_offsets.append(len(rows))

    def tensor(values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=device)

    batch = pack_states(rows, device, privileged, config)
    soft = np.zeros((len(policy_rows), batch["act_mask"].shape[1]), dtype=np.float32)
    search_q = np.zeros_like(soft)
    search_visits = np.zeros(soft.shape, dtype=np.int64)
    root_v_logit = np.zeros(len(policy_rows), dtype=np.float32)
    has_search_q = np.zeros(len(policy_rows), dtype=bool)
    has_root_v = np.zeros(len(policy_rows), dtype=bool)
    for i, probs in enumerate(soft_targets):
        if probs is not None:
            soft[i, :len(probs)] = probs
    for i, (q, visits, root) in enumerate(searches):
        if q is not None:
            search_q[i, :len(q)] = q
        if visits is not None:
            search_visits[i, :len(visits)] = visits
            has_search_q[i] = q is not None and sum(visits) > 0
        if root is not None:
            root_v_logit[i] = root
            has_root_v[i] = True
    return (batch, pack_history(histories, device), tensor(history_rows, torch.long),
            tensor(cursors, torch.long)), {
        "outcome": tensor(targets), "hp": tensor(hp), "turns": tensor(turns),
        "state_turns": tensor(state_turns, torch.long), "weights": tensor(weights),
        "offsets": tensor(offsets_by_row), "kind": tensor(kinds, torch.long),
        "step_rows": step_rows, "eot_rows": eot_rows, "policy_rows": tensor(policy_rows, torch.long),
        "row_offsets": row_offsets,
        "chosen": tensor(chosen, torch.long),
        "soft": tensor(soft), "private_rows": tensor(private_rows, torch.long),
        "search_q": tensor(search_q), "search_visits": tensor(search_visits, torch.long),
        "root_v_logit": tensor(root_v_logit), "has_root_v": tensor(has_root_v, torch.bool),
        "has_search_q": tensor(has_search_q, torch.bool),
        "delta_rows": tensor(delta_rows, torch.long), "delta_chosen": tensor(delta_chosen, torch.long),
        "delta6": tensor(np.asarray(delta_targets, dtype=np.float32).reshape(-1, 6)),
    }


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def policy_log_probs(logits, mask, temperature=1.0):
    log_probs = (logits / temperature).log_softmax(-1)
    return log_probs.masked_fill(~mask, 0)


def search_q_visited_kl(logits, act_mask, search_q, search_visits, tau):
    visited = act_mask & (search_visits > 0)
    rows = (visited.sum(dim=1) >= 2) & (~visited | torch.isfinite(search_q)).all(dim=1)
    logits = logits[rows]
    if not len(logits):
        return logits.sum()
    visited = visited[rows]
    q = search_q[rows].detach()
    if q.dtype in (torch.float16, torch.bfloat16):
        q = q.float()
    q_prob = q.sigmoid().masked_fill(~visited, -torch.inf)
    centered = q_prob - q_prob.amax(dim=1, keepdim=True)
    # Keep maxima at zero even when tau is too small for the tensor dtype.
    teacher = (centered / tau).masked_fill(centered == 0, 0).masked_fill(~visited, -torch.inf).softmax(dim=1)
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    logp = logits.masked_fill(~visited, -torch.inf).log_softmax(dim=1).masked_fill(~visited, 0)
    return (torch.xlogy(teacher, teacher) - teacher * logp).sum(dim=1).mean()


def root_value_distill_loss(value_logit, policy_rows, root_v_logit, has_root_v):
    valid = has_root_v & torch.isfinite(root_v_logit)
    logits = value_logit[policy_rows[valid]]
    if not len(logits):
        return logits.sum()
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    teacher = root_v_logit[valid].detach().to(logits.dtype).sigmoid()
    return F.binary_cross_entropy_with_logits(logits, teacher)


@torch.no_grad()
def completed_q_target(prior_logits, mask, search_q, search_visits, root_v_logit, c_visit=10.0, c_scale=0.5,
                       q_norm="none", q_norm_eps=0.01):
    prior_logits = prior_logits.float().masked_fill(~mask, -torch.inf)
    prior_probs = prior_logits.softmax(-1)
    visits = search_visits.masked_fill(~mask, 0)
    visited = visits > 0
    q_prob = search_q.float().sigmoid()
    v_root = root_v_logit.float().reshape(-1, 1).sigmoid()
    sum_visits = visits.sum(-1, keepdim=True).float()
    visited_priors = prior_probs * visited
    visited_pi_sum = visited_priors.sum(-1, keepdim=True)
    weighted_q = (visited_priors * q_prob).sum(-1, keepdim=True) / visited_pi_sum.clamp_min(1e-6)
    v_mix = torch.where(visited_pi_sum > 1e-5, (v_root + sum_visits * weighted_q) / (1 + sum_visits), v_root)
    completed_q = torch.where(visited, q_prob, v_mix.clamp(0, 1))
    max_n = visits.max(-1, keepdim=True).values.float()
    if q_norm == "minmax":
        q_min = completed_q.masked_fill(~mask, torch.inf).amin(-1, keepdim=True)
        q_max = completed_q.masked_fill(~mask, -torch.inf).amax(-1, keepdim=True)
        scale = (q_max - q_min).clamp_min(q_norm_eps)
        norm_q = ((completed_q - q_min) / scale).masked_fill(~mask, 0.0)
        sigma = (c_visit + max_n) * c_scale * norm_q
    else:
        sigma = (c_visit + max_n) * c_scale * completed_q
    return (prior_logits + sigma).masked_fill(~mask, -torch.inf).softmax(-1)


def auxiliary_loss(output, targets):
    return (F.smooth_l1_loss(output["aux_hp_diff"], targets["hp"], reduction="none") +
            F.smooth_l1_loss(output["aux_turns_left"], targets["turns"], reduction="none"))


def delta_aux_loss(output, targets):
    predicted = output["pred_delta6"][targets["delta_rows"], targets["delta_chosen"]]
    return F.smooth_l1_loss(predicted, targets["delta6"])


def bc_policy(output, batch, targets, args):
    rows, chosen = targets["policy_rows"], targets["chosen"]
    logits = output["policy_logits"][rows]
    mask = batch["act_mask"][rows]
    logp = policy_log_probs(logits, mask)
    nll = -logp.gather(1, chosen[:, None]).squeeze(1)
    smooth = (1 - args.label_smoothing) * nll - args.label_smoothing * logp.sum(1) / mask.sum(1)
    soft = targets["soft"]
    kl = (torch.xlogy(soft, soft) - soft * logp).sum(dim=1)
    blend = args.soft_kl_weight * soft.sum(1).gt(0)
    return logits, nll, (1 - blend) * smooth + blend * kl


def binary_auc(targets, scores):
    order = np.argsort(scores, kind="stable")
    scores = np.asarray(scores)[order]
    labels = np.asarray(targets)[order]
    wins, losses = int((labels == 1).sum()), int((labels == 0).sum())
    if not wins or not losses:
        return 0.5
    starts = np.flatnonzero(np.r_[True, scores[1:] != scores[:-1]])
    positives = np.add.reduceat((labels == 1).astype(int), starts)
    negatives = np.add.reduceat((labels == 0).astype(int), starts)
    return float((positives * (np.cumsum(negatives) - 0.5 * negatives)).sum() / (wins * losses))


@torch.no_grad()
def validate_bc(model, games, args):
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    labels, scores = [], []
    sot_labels, sot_scores = [], []
    for group in batches(games, args.batch_games):
        inputs, targets = pack_trajectories(group, args.device, config=model.config)
        with autocast(args):
            output = model.forward_game_trajectory(*inputs)
        ce_rows = targets["policy_rows"]
        if len(ce_rows):
            logits, nll, _ = bc_policy(output, inputs[0], targets, args)
            chosen = targets["chosen"][:, None]
            top = logits.topk(min(3, logits.shape[1]), dim=-1).indices
            sums["ce"] += nll.sum().item()
            sums["top1"] += (top[:, :1] == chosen).sum().item()
            sums["top3"] += (top == chosen).any(1).sum().item()
            for key in ("ce", "top1", "top3"):
                counts[key] += len(top)
        logits = output["value_logit"] + targets["offsets"]
        vf = F.binary_cross_entropy_with_logits(logits, targets["outcome"], reduction="none")
        for kind, key in enumerate(("step_vf", "eot_vf", "turn0_vf")):
            select = targets["kind"] == kind
            sums[key] += vf[select].sum().item()
            counts[key] += select.sum().item()
            if kind == 1:
                labels.extend(targets["outcome"][select].tolist())
                scores.extend(logits[select].tolist())
        sot = sot_step_mask(inputs[0]["dense"], targets["kind"])
        sums["sot_vf"] += vf[sot].sum().item()
        counts["sot_vf"] += sot.sum().item()
        sot_labels.extend(targets["outcome"][sot].tolist())
        sot_scores.extend(logits[sot].tolist())
    if not all(counts[key] for key in ("ce", "eot_vf", "turn0_vf")):
        raise ValueError("Validation requires non-forced decisions, EotSamples, and Turn0Samples")
    metrics = {f"val_{key}": total / counts[key] if counts[key] else None for key, total in sums.items()}
    metrics["val_eot_auc"] = binary_auc(labels, scores)
    metrics["val_sot_auc"] = binary_auc(sot_labels, sot_scores)
    metrics["joint_score"] = metrics["val_ce"] + 1.5 * metrics["val_eot_vf"]
    return metrics


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def autocast(args):
    fp16 = getattr(args, "fp16", False)
    return torch.autocast(torch.device(args.device).type, dtype=torch.float16 if fp16 else torch.bfloat16,
                          enabled=args.bf16 or fp16)


def set_train_dropout(model, probability):
    if probability is None:
        return
    model.config = replace(model.config, dropout=probability, value_dropout=probability)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = probability
        elif isinstance(module, Attention):
            module.dropout = probability


def require_training_seeds(args):
    # Keep the compatibility option for standalone readers and command builders only.
    if getattr(args, "allow_locked_test_seeds", False):
        raise ValueError("--allow-locked-test-seeds is forbidden in training")
    validate_dev_seed_range(args.seed, 1)


class TrainingSteps:
    """Optional step budget and fair ruler for the original training modes."""
    def __init__(self, model, vocab, optimizer, args):
        self.limit = getattr(args, "max_steps", None)
        self.step = 0
        self.args = args
        self.model = model
        self.vocab = vocab
        set_train_dropout(model, getattr(args, "train_dropout", None))
        self.scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.limit)
                          if self.limit else None)
        self.val = None
        if getattr(args, "val_fair", None):
            self.val = index_shard_records(args.val_fair, fair=True)
            self.path = args.out / "fair-log.jsonl"
            self.path.write_text("", encoding="utf-8")
        if self.limit or self.val:
            optimizer.register_step_post_hook(self.after_step)

    @property
    def done(self):
        return self.step == self.limit

    def epochs(self, count):
        for epoch in range(1, (self.limit or count) + 1):
            if self.done:
                break
            yield epoch
        self.finish()

    def finish(self):
        if self.val and not self.done and self.step % self.args.eval_every:
            self.log_fair()

    def set_lr(self, optimizer, default):
        if self.limit:
            return optimizer.param_groups[0]["lr"]
        for group in optimizer.param_groups:
            group["lr"] = default
        return default

    def after_step(self, optimizer, args, kwargs):
        self.step += 1
        if self.scheduler:
            self.scheduler.step()
        if self.val and (self.step % self.args.eval_every == 0 or self.done):
            self.log_fair()

    def log_fair(self):
        beta = self.args.fair_delta_v_beta
        metrics = eval_fair_roots(self.model, self.vocab, self.val, eval_mode=self.args.eval_mode,
                                  delta_v_beta=beta)
        line = json.dumps(dict(step=self.step, eval_mode=self.args.eval_mode, delta_v_beta=beta, **metrics),
                          allow_nan=False)
        with self.path.open("a", encoding="utf-8") as log:
            log.write(line + "\n")
        print(line, flush=True)


def bc_config(args, semantic_width):
    settings = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
    settings.setdefault("sem_dim", semantic_width)
    if args.omniscient_critic is not None:
        settings["use_omniscient_critic"] = args.omniscient_critic
    eot_mask_version = getattr(args, "eot_mask_version", None)
    if eot_mask_version is not None:
        settings["eot_mask_version"] = eot_mask_version
    if getattr(args, "mask_eot_dead_features", None) or eot_mask_version in (2, 3):
        settings["mask_eot_dead_features"] = True
    config = model_config(settings)
    if config.sem_dim != semantic_width:
        raise ValueError("Semantic embedding width must match AutoConfig.sem_dim")
    return config


def card_delta_group(model, *, lr, wd, lr_mult=1., card_wd=None):
    if lr_mult == 1. and card_wd is None:
        return None
    if not math.isfinite(lr_mult) or lr_mult < 0 or (card_wd is not None and
                                                     (not math.isfinite(card_wd) or card_wd < 0)):
        raise ValueError("Card delta LR multiplier and weight decay must be finite and nonnegative")
    param = model.card_delta.weight
    if not param.requires_grad:
        return None
    group = dict(params=[param], weight_decay=wd if card_wd is None else card_wd)
    if lr is not None:
        group["lr"] = lr * lr_mult
    elif lr_mult != 1.:
        raise ValueError("A base learning rate is required for a card delta LR multiplier")
    return group


def bc_optimizer(model, args):
    standard, head = [], []
    delta = card_delta_group(model, lr=args.lr, wd=args.wd,
                             lr_mult=getattr(args, "card_delta_lr_mult", 1.0),
                             card_wd=getattr(args, "card_delta_wd", None))
    for name, param in model.named_parameters():
        if not param.requires_grad or (delta is not None and name == "card_delta.weight"):
            continue
        (head if name.startswith(("value_head.", "card_delta.")) else standard).append(param)
    groups = [dict(params=standard), dict(params=head, weight_decay=0.05)]
    if delta is not None:
        groups.append(delta)
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
    return optimizer


def bc_epoch_scheduler(optimizer, epochs):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: 0.1 + 0.45 * (1 + math.cos(math.pi * epoch / epochs)))


def sot_step_mask(dense, kind):
    # EOT and opening rows can also have a zero turn step; only Steps belong here.
    return (kind == 0) & (torch.round(dense[:, 107] * 10) == 0)


def sot_value_loss(vf, dense, kind):
    selected = sot_step_mask(dense, kind)
    return vf[selected].sum() / selected.sum().clamp_min(1)


def check_bc_init_path(path):
    if path is None:
        return

    def forbidden(candidate):
        normalized = str(candidate).casefold()
        return any(part in normalized for part in ("r5-3722", "r5_3722", "r2-train"))

    if forbidden(path) or forbidden(Path(path).resolve()):
        raise ValueError(f"Refusing --init-ckpt with protected path: {path}")


def train_bc(args):
    init_ckpt = getattr(args, "init_ckpt", None)
    check_bc_init_path(init_ckpt)
    require_training_seeds(args)
    if init_ckpt is None:
        vocab, semantic = load_semantic(args.embeddings)
        config = bc_config(args, semantic.shape[1])
        model = AutoStoneNet(len(vocab) + 1, config, semantic).to(args.device)
    else:
        model, vocab = load_checkpoint(init_ckpt, device=args.device)
        config = model.config
    search_q_kl_weight = getattr(args, "search_q_kl_weight", 0.0)
    root_v_distill_weight = getattr(args, "root_v_distill_weight", 0.0)
    search_q_tau = getattr(args, "search_q_tau", 0.033)
    train, val = [], []
    for game in read_games(args.expert_dirs, forbid=seed_ranges(FORBID) + seed_ranges(getattr(args, "forbid_seeds", "")),
                           nested_limit=args.nested_limit, val_mod=20):
        (val if game["Seed"] % 20 == 0 else train).append(game)
    if not train or not val or not any(game.get("EotSamples") for game in train):
        raise ValueError("BC requires training and Seed % 20 == 0 holdout games with EotSamples")
    if init_ckpt is None:
        set_dense_stats(model, train)
    offsets = compute_hierarchical_matchup_offsets(train) if args.use_matchup_offset else None
    privileged = model.priv_critic is not None
    train = [encode_trajectory(game, vocab, args, offsets, privileged, config) for game in train]
    val = [encode_trajectory(game, vocab, args, offsets, config=config) for game in val]
    optimizer = bc_optimizer(model, args)
    steps = TrainingSteps(model, vocab, optimizer, args)
    if not steps.limit:
        lr_scheduler = bc_epoch_scheduler(optimizer, args.epochs)
    history = []
    best = math.inf
    rng = random.Random(args.seed)
    for epoch in steps.epochs(args.epochs):
        rng.shuffle(train)
        model.train()
        losses, delta_losses = [], []
        for group in batches(train, args.batch_games):
            inputs, targets = pack_trajectories(group, args.device, privileged, config)
            use_delta = model.delta_head is not None and args.delta_aux_weight > 0 and len(targets["delta_rows"]) > 0
            with autocast(args):
                output = model.forward_game_trajectory(*inputs, privileged=privileged, return_aux=use_delta)
            loss = output["value_logit"].sum() * 0
            policy_rows = targets["policy_rows"]
            if len(policy_rows):
                logits, _, policy_loss = bc_policy(output, inputs[0], targets, args)
                loss = loss + policy_loss.mean()
                if search_q_kl_weight > 0:
                    searched = targets["has_search_q"]
                    loss = loss + search_q_kl_weight * search_q_visited_kl(
                        logits[searched], inputs[0]["act_mask"][policy_rows[searched]],
                        targets["search_q"][searched], targets["search_visits"][searched], search_q_tau)
                if root_v_distill_weight > 0:
                    loss = loss + root_v_distill_weight * root_value_distill_loss(
                        output["value_logit"], policy_rows, targets["root_v_logit"], targets["has_root_v"])
            if use_delta:
                delta_loss = delta_aux_loss(output, targets)
                delta_losses.append(delta_loss.detach().item())
                loss = loss + args.delta_aux_weight * delta_loss
            vf = F.binary_cross_entropy_with_logits(output["value_logit"] + targets["offsets"],
                                                    targets["outcome"], reduction="none")
            loss = loss + weighted_mean(vf + args.aux_weight * auxiliary_loss(output, targets), targets["weights"])
            if getattr(args, "sot_vf_weight", 0.0) > 0:
                loss = loss + args.sot_vf_weight * sot_value_loss(vf, inputs[0]["dense"], targets["kind"])
            private = targets["private_rows"]
            if len(private):
                loss = loss + args.priv_vf_weight * F.binary_cross_entropy_with_logits(
                    output["priv_value_logit"][private], targets["outcome"][private])
            losses.append(optimize(model, optimizer, loss))
            if steps.done:
                break
        if not steps.limit:
            lr_scheduler.step()
        metrics = dict(epoch=epoch, train_loss=float(np.mean(losses)), **validate_bc(model, val, args))
        if steps.limit:
            metrics.update(step=steps.step)
            if steps.done:
                save_checkpoint(args.out / "final.pt", model, vocab, epoch=epoch, step=steps.step)
        if delta_losses:
            metrics["train_delta_loss"] = float(np.mean(delta_losses))
        history.append(metrics)
        if metrics["joint_score"] < best:
            best = metrics["joint_score"]
            best_epoch = epoch
            save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch)
        summary = dict(train_games=len(train), val_games=len(val), best_epoch=best_epoch,
                       **history[best_epoch - 1], epochs=history)
        (args.out / "bc-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)


def finish_optimizer_step(model, optimizer, device):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if sys.platform == "win32" and device.type == "cuda" and torch.cuda.memory_reserved(device) > 2 * 1024**3:
        torch.cuda.empty_cache()


def optimize(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    finish_optimizer_step(model, optimizer, loss.device)
    return loss.detach().item()


def worker_command(args, mode, **options):
    if getattr(args, "allow_locked_test_seeds", False):
        options["allow_locked_test_seeds"] = 1
    if getattr(args, "deck_schedule", "legacy") != "legacy":
        options["deck_schedule"] = args.deck_schedule
    return [str(args.dotnet), str(args.worker.resolve()), mode, *(f"{key}={value}" for key, value in options.items())]


def run_worker(command, timeout=3600):
    result = subprocess.run(command, cwd=EXP, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode:
        raise RuntimeError(f"{command[2]} exited with {result.returncode}\n{result.stdout}\n{result.stderr}")
    for line in reversed(result.stdout.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"{command[2]} did not report JSON metrics\n{result.stdout}")


@contextmanager
def gpu_server(args, ckpt0, ckpt1=None):
    import os
    from autostone_gpu_server import control_rpc

    command = [sys.executable, "-u", str(EXP / "autostone_gpu_server.py"), "--port", str(args.port),
               "--device", args.device, "--ckpt0", str(ckpt0.resolve())]
    if ckpt1 is not None:
        command.extend(("--ckpt1", str(ckpt1.resolve())))
    if args.bf16:
        command.append("--bf16")
    if args.compile:
        command.append("--compile")
    if getattr(args, "ipc", "tcp") == "shm":
        command.append("--enable-shm")
        if getattr(args, "shm_slots", 2) != 2:
            command.extend(("--shm-slots", str(args.shm_slots)))
    fast_batch = getattr(args, "fast_batch", None)
    fast_coalesce_us = getattr(args, "fast_coalesce_us", 0)
    padded = getattr(args, "padded_coarse", False)
    fp16 = getattr(args, "fast_dtype", "bf16") == "fp16"
    if (getattr(args, "async_batch", 0) or getattr(args, "wire_layout", "slim") == "tensor"
            or padded or fp16 or fast_batch or fast_coalesce_us):
        command.append("--fast-sampling")
        if getattr(args, "async_batch", 0):
            command.append("--async-batch")
        command.extend(("--fast-batch", str(fast_batch or 512)))
        if fast_coalesce_us:
            command.extend(("--fast-coalesce-us", str(fast_coalesce_us)))
        if padded:
            command.append("--padded-coarse")
        if fp16:
            command.extend(("--fast-dtype", "fp16"))
    if getattr(args, "mask_eot_dead_features", None):
        command.append("--mask-eot-dead-features")
    if getattr(args, "eot_mask_version", None) is not None:
        command.extend(("--eot-mask-version", str(args.eot_mask_version)))
    launch = {}
    raw_native = os.environ.get("AUTOSTONE_NATIVE_SERVER", "").strip()
    default_native = (EXP / "native_infer/target/release/autostone_server.exe").resolve()
    if raw_native.lower() in ("0", "false", "off", "no", "python"):
        native = None
    elif raw_native and raw_native.lower() not in ("1", "true", "on", "yes", "auto"):
        native = raw_native
    elif str(args.device).startswith("cuda") and default_native.is_file():
        native = str(default_native)
    else:
        native = None
    if native:
        command[:3] = [native]
        env = os.environ.copy()
        env.setdefault("PYTHON", sys.executable)
        torch_lib = Path(env.get("TORCH_ROOT", Path(torch.__file__).parent)) / "lib"
        cuda_bin = env.get("CUDA_BIN")
        if not cuda_bin:
            cu128_bin = Path(sys.prefix).parent / "hearthpilot_cu128_dev/Library/bin"
            if cu128_bin.is_dir():
                cuda_bin = str(cu128_bin)
        env["PATH"] = os.pathsep.join(filter(None, (str(torch_lib), cuda_bin, env.get("PATH"))))
        launch["env"] = env
    with subprocess.Popen(command, cwd=EXP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", **launch) as process:
        messages = Queue()

        def read_output():
            for line in process.stdout:
                if line.startswith("READY "):
                    messages.put(int(line.split()[1]))
                else:
                    print(line, file=sys.stderr, end="")
            messages.put(None)

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        port = None
        try:
            try:
                port = messages.get(timeout=120)
            except Empty as error:
                raise RuntimeError("AutoStone GPU server startup timed out") from error
            if port is None:
                raise RuntimeError(f"AutoStone GPU server exited during startup ({process.poll()})")
            yield port
        finally:
            if port is not None and process.poll() is None:
                try:
                    control_rpc(port, "shutdown")
                    process.wait(timeout=10)
                except (OSError, RuntimeError, subprocess.TimeoutExpired):
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            reader.join(timeout=5)


def grouped_advantages(games, group_k):
    groups = defaultdict(list)
    for i, game in enumerate(games):
        groups[(game["Seed"], game["Seat"])].append(i)
    result = np.zeros(len(games), dtype=np.float32)
    deviations = []
    for indices in groups.values():
        if group_k < 2 or len(indices) < 2:
            continue
        rewards = np.array([outcome(games[i], games[i]["Seat"]) for i in indices])
        std = float(rewards.std())
        result[indices] = (rewards - rewards.mean()) / max(std, 0.25)
        deviations.append(std)
    return result, deviations


def progress_pbrs_weight(args, iteration):
    coef = float(getattr(args, "progress_pbrs_coef", 0.0))
    zero_iter = int(getattr(args, "progress_pbrs_zero_iter", 0))
    if coef <= 0.0:
        return 0.0
    if zero_iter <= 0:
        return coef
    if iteration >= zero_iter or zero_iter == 1:
        return 0.0
    return coef * (zero_iter - iteration) / (zero_iter - 1)


PORTAL_PROGRESS = {"TIME_020t2": 0., "TIME_020t3": .25, "TIME_020t4": .5, "TIME_020t5": .75}
NZOTH_PAYOFFS = ("BE_017", "BE_703")
OWN_CARD_ZONES = (1, 2, 3, 4)  # Worker hand/board are 3/4; accept 1/2 card observations too.
PROGRESS_TOKEN_NAMES = ("GLOBAL_CTHUN_PROGRESS", "GLOBAL_RAFAAM_PROGRESS",
                        "GLOBAL_PENDING_QUEST_REWARD", "GLOBAL_COMPLETED_RITUALS",
                        *PORTAL_PROGRESS, "TIME_020")


def public_progress_components(state, has_nzoth_payoff=False, *, opponent=False):
    """Return weighted milestones, active quests and public payoff evidence for one observation."""
    def fraction(value):
        return min(1.0, max(0.0, float(value)))

    dense = state.get("Dense128", ())
    side = int(opponent)

    def counter(index):
        return fraction(dense[index + side]) if len(dense) > index + side else 0.

    cthun, herald, imbue = counter(108), counter(110), counter(112)
    rafaam = broxigar = rituals = pool = 0.
    quests = {}
    if not opponent:
        pool = counter(114)
        for card in state.get("OwnDeck", ()) or ():
            if card.get("Count", 1) <= 0:
                continue
            card_id = card.get("Id")
            broxigar = max(broxigar, PORTAL_PROGRESS.get(card_id, 0.))
            has_nzoth_payoff |= card_id in NZOTH_PAYOFFS
    for tok in state.get("Tokens", ()) or ():
        zone, card_id = tok.get("Zone"), tok.get("CardId") or ""
        if not opponent and zone in OWN_CARD_ZONES:
            has_nzoth_payoff |= card_id in NZOTH_PAYOFFS
            if card_id == "TIME_020":
                broxigar = 1.
            else:
                broxigar = max(broxigar, PORTAL_PROGRESS.get(card_id, 0.))
        if zone != 6 + side:
            continue
        if not opponent:
            broxigar = max(broxigar, PORTAL_PROGRESS.get(card_id, 0.))
        attrs = tok.get("Attrs") or ()
        if len(attrs) <= 8:
            continue
        value = fraction(attrs[8])
        if card_id == "GLOBAL_CTHUN_PROGRESS":
            cthun = max(cthun, value)
        elif card_id == "GLOBAL_RAFAAM_PROGRESS":
            rafaam = max(rafaam, value)
        elif card_id == "GLOBAL_COMPLETED_RITUALS":
            rituals = max(rituals, fraction(float(attrs[8]) * 3))
        elif card_id == "GLOBAL_NZOTH_DR_POOL":
            pool = max(pool, value)
        elif card_id != "GLOBAL_PENDING_QUEST_REWARD" and float(attrs[2]) > .5:
            quests[card_id] = max(quests.get(card_id, 0.), value)

    return (cthun, rafaam, broxigar, .5 * herald, .5 * imbue,
            .5 * pool if has_nzoth_payoff else 0., .4 * rituals), quests, has_nzoth_payoff


def trajectory_progress_potentials(steps):
    """Accumulate public progress for one chronological game/seat trajectory."""
    phis = np.zeros(len(steps), dtype=np.float32)
    peaks = ()
    has_nzoth_payoff = False
    quest_progress = {}
    for i, step in enumerate(steps):
        state = step.get("State") or {}
        components, active_quests, has_nzoth_payoff = public_progress_components(state, has_nzoth_payoff)
        peaks = tuple(map(max, peaks, components)) if peaks else components
        # A missing observation is not evidence that an active quest completed.
        if step.get("State") is not None:
            for qid in quest_progress:
                quest_progress[qid] = max(quest_progress[qid], active_quests.get(qid, 1.0))
            for qid, value in active_quests.items():
                quest_progress.setdefault(qid, value)
        phis[i] = sum(peaks) + sum(quest_progress.values())
    return phis


def turn_gae(steps, baselines, final_reward, lam_turn, pbrs_coef, progress_pbrs_coef=0.0,
             progress_pbrs_gamma=1.0):
    rewards = np.zeros(len(steps), dtype=np.float32)
    rewards[-1] = final_reward
    boundaries = [step["Actions"][step["ChosenIdx"]]["ActionType"] == END_TURN for step in steps]
    if pbrs_coef:
        potential = 0.0
        for i, step in enumerate(steps):
            if boundaries[i] and step.get("PbrsEotValue") is not None:
                logit = max(-20.0, min(20.0, float(step["PbrsEotValue"])))
                new_potential = 1.0 / (1.0 + math.exp(-logit))
                rewards[i] += pbrs_coef * (new_potential - potential)
                potential = new_potential
        rewards[-1] -= pbrs_coef * potential
    if progress_pbrs_coef:
        # Keep intermediate differences and terminal cancellation above float32 precision.
        rewards = rewards.astype(np.float64)
        phis = trajectory_progress_potentials(steps).astype(np.float64)
        for i in range(len(steps) - 1):
            rewards[i] += progress_pbrs_coef * (progress_pbrs_gamma * phis[i + 1] - phis[i])
        # The absorbing terminal state has zero potential.
        rewards[-1] -= progress_pbrs_coef * phis[-1]
    next_value = running = 0.0
    advantages = np.zeros_like(rewards)
    for i in reversed(range(len(steps))):
        delta = rewards[i] + next_value - baselines[i]
        running = delta + (lam_turn if boundaries[i] else 1.0) * running
        advantages[i] = running
        next_value = baselines[i]
    return advantages


def apply_eot_td_targets(fair, games, eot_rows, old_values, args):
    by_game_seat = defaultdict(list)
    for row, game_index, sample_index in eot_rows:
        sample = games[game_index]["EotSamples"][sample_index]
        by_game_seat[game_index, sample["Seat"]].append((row, sample))
    rows, eot_targets = [], []
    for (game_index, seat), entries in by_game_seat.items():
        reward = outcome(games[game_index], seat)
        td = reward
        for row, _ in sorted(entries, key=lambda entry: (entry[1]["Turn"], entry[1]["EventCursor"]),
                             reverse=True):
            rows.append(row)
            eot_targets.append((1 - args.td_weight) * reward + args.td_weight * td)
            td = (1 - args.lam_turn) * old_values[row] + args.lam_turn * td
    fair[rows] = fair.new_tensor(eot_targets).clamp(0, 1)


def prepare_online_targets(games, targets, args, group_adv, private_values, rollout_value_logits=None,
                           *, fresh_values=None, progress_pbrs_coef=0.0):
    is_exit = getattr(args, "mode", "grpo") == "exit"
    fair = targets["outcome"].clone()
    policy = np.zeros(len(fair), dtype=np.float32)
    by_game_seat = defaultdict(list)
    for row, game_index, step_index in targets["step_rows"]:
        step = games[game_index]["Steps"][step_index]
        by_game_seat[game_index, step["Seat"]].append((row, step))
    for (game_index, seat), entries in by_game_seat.items():
        game = games[game_index]
        rows, steps = zip(*entries)
        reward = outcome(game, seat)
        if fresh_values is None:
            base = np.array([0.5 if step.get("OldValueProb") is None else step["OldValueProb"]
                             for step in steps], dtype=np.float32)
        else:
            base = np.array([fresh_values[row] for row in rows], dtype=np.float32)
        baseline = np.array([private_values.get(row, value) for row, value in zip(rows, base)], dtype=np.float32)
        unshaped = turn_gae(steps, base, reward, args.lam_turn, 0.0, progress_pbrs_coef=0.0) + base
        fair[list(rows)] = torch.as_tensor((1 - args.td_weight) * reward + args.td_weight * unshaped,
                                         device=args.device).clamp(0, 1)
        recorded = [i for i, step in enumerate(steps) if step.get("OldLogProb") is not None]
        if recorded and not is_exit:
            paired_adv = group_adv[game_index] if seat == game["Seat"] else -group_adv[game_index]
            shaped = turn_gae(
                steps, baseline, reward, args.lam_turn, args.pbrs_coef,
                progress_pbrs_coef=progress_pbrs_coef, progress_pbrs_gamma=getattr(args, "progress_pbrs_gamma", 1.0))
            policy[[rows[i] for i in recorded]] = paired_adv + args.gae_weight * shaped[recorded]
    if is_exit and rollout_value_logits is not None and targets["eot_rows"]:
        old_values = rollout_value_logits.detach().float().sigmoid().tolist()
        apply_eot_td_targets(fair, games, targets["eot_rows"], old_values, args)
    return fair, torch.from_numpy(policy).to(args.device)


def schedule(start, end, fraction):
    return end + (start - end) * (1 + math.cos(math.pi * fraction)) / 2


def bc_anchor_weight(args, iteration, fraction):
    if args.anchor_mode == "self":
        return 0.0
    if args.anchor_mode == "decay":
        if iteration >= args.kl_bc_zero_iter:
            return 0.0
        return args.kl_bc_start * (args.kl_bc_zero_iter - iteration) / (args.kl_bc_zero_iter - 1)
    return schedule(args.kl_bc_start, args.kl_bc_end, fraction)


def split_own_games(games, *, by_seed=False):
    if by_seed or len(games) >= 20:
        train = [game for game in games if game["Seed"] % 10]
        val = [game for game in games if game["Seed"] % 10 == 0]
        if by_seed or all(any(game.get("EotSamples") for game in group) for group in (train, val)):
            return train, val
    return games, []


@torch.no_grad()
def collector_rollout_outputs(group, prior_keys, prior_models, inputs, targets, vocab, args, config):
    by_prior = defaultdict(list)
    for game_index, prior_key in enumerate(prior_keys):
        by_prior[prior_key].append(game_index)
    with autocast(args):
        if len(by_prior) == 1:
            prior = prior_models[prior_keys[0]]
            if prior.config == config:
                return prior.forward_game_trajectory(*inputs)

        offsets = targets["row_offsets"]
        mask = inputs[0]["act_mask"]
        values = torch.zeros(offsets[-1], device=mask.device, dtype=torch.float32)
        policy = torch.full(mask.shape, -torch.inf, device=mask.device, dtype=torch.float32)
        for prior_key, indices in by_prior.items():
            indices = [i for i in indices if offsets[i] != offsets[i + 1]]
            if not indices:
                continue
            prior = prior_models[prior_key]
            sub_inputs, sub_targets = trajectory_batch([group[i] for i in indices], vocab, args.device,
                                                       args, config=prior.config)
            sub = prior.forward_game_trajectory(*sub_inputs)
            sub_offsets = sub_targets["row_offsets"]
            for j, i in enumerate(indices):
                dest = slice(offsets[i], offsets[i + 1])
                src = slice(sub_offsets[j], sub_offsets[j + 1])
                values[dest] = sub["value_logit"][src]
                policy[dest, :sub["policy_logits"].shape[1]] = sub["policy_logits"][src]
    return {"value_logit": values, "policy_logits": policy}


@torch.no_grad()
def validate_own_games(model, rollout_policy, games, vocab, args, *, prior_models=None, init_policy=None):
    if games:
        model.eval()
    if init_policy is None:
        init_policy = rollout_policy
    delta_enabled = getattr(args, "delta_w_adv", 0.0) > 0
    aux_teacher = delta_aux_teacher(args)
    measure_siblings = model.delta_adv_head is not None and (delta_enabled or prior_models is not None)
    anchor_enabled = getattr(args, "value_anchor_weight", 0.0) > 0
    measure_anchor = anchor_enabled or measure_siblings
    labels, scores = [], []
    value_loss = policy_kl = 0.0
    turn0_labels, turn0_scores = [], []
    turn0_loss = 0.0
    policy_count = 0
    list_sum = list_weight_sum = top1 = pair_hits = pairs = group_count = 0
    aux_list_sum = aux_weight_sum = aux_hits = aux_pairs = 0
    anchor_sum = anchor_count = 0
    for items in batches(games, args.batch_games):
        group = items if prior_models is None else load_indexed_games(items)
        inputs, targets = trajectory_batch(group, vocab, args.device, args, config=model.config)
        with autocast(args):
            output = model.forward_game_trajectory(*inputs)
        is_eot = targets["kind"] == 1
        eot_values = output["value_logit"][is_eot]
        eot_outcomes = targets["outcome"][is_eot]
        value_loss += F.binary_cross_entropy_with_logits(eot_values, eot_outcomes, reduction="sum").item()
        labels.extend(eot_outcomes.tolist())
        scores.extend(eot_values.tolist())
        is_turn0 = targets["kind"] == 2
        turn0_values = output["value_logit"][is_turn0]
        turn0_outcomes = targets["outcome"][is_turn0]
        turn0_loss += F.binary_cross_entropy_with_logits(turn0_values, turn0_outcomes, reduction="sum").item()
        turn0_labels.extend(turn0_outcomes.tolist())
        turn0_scores.extend(turn0_values.tolist())
        select = targets["has_search_q"]
        rows = targets["policy_rows"][select]
        reference = output if model is init_policy else None
        if len(rows):
            if prior_models is not None:
                prior_keys = [entry.prior_key for entry in items]
                rollout = (output if all(prior_models[key] is model for key in prior_keys) else
                           collector_rollout_outputs(group, prior_keys, prior_models, inputs, targets,
                                                     vocab, args, model.config))
                if measure_anchor and all(prior_models[key] is init_policy for key in prior_keys):
                    reference = rollout
            else:
                with autocast(args):
                    rollout = (output if model is rollout_policy else rollout_policy.forward_game_trajectory(
                        *reference_trajectory_inputs(rollout_policy, model.config, inputs, group, vocab, args)))
                if rollout_policy is init_policy:
                    reference = rollout
            target = search_policy_target(rollout, inputs[0], targets, select, args)
            logp = policy_log_probs(output["policy_logits"][rows], inputs[0]["act_mask"][rows])
            policy_kl += (torch.xlogy(target, target) - target * logp).sum().item()
            policy_count += len(rows)
        if measure_anchor:
            if reference is None:
                with autocast(args):
                    reference = init_policy.forward_game_trajectory(
                        *reference_trajectory_inputs(init_policy, model.config, inputs, group, vocab, args))
            value = output["value_logit"].float()
            anchor_sum += F.mse_loss(value, reference["value_logit"].float(), reduction="sum").item()
            anchor_count += value.numel()
        if measure_siblings:
            groups = [sibling for game in group for sibling in delta_groups(game, args)]
            for chunk in batches(groups, args.delta_max_groups_per_step):
                list_loss, top, hits, count = delta_sibling_loss(model, chunk, vocab, args, metrics=True)
                chunk_weight = sum(g.weight for g in chunk)
                list_sum += chunk_weight * list_loss.item()
                list_weight_sum += chunk_weight
                top1 += top
                pair_hits += hits
                pairs += count
                group_count += len(chunk)
        if aux_teacher:
            groups = [sibling for game in group for sibling in delta_groups(game, args, teacher=aux_teacher)]
            for chunk in batches(groups, args.delta_max_groups_per_step):
                aux_loss, _, hits, count = delta_sibling_loss(model, chunk, vocab, args, metrics=True,
                                                             teacher_tau=args.delta_aux_tau)
                chunk_weight = sum(g.weight for g in chunk)
                aux_list_sum += chunk_weight * aux_loss.item()
                aux_weight_sum += chunk_weight
                aux_hits += hits
                aux_pairs += count
    metrics = dict(val_eot_vf=value_loss / len(labels) if labels else None,
                   val_eot_auc=binary_auc(labels, scores) if labels else None,
                   val_turn0_vf=turn0_loss / len(turn0_labels) if turn0_labels else None,
                   val_turn0_auc=binary_auc(turn0_labels, turn0_scores) if turn0_labels else None,
                   val_policy_kl=policy_kl / policy_count if policy_count else None)
    if delta_enabled or group_count:
        metrics.update(val_list_loss=list_sum / list_weight_sum if list_weight_sum else None,
                       val_top1_acc=top1 / group_count if group_count else None,
                       val_pair_acc=pair_hits / pairs if pairs else None)
    if delta_enabled or group_count or anchor_enabled:
        metrics["val_value_anchor_mse"] = anchor_sum / anchor_count if anchor_count else None
    if aux_teacher:
        metrics.update(delta_aux_validation_metrics(args, metrics.get("val_list_loss"), aux_list_sum,
                                                    aux_weight_sum, aux_hits, aux_pairs))
    return metrics


def search_policy_target(rollout_output, batch, targets, select, args):
    rows = targets["policy_rows"][select]
    return completed_q_target(rollout_output["policy_logits"][rows], batch["act_mask"][rows],
                              targets["search_q"][select], targets["search_visits"][select],
                              targets["root_v_logit"][select], args.gumbel_cvisit, args.gumbel_cscale,
                              args.q_norm, args.q_norm_eps)


@torch.no_grad()
def dry_run_target_kl(entries, prior_models, vocab, args, config):
    kls = []
    for items in batches(entries, args.batch_games):
        group = load_indexed_games(items)
        inputs, targets = trajectory_batch(group, vocab, args.device, args, config=config)
        select = targets["has_search_q"]
        rows = targets["policy_rows"][select]
        if not len(rows):
            continue
        output = collector_rollout_outputs(group, [entry.prior_key for entry in items], prior_models,
                                           inputs, targets, vocab, args, config)
        target = search_policy_target(output, inputs[0], targets, select, args)
        logp = policy_log_probs(output["policy_logits"][rows], inputs[0]["act_mask"][rows])
        kls.extend((torch.xlogy(target, target) - target * logp).sum(-1).tolist())
    return dict(games=len(entries), steps=len(kls), q_norm=args.q_norm, q_norm_eps=args.q_norm_eps,
                gumbel_cvisit=args.gumbel_cvisit, gumbel_cscale=args.gumbel_cscale,
                target_kl_mean=float(np.mean(kls)) if kls else None,
                target_kl_median=float(np.median(kls)) if kls else None,
                target_kl_p90=float(np.percentile(kls, 90)) if kls else None)


def reverse_policy_kl(logp, anchor_logp, mask):
    return (logp.exp() * mask * (logp - anchor_logp)).sum(-1).mean()


def online_update(model, anchor, rollout_policy, optimizer, group, vocab, args, group_adv, kl_weight,
                  bc_weight, expert_game, *, prior_keys=None, prior_models=None, init_policy=None,
                  progress_pbrs_coef=0.0):
    privileged = model.priv_critic is not None and args.omniscient_critic is not False
    inputs, targets = trajectory_batch(group, vocab, args.device, args, privileged=privileged, config=model.config)
    batch = inputs[0]
    model.eval()  # Match the sampling model's dropout-free probabilities.
    policy_proposals = {row: (group[g], group[g]["Steps"][i]) for row, g, i in targets["step_rows"]}
    private_rows = targets["private_rows"]
    is_exit = args.mode == "exit"
    delta_weight = getattr(args, "delta_w_adv", 0.0) if is_exit else 0.0
    value_anchor_weight = getattr(args, "value_anchor_weight", 0.0) if is_exit else 0.0
    vf_weight = getattr(args, "exit_vf_weight", 1.0) if is_exit else 1.0
    v_mono_weight = getattr(args, "v_mono_weight", 0.0) if is_exit else 0.0
    v_mono_margin = getattr(args, "v_mono_margin", 0.010)
    v_mono_max_rows = getattr(args, "v_mono_max_rows", 32)
    sibling_groups = [sibling for game in group for sibling in delta_groups(game, args)] if delta_weight else []
    aux_teacher = delta_aux_teacher(args) if is_exit else None
    aux_groups = [sibling for game in group for sibling in delta_groups(game, args, teacher=aux_teacher)] if aux_teacher else []
    if init_policy is None:
        init_policy = rollout_policy
    search_flags = targets["has_search_q"].tolist() if is_exit else [False] * len(targets["policy_rows"])
    eligible = []
    searched = []
    for output_idx, (row, has_search_q) in enumerate(zip(targets["policy_rows"].tolist(), search_flags)):
        game, step = policy_proposals[row]
        if has_search_q or (step.get("OldLogProb") is not None and (not is_exit or game["Winner"] == step["Seat"])):
            eligible.append(output_idx)
            searched.append(has_search_q)
    select = torch.as_tensor(eligible, dtype=torch.long, device=args.device)
    rows, chosen = targets["policy_rows"][select], targets["chosen"][select]
    mask = batch["act_mask"][rows]
    search_idx = [i for i, has_q in enumerate(searched) if has_q]
    legacy_idx = [i for i, has_q in enumerate(searched) if not has_q]
    proposals = [policy_proposals[row] for row in rows.tolist()]

    def reference_forward(reference, use_private=False):
        ref_inputs = reference_trajectory_inputs(reference, model.config, inputs, group, vocab, args,
                                                 privileged=privileged)
        return reference.forward_game_trajectory(*ref_inputs, privileged=use_private)

    use_eot_consist = (is_exit and getattr(args, "eot_hist_consist_coef", 0.0) > 0
                       and bool(targets["eot_rows"]))
    use_v_mono = is_exit and v_mono_weight > 0 and bool(targets["eot_rows"])
    if use_eot_consist or use_v_mono:
        eot_indices = torch.as_tensor([row for row, _, _ in targets["eot_rows"]],
                                      dtype=torch.long, device=args.device)
        eot_state, eot_history = eot_history_batch(inputs, targets, eot_indices)
        if use_eot_consist:
            eot_turns = (targets["state_turns"].index_select(0, eot_indices) - 1).clamp(0, 63)
            eot_history = mask_own_current_turn_actions(eot_history, eot_turns)

    with torch.no_grad(), autocast(args):
        if prior_models is None:
            rollout = (reference_forward(rollout_policy, not is_exit and len(private_rows) > 0)
                       if rollout_policy is not None else {})
            self_logits = rollout.get("policy_logits")
            rollout_policy_output = rollout
        else:
            rollout = collector_rollout_outputs(group, prior_keys, prior_models, inputs, targets,
                                                vocab, args, model.config)
            self_logits = None
            rollout_policy_output = None
            if ((len(rows) and (args.kl_self_weight or (kl_weight and anchor is rollout_policy)))
                    or (value_anchor_weight and init_policy is rollout_policy)):
                # Offline regularization stays fixed at the learner's initialization.
                rollout_policy_output = (rollout if all(prior_models[key] is rollout_policy for key in prior_keys)
                                         else reference_forward(rollout_policy))
                self_logits = rollout_policy_output["policy_logits"]
        anchor_logits = None
        if len(rows) and kl_weight:
            anchor_logits = (self_logits if anchor is rollout_policy
                             else reference_forward(anchor)["policy_logits"])
        anchor_value = None
        if value_anchor_weight:
            reference = (rollout_policy_output if init_policy is rollout_policy
                         else reference_forward(init_policy))
            anchor_value = reference["value_logit"].float()
            if use_eot_consist:
                if eot_mask_settings(init_policy.config) == eot_mask_settings(model.config):
                    ref_eot_state, ref_eot_history = eot_state, eot_history
                else:
                    ref_inputs = reference_trajectory_inputs(
                        init_policy, model.config, inputs, group, vocab, args, privileged=privileged)
                    ref_eot_state, ref_eot_history = eot_history_batch(ref_inputs, targets, eot_indices)
                    ref_eot_history = mask_own_current_turn_actions(ref_eot_history, eot_turns)
                init_eot_prev = init_policy({**ref_eot_state, **ref_eot_history})["value_logit"].float()
                anchor_value = anchor_value.clone()
                anchor_value[eot_indices] = init_eot_prev
    private = rollout.get("priv_value_logit")
    private_values = (dict(zip(private_rows.tolist(), private[private_rows].sigmoid().tolist()))
                      if private is not None else {})
    fair_target, advantage = prepare_online_targets(group, targets, args, group_adv, private_values,
                                                    rollout.get("value_logit"), progress_pbrs_coef=progress_pbrs_coef)

    def selected_log_probs(logits):
        logits = logits[rows]
        if search_idx and args.temperature != 1.0:
            # Keep legacy AWR at its sampling temperature in mixed batches.
            logits = logits.clone()
            logits[legacy_idx] /= args.temperature
            return policy_log_probs(logits, mask)
        return policy_log_probs(logits, mask, args.temperature)

    anchor_logp = selected_log_probs(anchor_logits) if anchor_logits is not None else None
    self_logp = (selected_log_probs(self_logits)
                 if len(rows) and args.kl_self_weight else None)
    pi_target = search_policy_target(rollout, batch, targets, select[search_idx], args) if search_idx else None
    if is_exit:
        old_values = [proposals[i][1].get("OldValueProb") for i in legacy_idx]
        awr = mask.new_tensor([1 - (0.5 if value is None else value) for value in old_values], dtype=torch.float32)
        awr = (awr / args.awr_temperature).exp().clamp_max(20)
    else:
        old_logp = torch.tensor([step["OldLogProb"] for _, step in proposals], device=args.device)
    expert_inputs, expert_targets = (trajectory_batch([expert_game], vocab, args.device, args, config=model.config)
                                     if expert_game is not None else (None, None))
    metrics = []
    if getattr(args, "train_dropout", None) is not None:
        model.train()
    for _ in range(args.update_epochs):
        with autocast(args):
            output = model.forward_game_trajectory(*inputs, privileged=privileged)
        value = output["value_logit"]
        vf = F.binary_cross_entropy_with_logits(value, fair_target, reduction="none")
        vf_loss = weighted_mean(vf, targets["weights"])
        aux = weighted_mean(auxiliary_loss(output, targets), targets["weights"])
        zero = value.new_zeros(())
        eot_hist_consist = zero
        v_mono_loss = v_mono_viol_hp = v_mono_viol_attack = zero
        priv_loss = pg = kl_bc = kl_self = target_kl = approx = entropy = bc = zero
        if use_eot_consist:
            with autocast(args):
                previous = model({**eot_state, **eot_history})["value_logit"]
            previous_vf = F.binary_cross_entropy_with_logits(previous, fair_target[eot_indices],
                                                             reduction="none")
            vf = vf.clone()
            vf[eot_indices] = previous_vf
            vf_loss = weighted_mean(vf, targets["weights"])
            eot_full = value[eot_indices].float()
            eot_prev_target = previous.detach().float()
            eot_hist_consist = (F.mse_loss(eot_full, eot_prev_target)
                                + 0.25 * F.smooth_l1_loss(eot_full, eot_prev_target, beta=0.01))
        if len(private_rows):
            priv_loss = F.binary_cross_entropy_with_logits(output["priv_value_logit"][private_rows],
                                                           fair_target[private_rows])
        if len(rows):
            logp = selected_log_probs(output["policy_logits"])
            new = logp.gather(1, chosen[:, None]).squeeze(1)
            if anchor_logp is not None:
                kl_bc = reverse_policy_kl(logp, anchor_logp, mask)
            if self_logp is not None:
                kl_self = reverse_policy_kl(logp, self_logp, mask)
            entropy = -((logp.exp() * mask) * logp).sum(-1).mean()
            if args.mode == "grpo":
                delta = (new - old_logp).clamp(-20, 20)
                ratio = delta.exp()
                adv = advantage[rows]
                pg = -torch.minimum(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                approx = (ratio - 1 - delta).mean()
            else:
                if search_idx:
                    target_logp = pi_target * logp[search_idx]
                    pg = -target_logp.sum()
                    target_kl = (torch.xlogy(pi_target, pi_target) - target_logp).sum(-1).mean()
                if legacy_idx:
                    pg = pg + len(legacy_idx) * weighted_mean(-new[legacy_idx], awr)
                pg = pg / len(rows)
        if expert_inputs is not None:
            with autocast(args):
                expert_output = model.forward_game_trajectory(*expert_inputs)
            bc = F.cross_entropy(expert_output["policy_logits"][expert_targets["policy_rows"]],
                                 expert_targets["chosen"])
        if vf_weight == 1.0:
            loss = pg + vf_loss + args.aux_weight * aux
        else:
            loss = pg + vf_weight * (vf_loss + args.aux_weight * aux)
        loss = (loss + args.priv_vf_weight * priv_loss + kl_weight * kl_bc +
                args.kl_self_weight * kl_self + bc_weight * bc - args.entropy_coef * entropy)
        loss = loss + getattr(args, "eot_hist_consist_coef", 0.0) * eot_hist_consist
        if anchor_value is not None:
            if use_eot_consist:
                anchor_pred = value.float().clone()
                anchor_pred[eot_indices] = previous.float()
            else:
                anchor_pred = value.float()
            anchor_mse = F.mse_loss(anchor_pred, anchor_value)
        else:
            anchor_mse = zero
        if anchor_value is not None:
            loss = loss + value_anchor_weight * anchor_mse
        if use_v_mono:
            with torch.enable_grad():
                cf_attack_state, cf_attack_history, eligible, _ = build_enemy_damage_counterfactuals(
                    eot_state, eot_history,
                    targets["state_turns"].index_select(0, eot_indices),
                    max_events=model.config.max_events,
                    include_hero_attack=True)
                count = min(v_mono_max_rows, len(eligible))
                if count:
                    chosen_rows = torch.randperm(len(eligible), device=args.device)[:count]
                    cf_attack_state = {key: value.index_select(0, chosen_rows)
                                       if torch.is_tensor(value) and value.ndim else value
                                       for key, value in cf_attack_state.items()}
                    cf_attack_history = {key: value.index_select(0, chosen_rows)
                                         if torch.is_tensor(value) and value.ndim else value
                                         for key, value in cf_attack_history.items()}
                    selected_eot = eligible.index_select(0, chosen_rows)
                    base_rows = eot_indices.index_select(0, selected_eot)
                    base_value = value.index_select(0, base_rows).float()
                    hp_history = {key: value.index_select(0, selected_eot)
                                  if torch.is_tensor(value) and value.ndim else value
                                  for key, value in eot_history.items()}
                    attack_width = cf_attack_history["ev_src"].shape[1]
                    hp_width = hp_history["ev_src"].shape[1]
                    hp_lengths = hp_history["ev_lengths"]
                    if hp_width > attack_width:
                        start = (hp_lengths - attack_width).clamp_min(0)
                        indices = (start[:, None] + torch.arange(attack_width, device=args.device)) \
                            .clamp_max(hp_width - 1)
                        row = torch.arange(count, device=args.device)
                        for key in EVENT_FIELDS:
                            hp_history[key] = hp_history[key][row[:, None], indices]
                        hp_history["ev_lengths"] = hp_lengths.clamp_max(attack_width)
                        hp_history["ev_mask"] = (torch.arange(attack_width, device=args.device)[None, :]
                                                  < hp_history["ev_lengths"][:, None])
                    elif hp_width < attack_width:
                        for key in EVENT_FIELDS:
                            values_tensor = hp_history[key]
                            padded = values_tensor.new_zeros((count, attack_width, *values_tensor.shape[2:]))
                            padded[:, :hp_width] = values_tensor
                            hp_history[key] = padded
                        hp_history["ev_mask"] = (torch.arange(attack_width, device=args.device)[None, :]
                                                  < hp_history["ev_lengths"][:, None])
                    hp_state = cf_attack_state
                    cf_state = {}
                    for key, attack_value in cf_attack_state.items():
                        if torch.is_tensor(attack_value) and attack_value.ndim:
                            cf_state[key] = torch.cat((hp_state[key], attack_value), dim=0)
                        else:
                            cf_state[key] = attack_value
                    cf_history = {}
                    for key, attack_value in cf_attack_history.items():
                        if torch.is_tensor(attack_value) and attack_value.ndim:
                            cf_history[key] = torch.cat((hp_history[key], attack_value), dim=0)
                        else:
                            cf_history[key] = attack_value
                    with autocast(args):
                        v_cf = model({**cf_state, **cf_history})["value_logit"].float()
                    v_base_pair = torch.cat((base_value, base_value), dim=0)
                    v_mono_loss = F.relu(v_base_pair - v_cf + v_mono_margin).mean()
                    v_mono_viol_hp = (v_cf[:count] < base_value).float().mean()
                    v_mono_viol_attack = (v_cf[count:] < base_value).float().mean()
                    loss = loss + v_mono_weight * v_mono_loss
        delta_list_loss = aux_list_loss = 0.0
        if sibling_groups or aux_groups:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            delta_list_loss = backward_delta_groups(model, sibling_groups, vocab, args, delta_weight)
            if aux_groups:
                aux_list_loss = backward_delta_groups(model, aux_groups, vocab, args, args.delta_aux_weight,
                                                     teacher_tau=args.delta_aux_tau)
            finish_optimizer_step(model, optimizer, loss.device)
        else:
            optimize(model, optimizer, loss)
        metrics.append(dict(pg_loss=pg.item(), vf_loss=vf_loss.item(), priv_vf_loss=priv_loss.item(),
                            eot_hist_consist=eot_hist_consist.item(),
                            kl_bc=kl_bc.item(), kl_self=kl_self.item(), target_kl=target_kl.item(),
                            search_policy_steps=len(search_idx),
                            search_policy_losing_steps=sum(proposals[i][0]["Winner"] not in (0, proposals[i][1]["Seat"])
                                                           for i in search_idx),
                            approx_kl=approx.item(), entropy=entropy.item(),
                            policy_steps=len(rows), bc_aux_loss=bc.item()))
        if use_v_mono:
            metrics[-1].update(v_mono_loss=v_mono_loss.item(),
                               v_mono_viol_hp=v_mono_viol_hp.item(),
                               v_mono_viol_attack=v_mono_viol_attack.item())
        if delta_weight or value_anchor_weight or vf_weight != 1.0:
            metrics[-1].update(delta_list_loss=delta_list_loss, value_anchor_mse=anchor_mse.item())
        if aux_teacher:
            metrics[-1]["delta_aux_list_loss"] = aux_list_loss
    return metrics


def opponent_shards(args, pool, rng):
    choices = [("self", args.self_weight), ("pool", args.pool_weight),
               ("v6fast", args.v6fast_weight), ("v5", args.v5_weight)]
    enabled = [(name, weight) for name, weight in choices if weight > 0]
    names, weights = zip(*enabled)
    counts = defaultdict(int)
    for name in rng.choices(names, weights=weights, k=args.rollout_seeds):
        counts[name] += 1
    for name, count in counts.items():
        historical = None
        if name == "pool":
            rates = [(wins + 1) / (games + 2) for _, wins, games in pool]
            historical = rng.choices(pool, weights=[max(0.05, (1 - rate)**2) for rate in rates])[0]
        yield name, count, historical


def collect_online(args, iteration, port, pool, rng):
    from autostone_gpu_server import control_rpc

    seed = args.first + (iteration - 1) * args.rollout_seeds
    games = []
    results = defaultdict(list)
    started = time.perf_counter()
    search = {key: getattr(args, key) for key in ("search_mode", "gumbel_m", "gumbel_scale", "gumbel_cvisit",
              "gumbel_cscale", "lethal_k", "plan_reuse", "reply_w", "reply_top", "mull_draws")}
    search.update(nondefault_search_options(args))
    for opponent, count, history in opponent_shards(args, pool, rng):
        spec = opponent
        extra = {}
        if history:
            control_rpc(port, "reload", slot=1, path=str(history[0].resolve()))
            spec = f"gpu:127.0.0.1:{port}/1"
        if opponent == "v6fast":
            extra["opp_unistone"] = args.v6fast_unistone
        if args.pbrs_unistone:
            extra["pbrs_unistone"] = args.pbrs_unistone
        path = args.out / f"rollout-{iteration:04d}-{opponent}.jsonl"

        def command(first, seeds, workers, out):
            return worker_command(
                args, "autostone-rollout", first=first, seeds=seeds, workers=workers, forbid_v5=1,
                group_k=args.group_k if args.mode == "grpo" else 1, temp=args.temperature, rollout_k=args.rollout_k,
                model=f"gpu:127.0.0.1:{port}/0", opp_model=spec, out=out.resolve(),
                include_privileged=int(args.omniscient_critic is not False), **search, **extra,
            )

        procs = min(args.rollout_procs, count, args.workers)
        if procs == 1:
            stats = run_worker(command(seed, count, args.workers, path), args.worker_timeout)
        else:
            totals = ("games", "errors", "steps")
            shards = run_sharded_workers(command, path, seed, count, procs, args.workers,
                                         time.perf_counter() + args.worker_timeout,
                                         required_stats=(*totals, "max_distinct_search_roots"))
            stats = {key: sum(shard[key] for shard in shards) for key in totals}
            stats.update(mull_draws=args.mull_draws,
                         max_distinct_search_roots=max(shard["max_distinct_search_roots"] for shard in shards))
        shard = list(read_games([path]))
        print(json.dumps(dict(iteration=iteration, opponent=opponent, **stats)), flush=True)
        if not shard:
            raise RuntimeError(f"No usable trajectories from {opponent} rollout")
        games.extend(shard)
        rewards = [outcome(game, game["Seat"]) for game in shard]
        results[opponent].extend(rewards)
        if history:
            history[1] += sum(rewards)
            history[2] += len(rewards)
        seed += count
    return games, results, time.perf_counter() - started


def load_online_expert(args):
    expert = []
    if args.bc_aux_weight:
        expert = [g for g in read_games(args.bc_aux_dirs)
                  if g["Seed"] % 20 != 0 and any(len(s["Actions"]) >= 2 for s in g["Steps"])]
        if not expert:
            raise ValueError("No non-forced training trajectories in --bc-aux-dirs")
    return expert


def online_optimizer(model, lr, wd=0.01):
    decay = ("value_head.", "card_delta.")
    strong_decay, standard_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (strong_decay if name.startswith(decay) else standard_decay).append(parameter)
    return torch.optim.AdamW([
        {"params": standard_decay, "weight_decay": wd},
        {"params": strong_decay, "weight_decay": 0.05},
    ], lr=lr)


def reference_policy_kl(init_logits, logits, mask):
    init_logp = policy_log_probs(init_logits, mask)
    init_probs = init_logp.exp() * mask
    logp = policy_log_probs(logits, mask)
    return torch.where(mask, init_probs * (init_logp - logp), 0.0).sum(-1)


def value_ft_targets(games, targets, init_value_logit, args):
    fair = targets["outcome"].clone()
    if not args.td_weight:
        return fair

    old_values = init_value_logit.detach().float().sigmoid().tolist()
    by_game_seat = defaultdict(list)
    for row, game_index, step_index in targets["step_rows"]:
        step = games[game_index]["Steps"][step_index]
        by_game_seat[game_index, step["Seat"]].append((row, step))
    for (game_index, seat), entries in by_game_seat.items():
        rows, steps = zip(*entries)
        reward = outcome(games[game_index], seat)
        base = np.array([old_values[row] if step.get("OldValueProb") is None else step["OldValueProb"]
                         for row, step in entries], dtype=np.float32)
        td = turn_gae(steps, base, reward, args.lam_turn, 0.0) + base
        fair[list(rows)] = fair.new_tensor((1 - args.td_weight) * reward + args.td_weight * td)

    if targets["eot_rows"]:
        apply_eot_td_targets(fair, games, targets["eot_rows"], old_values, args)
    return fair.clamp_(0, 1)


@torch.no_grad()
def validate_value_ft(model, init_policy, val_index, vocab, args):
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    labels, scores = [], []
    for entries in batches(val_index, args.batch_games):
        inputs, targets = trajectory_batch(load_indexed_games(entries), vocab, args.device, args,
                                           config=model.config)
        with autocast(args):
            output = model.forward_game_trajectory(*inputs)
            init_out = init_policy.forward_game_trajectory(*inputs)
        values = output["value_logit"]
        vf = F.binary_cross_entropy_with_logits(values, targets["outcome"], reduction="none")
        for kind, key in enumerate(("val_step_vf", "val_eot_vf", "val_turn0_vf")):
            select = targets["kind"] == kind
            losses = vf[select]
            sums[key] += losses.sum(dtype=torch.float64).item()
            counts[key] += len(losses)
            if kind == 1:
                eot_outcomes = targets["outcome"][select]
                eot_logits = values[select].float()
                labels.extend(eot_outcomes.tolist())
                scores.extend(eot_logits.tolist())
                drift = (eot_logits - init_out["value_logit"][select].float()).square()
                brier = (eot_logits.sigmoid() - eot_outcomes).square()
                for metric, errors in (("val_value_anchor_mse", drift), ("val_eot_brier", brier)):
                    sums[metric] += errors.sum(dtype=torch.float64).item()
                    counts[metric] += len(errors)
        rows = targets["policy_rows"]
        if len(rows):
            kl = reference_policy_kl(init_out["policy_logits"][rows], output["policy_logits"][rows],
                                     inputs[0]["act_mask"][rows])
            sums["val_policy_kl"] += kl.sum(dtype=torch.float64).item()
            logits, nll, _ = bc_policy(output, inputs[0], targets, args)
            sums["val_policy_ce"] += nll.sum(dtype=torch.float64).item()
            sums["val_policy_top1"] += (logits.argmax(-1) == targets["chosen"]).sum().item()
            for key in ("val_policy_kl", "val_policy_ce", "val_policy_top1"):
                counts[key] += len(rows)
    metrics = {key: sums[key] / counts[key] if counts[key] else None
               for key in ("val_step_vf", "val_eot_vf", "val_turn0_vf",
                           "val_value_anchor_mse", "val_eot_brier",
                           "val_policy_kl", "val_policy_ce", "val_policy_top1")}
    metrics["val_eot_auc"] = binary_auc(labels, scores)
    return metrics


def train_value_ft(args):
    require_training_seeds(args)
    train_index, val_index = index_value_games(args.data_dirs, args.val_mod, val_paths=args.val_dirs,
                                              nested_limit=args.nested_limit)
    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    model, vocab = load_checkpoint(args.init, args.device,
                                   mask_eot_dead_features=mask_override,
                                   eot_mask_version=eot_mask_version)
    if args.omniscient_critic is True and model.priv_critic is None:
        raise ValueError("--omniscient-critic requires a checkpoint with the auxiliary head")
    init_policy = deepcopy(model).eval().requires_grad_(False)
    if args.freeze_trunk:
        for name, parameter in model.named_parameters():
            if not name.startswith(("value_head.", "priv_critic.")):
                parameter.requires_grad_(False)
    elif args.freeze_policy_delta:
        for name, parameter in model.named_parameters():
            if name.startswith(("pol_act.", "pol_head1.", "pol_head2.",
                                "delta_head.", "delta_adv_head.", "delta_xattn.")):
                parameter.requires_grad_(False)
    privileged = model.priv_critic is not None and args.omniscient_critic is not False
    use_policy_kl = not args.freeze_trunk and args.policy_kl_weight > 0
    use_value_reference = args.td_weight > 0 or args.value_anchor_weight > 0
    optimizer = online_optimizer(model, args.lr, args.wd)
    steps = TrainingSteps(model, vocab, optimizer, args)
    rng = random.Random(args.seed)
    pre = validate_value_ft(model, init_policy, val_index, vocab, args)
    best = math.inf
    with (args.out / "value-ft-log.jsonl").open("w", encoding="utf-8") as log:
        for epoch in steps.epochs(args.epochs):
            rng.shuffle(train_index)
            fraction = (epoch - 1) / max(1, args.epochs - 1)
            lr = steps.set_lr(optimizer, schedule(args.lr, args.lr * args.lr_min_frac, fraction))
            if args.freeze_trunk:
                model.eval()
                model.value_head.train()
                if model.priv_critic is not None:
                    model.priv_critic.train()
            else:
                model.train()

            sums = defaultdict(float)
            updates = 0
            for entries in batches(train_index, args.batch_games):
                games = load_indexed_games(entries)
                inputs, targets = trajectory_batch(games, vocab, args.device, args,
                                                   privileged=privileged, config=model.config)
                rows = targets["policy_rows"]
                batch_policy_kl = use_policy_kl and len(rows) > 0
                init_value_logit = None
                if use_value_reference or batch_policy_kl:
                    with torch.no_grad(), autocast(args):
                        init_out = init_policy.forward_game_trajectory(*inputs)
                    init_value_logit = init_out["value_logit"]
                fair_target = value_ft_targets(games, targets, init_value_logit, args)
                with autocast(args):
                    output = model.forward_game_trajectory(*inputs, privileged=privileged)
                    vf = F.binary_cross_entropy_with_logits(output["value_logit"], fair_target,
                                                            reduction="none")
                    vf_loss = weighted_mean(vf, targets["weights"])
                    aux = weighted_mean(auxiliary_loss(output, targets), targets["weights"])
                    zero = vf_loss.new_zeros(())
                    private_rows = targets["private_rows"]
                    priv_loss = (F.binary_cross_entropy_with_logits(output["priv_value_logit"][private_rows],
                                                                   fair_target[private_rows])
                                 if len(private_rows) else zero)
                pol_kl = pol_bc = zero
                if batch_policy_kl:
                    pol_kl = reference_policy_kl(init_out["policy_logits"][rows], output["policy_logits"][rows],
                                                 inputs[0]["act_mask"][rows]).mean()
                loss = (vf_loss + args.aux_weight * aux + args.priv_vf_weight * priv_loss
                        + args.policy_kl_weight * pol_kl)
                anchor_mse = zero
                if args.value_anchor_weight > 0:
                    anchor_mse = F.mse_loss(output["value_logit"].float(), init_value_logit.float())
                    loss = loss + args.value_anchor_weight * anchor_mse
                if args.policy_bc_weight > 0 and len(rows):
                    pol_bc = bc_policy(output, inputs[0], targets, args)[2].mean()
                    loss = loss + args.policy_bc_weight * pol_bc
                optimize(model, optimizer, loss)
                for key, term in (("train_vf_loss", vf_loss), ("train_aux_loss", aux),
                                  ("train_priv_loss", priv_loss), ("train_policy_kl", pol_kl),
                                  ("train_policy_bc", pol_bc), ("train_value_anchor_mse", anchor_mse)):
                    sums[key] += term.item()
                updates += 1
                if steps.done:
                    break

            post = validate_value_ft(model, init_policy, val_index, vocab, args)
            metrics = {key: total / updates for key, total in sums.items()}
            metrics.update(epoch=epoch, lr=lr, train_games=len(train_index), val_games=len(val_index))
            if steps.limit:
                metrics.update(step=steps.step)
            metrics.update({f"{phase}_{key}": value for phase, data in (("pre", pre), ("post", post))
                            for key, value in data.items()})
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            save_checkpoint(args.out / f"epoch-{epoch:04d}.pt", model, vocab, epoch=epoch)
            if post["val_eot_vf"] < best:
                best = post["val_eot_vf"]
                save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch)
    save_checkpoint(args.out / "final.pt", model, vocab, epoch=epoch, **({"step": steps.step} if steps.limit else {}))


DELTA_SCALE_BLENDS = {"blend_q_v63": ("v63_static", "search_q"),
                      "blend_v5_v63": ("v5_rollout", "v63_static"),
                      "blend_static_minimax": ("v63_static", "v63_minimax"),
                      "blend_static_reply_raw": ("v63_static", "v63_reply_raw"),
                      "blend_static_neural_reply": ("v63_static", "neural_reply"),
                      "blend_q_neural_reply": ("search_q", "neural_reply")}
DELTA_TEACHERS = ("search_q", "neural_h", "v63_static", "v63_deep", "blend_v_v63", "blend_q_v63",
                  "v63_minimax", "v63_reply_raw", "blend_static_minimax", "blend_static_reply_raw",
                  "neural_reply", "blend_static_neural_reply", "blend_q_neural_reply",
                  "v5_rollout", "blend_v5_v63")


def delta_aux_teacher(args):
    return getattr(args, "delta_aux_teacher", None) if getattr(args, "delta_aux_weight", 0) > 0 else None


def delta_teacher_score(cand, teacher, weight):
    if cand["IsTerminal"]:
        return None
    if teacher == "search_q":
        score = cand.get("SearchQ")
    else:
        field = {"neural_h": "TeacherH", "v63_static": "TeacherV63Static",
                 "v63_deep": "TeacherV63Deep", "blend_v_v63": "TeacherV63Static",
                 "v63_minimax": "TeacherV63Minimax", "v63_reply_raw": "TeacherV63ReplyRaw",
                 "neural_reply": "TeacherNeuralReply", "v5_rollout": "TeacherV5Rollout"}[teacher]
        score = cand.get(field)
        if score is not None and teacher in ("neural_h", "blend_v_v63"):
            score = cand["VLogit"] + weight * score
    return score if score is not None and math.isfinite(score) and abs(score) < 1e5 else None


class DeltaGroup(NamedTuple):
    root_state: dict
    events: list
    cursor: int
    candidates: list
    weight: float = 1.0


@dataclass(frozen=True)
class DeltaGame(OfflineGame):
    n_groups: int = 0


def delta_groups(game, args, *, teacher=None):
    teacher = args.delta_teacher if teacher is None else teacher
    weight = args.delta_teacher_lambda
    blend = DELTA_SCALE_BLENDS.get(teacher)
    if blend and not 0 <= weight <= 1:
        raise ValueError("--delta-teacher-lambda must be in [0, 1] for scale-matched blends")
    normalize = getattr(args, "delta_turn_normalize", False)
    valid_groups = []
    counts = defaultdict(int)
    for group in game.get("SiblingGroups") or ():
        seat, cursor = group["Seat"], group["RootEventCursor"]
        if seat not in (1, 2):
            raise ValueError(f"Invalid sibling seat in seed {game['Seed']}")
        events = game[f"EventsSeat{seat}"]
        if type(cursor) is not int or not 0 <= cursor <= len(events):
            raise ValueError(f"Invalid RootEventCursor in seed {game['Seed']}, seat {seat}")
        raw_weight = group.get("GroupWeight", 1.0)
        group_weight = 1.0 if raw_weight is None else float(raw_weight)
        if not math.isfinite(group_weight) or group_weight <= 0:
            raise ValueError(f"Invalid GroupWeight in seed {game['Seed']}, seat {seat}")
        if blend:
            first, second = blend
            matched = []
            for cand in group["Candidates"]:
                base = delta_teacher_score(cand, first, weight)
                other = delta_teacher_score(cand, second, weight)
                if base is not None and other is not None:
                    matched.append((cand, base, other))
            if len(matched) < 2:
                continue
            _, base_scores, other_scores = zip(*matched)
            base_std, other_std = pstdev(base_scores), pstdev(other_scores)
            if weight and min(base_std, other_std) > 1e-6:
                base_mean, other_mean = mean(base_scores), mean(other_scores)
                scale = base_std / other_std
                scores = [(cand, (1 - weight) * base + weight * (base_mean + (other - other_mean) * scale))
                          for cand, base, other in matched]
            else:
                scores = [(cand, base) for cand, base, _ in matched]
        else:
            scores = [(cand, delta_teacher_score(cand, teacher, weight)) for cand in group["Candidates"]]
        candidates = [(cand["EotState"], cand["DeltaEvents"], score) for cand, score in scores if score is not None]
        if len(candidates) >= 2:
            root = group["RootState"]
            sibling = DeltaGroup(root, events, cursor, candidates, weight=group_weight)
            if normalize:
                key = seat, group.get("Turn", root.get("Turn", 0))
                valid_groups.append((key, sibling))
                counts[key] += 1
            else:
                yield sibling
    for key, sibling in valid_groups:
        yield sibling._replace(weight=sibling.weight / counts[key])


def index_delta_games(paths, args):
    aux_teacher = delta_aux_teacher(args)
    limit = getattr(args, "nested_limit", None)

    def inspect_groups(entry, game):
        n_groups = sum(1 for _ in delta_groups(game, args))
        if n_groups or (aux_teacher and any(delta_groups(game, args, teacher=aux_teacher))):
            return DeltaGame(entry.path, entry.offset, entry.seed, None, entry.shard, n_groups)

    entries = _index_records(_data_paths(paths), nested_limit=limit, transform=inspect_groups)
    return _nested_prefix([e for e in entries if e.seed % 10], limit), [e for e in entries if not e.seed % 10]


def pack_delta_groups(groups, vocab, device, config, *, neural=False):
    roots, candidates, root_histories, eot_histories = [], [], [], []
    teacher, offsets, indices = [], [0], []
    width = 256 if config.history_mode == "prev_turns" else min(256, config.max_events)
    global_strip_ids, eot_strip_ids = eot_mask_tag_ids(vocab, config)
    for root_index, (root, events, cursor, siblings, _) in enumerate(groups):
        prefix = events[max(0, cursor - width):cursor]
        root_row = encode_state({"State": root}, vocab, actions=False, config=config)
        roots.append(strip_global_dead_tags_row(root_row, global_strip_ids, version=config.eot_mask_version))
        root_histories.append(encode_events(prefix, vocab))
        for state, delta, score in siblings:
            row = encode_state({"State": state}, vocab, actions=False, config=config)
            # Opcode 4 always masks endpoints. Opcode 2 checks for our END_TURN event.
            history = (prefix + delta)[-width:]
            own_eot = history and history[-1]["EventType"] == 6 and history[-1]["IsOwn"]
            if config.mask_eot_dead_features and (not neural or own_eot):
                row = mask_eot_dead_features_row(row, version=config.eot_mask_version, strip_ids=eot_strip_ids)
            elif global_strip_ids or config.eot_mask_version == 3:
                row = strip_global_dead_tags_row(row, global_strip_ids, version=config.eot_mask_version)
            candidates.append(row)
            eot_histories.append(encode_events(history, vocab))
            teacher.append(score)
            indices.append(root_index)
        offsets.append(len(teacher))
    batch = pack_states(roots + candidates, device, config=config) | pack_history(root_histories + eot_histories, device)
    return batch, offsets, torch.as_tensor(indices, device=device), torch.as_tensor(teacher, device=device, dtype=torch.float32)


def delta_listwise(advantages, teacher, offsets, teacher_tau, student_tau, metrics=False, group_weights=None):
    losses = []
    top1 = pair_hits = pairs = 0
    for lo, hi in zip(offsets, offsets[1:]):
        a, t = advantages[lo:hi], teacher[lo:hi]
        p = F.softmax((t - t.max()) / teacher_tau, dim=0)
        losses.append(-(p * F.log_softmax(a / student_tau, dim=0)).sum())
        if metrics:
            top1 += int(a.argmax() == t.argmax())
            i, j = torch.triu_indices(len(t), len(t), offset=1, device=t.device)
            difference = t[i] - t[j]
            valid = difference.abs() > 1e-4
            pairs += int(valid.sum())
            pair_hits += int((valid & ((a[i] - a[j]) * difference > 0)).sum())
    losses = torch.stack(losses)
    if group_weights is None:
        loss = losses.mean()
    else:
        w = torch.as_tensor(group_weights, device=advantages.device, dtype=advantages.dtype)
        loss = (losses * w).sum() / w.sum()
    return loss, top1, pair_hits, pairs


def delta_advantages(model, out, n_roots, root_indices):
    rep = out["state_rep"]
    tokens = ()
    if model.delta_xattn is not None:
        tok, mask = out["tok_rep"], out["tok_mask"]
        tokens = (tok[root_indices], mask[root_indices], tok[n_roots:], mask[n_roots:])
    return model.predict_delta_adv(rep[root_indices], rep[n_roots:], *tokens)


def delta_sibling_loss(model, groups, vocab, args, metrics=False, *, teacher_tau=None):
    batch, offsets, root_indices, teacher = pack_delta_groups(groups, vocab, args.device, model.config)
    with autocast(args):
        advantages = delta_advantages(model, model(batch, return_rep=True), len(groups), root_indices)
    tau = args.delta_teacher_tau if teacher_tau is None else teacher_tau
    group_weights = None
    if getattr(args, "delta_turn_normalize", False) or any(g.weight != 1.0 for g in groups):
        group_weights = [g.weight for g in groups]
    return delta_listwise(advantages, teacher, offsets, tau, args.delta_student_tau, metrics,
                          group_weights=group_weights)


def delta_aux_validation_metrics(args, primary_loss, loss_sum, weight_sum, hits, pairs):
    aux_loss = loss_sum / weight_sum if weight_sum else None
    weighted = [weight * loss for weight, loss in ((args.delta_w_adv, primary_loss),
                                                   (args.delta_aux_weight, aux_loss)) if weight and loss is not None]
    return dict(val_aux_list_loss=aux_loss, val_aux_pair_acc=hits / pairs if pairs else None,
                val_delta_loss=sum(weighted) if weighted else None)


def backward_delta_groups(model, groups, vocab, args, weight, *, teacher_tau=None):
    loss_sum = 0.0
    total_weight = sum(g.weight for g in groups)
    for chunk in batches(groups, args.delta_max_groups_per_step):
        loss, _, _, _ = delta_sibling_loss(model, chunk, vocab, args, teacher_tau=teacher_tau)
        chunk_weight = sum(g.weight for g in chunk)
        fraction = chunk_weight / total_weight
        (weight * fraction * loss).backward()
        loss_sum += fraction * loss.item()
        del loss
    return loss_sum


def has_trajectory(game):
    return bool(game.get("EotSamples") or game.get("Steps"))


def delta_trajectory_losses(model, init_policy, games, vocab, args, *, measure_anchor=False):
    inputs, targets = trajectory_batch(games, vocab, args.device, args, config=model.config)
    rows = targets["policy_rows"]
    use_kl = init_policy is not None and args.policy_kl_weight > 0 and not args.freeze_trunk and len(rows) > 0
    use_anchor = init_policy is not None and (args.value_anchor_weight > 0 or measure_anchor)
    with autocast(args):
        output = model.forward_game_trajectory(*inputs)
        vf = F.binary_cross_entropy_with_logits(output["value_logit"], targets["outcome"], reduction="none")
        vf_loss = weighted_mean(vf, targets["weights"])
        aux = weighted_mean(auxiliary_loss(output, targets), targets["weights"])
        if use_kl or use_anchor:
            with torch.no_grad():
                reference = init_policy.forward_game_trajectory(
                    *reference_trajectory_inputs(init_policy, model.config, inputs, games, vocab, args))
        val_anchor_mse = (F.mse_loss(output["value_logit"], reference["value_logit"], reduction="none")
                          if use_anchor else vf.new_empty(0))
        val_anchor_loss = val_anchor_mse.mean() if use_anchor else None
    kl = (reference_policy_kl(reference["policy_logits"][rows], output["policy_logits"][rows],
                              inputs[0]["act_mask"][rows]) if use_kl else vf.new_empty(0))
    eot = targets["kind"] == 1
    return vf_loss, aux, kl, val_anchor_loss, val_anchor_mse, (vf[eot], targets["outcome"][eot], output["value_logit"][eot])


@torch.no_grad()
def validate_delta_ft(model, init_policy, val_index, vocab, args, total_val_groups):
    model.eval()
    aux_teacher = delta_aux_teacher(args)
    list_sum = list_weight_sum = top1 = pair_hits = pairs = 0
    aux_list_sum = aux_weight_sum = aux_hits = aux_pairs = 0
    labels, scores = [], []
    eot_vf = kl_sum = kl_count = 0
    anchor_sum = anchor_count = 0
    groups, aux_groups, games = [], [], []
    chunk_size = max(args.batch_games * 4, 32)
    for start in range(0, len(val_index), chunk_size):
        end = start + chunk_size
        chunk = load_indexed_games(val_index[start:end])
        groups.extend(group for game in chunk for group in delta_groups(game, args))
        # Carry partial batches across chunks to keep validation batches identical.
        last_chunk = end >= len(val_index)
        group_limit = len(groups) if last_chunk else len(groups) // args.batch_groups * args.batch_groups
        for group_batch in batches(groups[:group_limit], args.batch_groups):
            loss, top, hits, count = delta_sibling_loss(model, group_batch, vocab, args, metrics=True)
            chunk_weight = sum(g.weight for g in group_batch)
            list_sum += chunk_weight * loss.item()
            list_weight_sum += chunk_weight
            top1 += top
            pair_hits += hits
            pairs += count
            del group_batch
        del groups[:group_limit]
        if aux_teacher:
            aux_groups.extend(group for game in chunk for group in delta_groups(game, args, teacher=aux_teacher))
            aux_limit = len(aux_groups) if last_chunk else len(aux_groups) // args.batch_groups * args.batch_groups
            for group_batch in batches(aux_groups[:aux_limit], args.batch_groups):
                loss, _, hits, count = delta_sibling_loss(model, group_batch, vocab, args, metrics=True,
                                                         teacher_tau=args.delta_aux_tau)
                chunk_weight = sum(g.weight for g in group_batch)
                aux_list_sum += chunk_weight * loss.item()
                aux_weight_sum += chunk_weight
                aux_hits += hits
                aux_pairs += count
            del aux_groups[:aux_limit]
        games.extend(game for game in chunk if has_trajectory(game))
        game_limit = len(games) if last_chunk else len(games) // args.batch_games * args.batch_games
        for game_batch in batches(games[:game_limit], args.batch_games):
            _, _, kl, _, anchor_mse, (losses, outcomes, logits) = delta_trajectory_losses(
                model, init_policy, game_batch, vocab, args, measure_anchor=True)
            eot_vf += losses.sum().item()
            labels.extend(outcomes.tolist())
            scores.extend(logits.tolist())
            kl_sum += kl.sum().item()
            kl_count += len(kl)
            anchor_sum += anchor_mse.sum().item()
            anchor_count += anchor_mse.numel()
            del game_batch
        del games[:game_limit]
        del chunk
    metrics = dict(val_list_loss=list_sum / list_weight_sum if list_weight_sum else None,
                   val_top1_acc=top1 / total_val_groups if total_val_groups else None,
                   val_pair_acc=pair_hits / pairs if pairs else None,
                   val_eot_vf=eot_vf / len(labels) if labels else None,
                   val_eot_auc=binary_auc(labels, scores) if labels else None,
                   val_policy_kl=kl_sum / kl_count if kl_count else None,
                   val_value_anchor_mse=anchor_sum / anchor_count if anchor_count else None)
    if aux_teacher:
        metrics.update(delta_aux_validation_metrics(args, metrics["val_list_loss"], aux_list_sum,
                                                    aux_weight_sum, aux_hits, aux_pairs))
    return metrics


def fair_batch(records, vocab, device, config, *, neural=False):
    """Use the same root and endpoint masking, event prefixes and tokens as opcode 4."""
    groups, matrices = [], []
    for root in records:
        candidates = root.get("Candidates") or []
        if len(candidates) < 2 or root.get("LabelMode", "siblings") != "siblings":
            raise ValueError("Fair evaluation and CRN training require label_mode=siblings")
        mat = np.asarray([c["Outcomes"] for c in candidates], dtype=np.float64).T
        if (mat.ndim != 2 or not len(mat) or not np.isin(mat, (0., .5, 1.)).all()
                or len(root.get("WorldSeeds", mat)) != len(mat)):
            raise ValueError(f"Invalid paired outcomes in seed {root['Seed']}")
        matrices.append(mat)
        events = root.get("RootEvents") or []
        siblings = [(c["EndpointState"], c.get("DeltaEvents") or [], 0.) for c in candidates]
        groups.append(DeltaGroup(root["RootState"], events, len(events), siblings))
    batch, offsets, indices, _ = pack_delta_groups(groups, vocab, device, config, neural=neural)
    return batch, offsets, indices, matrices


def fair_scores(model, batch, indices, n_roots, mode, beta, grad_checkpoint=False):
    """Return the search score and the underlying endpoint logit for value anchoring."""
    if mode not in ("delta", "neural"):
        raise ValueError("Expected neural or delta scoring")
    if grad_checkpoint:
        output = checkpoint(model, batch, return_rep=mode == "delta", use_reentrant=False)
    else:
        output = model(batch, return_rep=mode == "delta")
    v = output["value_logit"][n_roots:]
    if mode == "neural":
        return v, v
    return delta_advantages(model, output, n_roots, indices) + beta * v, v


@torch.inference_mode()
def eval_fair_roots(model, vocab, entries, *, eval_mode="delta", delta_v_beta=1., batch_roots=16):
    """Evaluate a fixed index in native FP32, preserving partially frozen train/eval modes."""
    flags = [(module, module.training) for module in model.modules()]
    model.eval()
    predictions, matrices = [], []
    device = next(model.parameters()).device
    try:
        for group in batches(entries, batch_roots):
            batch, offsets, indices, mats = fair_batch(load_indexed_games(group), vocab, device, model.config,
                                                       neural=eval_mode == "neural")
            scores, _ = fair_scores(model, batch, indices, len(group), eval_mode, delta_v_beta)
            predictions.extend(np.split(scores.double().cpu().numpy(), offsets[1:-1]))
            matrices.extend(mats)
    finally:
        for module, flag in flags:
            module.training = flag
    return fair_metrics(predictions, matrices)


def pack_action_q(games, vocab, device, config, *, return_turns=False):
    """Pack only supervised decisions and EOT states, with observable history up to each cursor."""
    rows, histories, decisions, targets = [], [], [], []
    decision_rows, eot_rows = [], []
    if return_turns:
        decision_turns, eot_turns = [], []
    use_history = config.history_mode != "none"
    global_ids, eot_ids = eot_mask_tag_ids(vocab, config)
    for game in games:
        seat_events = (None, game.get("EventsSeat1"), game.get("EventsSeat2"))
        for is_eot, key in ((False, "Steps"), (True, "EotSamples")):
            for sample in game.get(key) or ():
                seat = sample["Seat"]
                if seat not in (1, 2):
                    raise ValueError("Invalid seat in rollout")
                if is_eot:
                    target = sample.get("Outcome", outcome(game, seat))
                    if target not in (0., .5, 1.):
                        raise ValueError("Expected EOT outcome in {0, 0.5, 1}")
                    eot_rows.append(len(rows))
                    targets.append(target)
                    if return_turns:
                        eot_turns.append(sample.get("Turn", 0))
                else:
                    n = len(sample["Actions"])
                    q, visits = sample.get("SearchQ"), sample.get("SearchVisits")
                    if n < 2 or q is None:
                        continue
                    if len(q) != n or (visits is not None and
                            (len(visits) != n or any(type(x) is not int or x < 0 for x in visits))):
                        raise ValueError(f"Invalid SearchQ or SearchVisits in seed {game['Seed']}")
                    q = np.asarray(q, dtype=np.float64)
                    valid = np.isfinite(q)
                    if visits is not None:
                        valid &= np.asarray(visits) > 0
                    if np.count_nonzero(valid) < 2:
                        continue
                    decision_rows.append(len(rows))
                    decisions.append((q, valid))
                    if return_turns:
                        decision_turns.append(sample.get("Turn", 0))
                row = encode_state(sample, vocab, actions=not is_eot, config=config)
                if is_eot and config.mask_eot_dead_features:
                    row = mask_eot_dead_features_row(row, version=config.eot_mask_version, strip_ids=eot_ids)
                elif global_ids or config.eot_mask_version == 3:
                    row = strip_global_dead_tags_row(row, global_ids, version=config.eot_mask_version)
                rows.append(row)
                events = (seat_events[seat] if type(seat) is int else game.get(f"EventsSeat{seat}")) or ()
                end = sample.get("EventCursor", 0)
                if type(end) is not int or not 0 <= end <= len(events):
                    raise ValueError(f"Invalid EventCursor in seed {game['Seed']}")
                if use_history:
                    histories.append(encode_events(events[max(0, end - 256):end], vocab))
    if not rows:
        return None
    batch = pack_states(rows, device, config=config)
    if histories:
        batch.update(pack_history(histories, device))
    q = np.zeros((len(decisions), batch["act_mask"].shape[1]), dtype=np.float64)
    valid = np.zeros_like(q, dtype=bool)
    for i, (values, searched) in enumerate(decisions):
        q[i, :len(values)], valid[i, :len(values)] = values, searched
    packed = (batch, decision_rows, torch.as_tensor(q, device=device), torch.as_tensor(valid, device=device),
              eot_rows, torch.tensor(targets, dtype=torch.float32, device=device))
    return (*packed, decision_turns, eot_turns) if return_turns else packed


def _midgame_weights(turns, threshold, weight, device):
    weights = [weight if turn >= threshold else 1. for turn in turns]
    limits = torch.finfo(torch.float32)
    if weights and (weight < limits.tiny or weight >= limits.max / len(weights)):
        # Keep the mean finite and positive even for extreme finite CLI weights.
        scale = max(weights)
        return torch.tensor([w / scale for w in weights], device=device, dtype=torch.float64)
    return torch.tensor(weights, device=device, dtype=torch.float32)


def action_q_objective(model, anchor, games, vocab, args, *, inputs=None):
    policy_weight = getattr(args, "midgame_policy_weight", 1.)
    vf_weight = getattr(args, "midgame_vf_weight", 1.)
    weighted = policy_weight != 1. or vf_weight != 1.
    if games is not None:
        inputs = pack_action_q(games, vocab, args.device, model.config, return_turns=weighted)
    if inputs is None:
        return None
    batch, rows, q, mask, eot, targets = inputs[:6]
    if weighted:
        decision_turns, eot_turns = inputs[6:]
    if not rows and not args.vf_weight:
        return None
    with autocast(args):
        output = (checkpoint(model, batch, use_reentrant=False) if args.grad_checkpoint else model(batch))
        if rows and anchor is not None:
            with torch.no_grad():
                reference = anchor(batch)["policy_logits"][rows]
    values = output["value_logit"]
    policy = rank = kl = vf = values.new_zeros(())
    pairs, accuracy = 0, None
    if rows:
        logits = output["policy_logits"][rows]
        weights = (_midgame_weights(decision_turns, args.midgame_turn, policy_weight, logits.device)
                   if policy_weight != 1. else None)
        policy, rank, pairs, accuracy = action_q_loss(logits, q, mask, args.q_temp, row_weights=weights)
        if anchor is not None:
            kl_rows = reference_policy_kl(reference, logits, batch["act_mask"][rows])
            kl = kl_rows.mean() if weights is None else (kl_rows * (weights / weights.mean())).mean()
    if eot:
        if vf_weight == 1.:
            vf = F.binary_cross_entropy_with_logits(values[eot], targets)
        else:
            weights = _midgame_weights(eot_turns, args.midgame_turn, vf_weight, values.device)
            losses = F.binary_cross_entropy_with_logits(values[eot], targets, reduction="none")
            vf = (losses * (weights / weights.mean())).mean()
    loss = policy + args.rank_weight * rank + args.kl_weight * kl + args.vf_weight * vf
    return loss, dict(policy_loss=policy.item(), rank_loss=rank.item(), kl=kl.item(), vf_loss=vf.item(),
                      pairs=pairs, pair_acc=accuracy, decisions=len(rows), eot=len(eot))


def delta_crn_objective(model, anchor, games, vocab, args, *, inputs=None):
    if games is not None:
        inputs = fair_batch(games, vocab, args.device, model.config)
    batch, _, indices, mats = inputs
    with autocast(args):
        scores, values = fair_scores(model, batch, indices, len(mats), "delta", args.delta_v_beta,
                                     args.grad_checkpoint and not args.freeze_trunk)
        if anchor is not None:
            with torch.no_grad():
                reference = anchor(batch)["value_logit"][len(mats):]
    loss, metrics = crn_loss(scores, mats, args.lambda_diff)
    if anchor is not None:
        mse = F.mse_loss(values, reference)
        loss = loss + args.value_anchor_weight * mse
        metrics["value_anchor_mse"] = mse.item()
    return loss, metrics


def _goal2_groups(entries, batch_size, seed, epoch, index):
    while True:
        order = list(entries)
        random.Random(seed + epoch).shuffle(order)
        for start in range(index * batch_size, len(order), batch_size):
            yield epoch, order[start:start + batch_size]
        epoch += 1
        index = 0


def _init_goal2_worker(vocab, config, is_crn, return_turns, binary_paths):
    global _goal2_worker
    torch.set_num_threads(1)
    _goal2_worker = SimpleNamespace(vocab=vocab, config=config, is_crn=is_crn, return_turns=return_turns,
                                    binary_paths=binary_paths, shards={})


def _pack_goal2_worker(spec):
    worker = _goal2_worker
    entries = []
    for path, offset, seed in spec:
        # Paths are resolved by the parent index. Open each verified mmap once per process.
        if path in worker.binary_paths and path not in worker.shards:
            shard = Shard(Path(path), privileged=not worker.is_crn)
            if shard.record_kind != (2 if worker.is_crn else 1):
                raise ValueError(f"Unexpected HPSH record kind in {path}: {shard.root}")
            worker.shards[path] = shard
        entries.append(OfflineGame(Path(path), offset, seed, None, worker.shards.get(path)))
    games = load_indexed_games(entries)
    if worker.is_crn:
        return fair_batch(games, worker.vocab, "cpu", worker.config)
    return pack_action_q(games, worker.vocab, "cpu", worker.config, return_turns=worker.return_turns)


def _goal2_to_device(inputs, device, cuda):
    if inputs is None or torch.device(device).type == "cpu":
        return inputs
    batch, *rest = inputs
    batch = {key: value.to(device, non_blocking=cuda) for key, value in batch.items()}
    return (batch, *(v.to(device, non_blocking=cuda) if torch.is_tensor(v) else v for v in rest))


def train_goal2(args):
    require_training_seeds(args)
    is_crn = args.mode == "delta-crn-ft"
    batch_size = args.batch_roots if is_crn else args.batch_games
    val = (index_shard_records(args.val_fair, fair=True, nested_limit=args.nested_limit if args.eval_fair_only else None)
           if args.val_fair else None)

    def assess():
        return eval_fair_roots(model, vocab, val, eval_mode=args.eval_mode, delta_v_beta=args.delta_v_beta,
                               batch_roots=args.batch_roots)

    if args.eval_fair_only:
        model, vocab = load_checkpoint(args.init, args.device)
        result = dict(eval_mode=args.eval_mode, delta_v_beta=args.delta_v_beta, **assess())
        line = json.dumps(result, allow_nan=False)
        print(line, flush=True)
        if args.out:
            (args.out / "fair-eval.json").write_text(line + "\n", encoding="utf-8")
        return result

    entries = index_shard_records(args.data, fair=is_crn, nested_limit=args.nested_limit)
    model, vocab = load_checkpoint(args.init, args.device, delta_arch=2 if is_crn else None)
    objective = delta_crn_objective if is_crn else action_q_objective
    use_anchor = args.value_anchor_weight if is_crn else args.kl_weight
    anchor = deepcopy(model).eval().requires_grad_(False) if use_anchor else None
    if is_crn:
        if args.freeze_trunk:
            model.eval().requires_grad_(False)
        model.delta_adv_head.train().requires_grad_(True)
        model.delta_xattn.train().requires_grad_(True)
        model.value_head.train(args.train_value).requires_grad_(args.train_value)
    set_train_dropout(model, args.train_dropout)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                                  weight_decay=args.wd)
    batches_per_epoch = math.ceil(len(entries) / batch_size)
    max_steps = args.max_steps or batches_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    cuda = torch.device(args.device).type == "cuda"
    step, seen, best = 0, 0, math.inf
    settings = {k: str(v) for k, v in vars(args).items()
                if k not in ("out", "resume", "eval_every", "device", "grad_checkpoint", "prefetch_workers")}
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        saved_settings = state.get("settings", {})
        if not is_crn and isinstance(saved_settings, dict):
            # Checkpoints predating turn weighting used uniform weights.
            legacy = dict(midgame_turn="3", midgame_vf_weight="1.0", midgame_policy_weight="1.0")
            if legacy.keys().isdisjoint(saved_settings):
                saved_settings = legacy | saved_settings
        if (saved_settings != settings or state["max_steps"] != max_steps
                or state["vocab"] != vocab or state["records"] != len(entries)):
            raise ValueError("Resume requires the same training configuration, data and vocabulary")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        step, seen, best = state["step"], state["seen"], state["best"]
        torch.set_rng_state(state["rng"])
        if cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], args.device)
        del state
    log_path = args.out / ("delta-crn-log.jsonl" if is_crn else "action-q-log.jsonl")
    if args.resume and log_path.exists():
        # A preemption may leave log lines after the last atomic checkpoint.
        lines = log_path.read_text(encoding="utf-8").splitlines()
        log_path.write_text("".join(line + "\n" for line in lines[:step]), encoding="utf-8")
    groups = _goal2_groups(entries, batch_size, args.seed, *divmod(seen, batches_per_epoch))
    skipped = 0
    with log_path.open("a" if args.resume else "w", encoding="utf-8") as log, ExitStack() as stack:
        if args.prefetch_workers:
            binary_paths = {str(e.path) for e in entries if e.shard is not None}
            return_turns = not is_crn and (args.midgame_policy_weight != 1. or args.midgame_vf_weight != 1.)
            pool = ProcessPoolExecutor(max_workers=args.prefetch_workers,
                                       mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_init_goal2_worker,
                                       initargs=(vocab, model.config, is_crn, return_turns, binary_paths))
            stack.callback(pool.shutdown, cancel_futures=True)
            pending = deque()
            max_in_flight = max(2, 2 * args.prefetch_workers)
        while step < max_steps:
            games = inputs = None
            if args.prefetch_workers:
                # Only consumed groups count toward resume, including empty batches and skipped FP16 updates.
                while len(pending) < min(max_in_flight, max_steps - step):
                    epoch, group = next(groups)
                    spec = [(str(e.path), e.offset, e.seed) for e in group]
                    pending.append((epoch, pool.submit(_pack_goal2_worker, spec)))
                epoch, future = pending.popleft()
                inputs = _goal2_to_device(future.result(), args.device, cuda)
            else:
                epoch, group = next(groups)
                games = load_indexed_games(group)
            seen += 1
            optimizer.zero_grad(set_to_none=True)
            result = objective(model, anchor, games, vocab, args, inputs=inputs)
            if result is None:
                skipped += 1
                if skipped >= 2 * batches_per_epoch - 1:
                    raise ValueError("No supervised decisions or EOT targets in the selected data")
                continue
            skipped = 0
            loss, terms = result
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            lr = optimizer.param_groups[0]["lr"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not args.fp16)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                if scaler.get_scale() < 1e-6:
                    raise FloatingPointError("Persistent FP16 gradient overflow")
                continue  # GradScaler skipped this update.
            scheduler.step()
            step += 1
            metrics = dict(step=step, epoch=epoch + 1, lr=lr, loss=loss.item(), grad_norm=norm.item(),
                           records=len(entries), **terms)
            save_now = step % args.eval_every == 0 or step == max_steps
            if save_now:
                if val:
                    metrics["train_pairs"] = metrics.pop("pairs")
                    metrics.update(eval_mode=args.eval_mode, delta_v_beta=args.delta_v_beta, **assess())
                criterion = metrics.get("val_bce", metrics["loss"])
                if criterion < best:
                    best = criterion
                    save_checkpoint(args.out / "best.pt", model, vocab, step=step, metrics=metrics)
                print(json.dumps(metrics, allow_nan=False), flush=True)
            log.write(json.dumps(metrics, allow_nan=False) + "\n")
            if save_now:
                log.flush()
                save_checkpoint(args.out / "last.pt", model, vocab, step=step, max_steps=max_steps, mode=args.mode,
                                settings=settings, records=len(entries), best=best, seen=seen,
                                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                scaler=scaler.state_dict(), rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(args.device) if cuda else None)
    save_checkpoint(args.out / "final.pt", model, vocab, step=step)


def train_delta_ft(args):
    require_training_seeds(args)
    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    model, vocab = load_checkpoint(args.init, args.device, attach_delta_head=True, delta_arch=args.delta_arch,
                                   mask_eot_dead_features=mask_override,
                                   eot_mask_version=eot_mask_version)
    aux_teacher = delta_aux_teacher(args)
    init_policy = None
    if (args.policy_kl_weight and not args.freeze_trunk) or args.value_anchor_weight > 0:
        init_policy = deepcopy(model).eval().requires_grad_(False)
    train_value = bool(args.delta_w_vf or args.value_anchor_weight)
    if args.freeze_trunk:
        model.requires_grad_(False)
        model.delta_adv_head.requires_grad_(True)
        if model.delta_xattn is not None:
            model.delta_xattn.requires_grad_(True)
        if train_value:
            model.value_head.requires_grad_(True)
    optimizer = online_optimizer(model, args.lr)
    steps = TrainingSteps(model, vocab, optimizer, args)
    train_index, val_index = index_delta_games(args.data, args)
    total_train_groups = sum(entry.n_groups for entry in train_index)
    total_val_groups = sum(entry.n_groups for entry in val_index)
    if not train_index or not val_index:
        raise ValueError("Delta fine-tuning requires usable groups in both train and validation seed splits")
    chunk_size = max(args.batch_games * 4, 32)
    rng = random.Random(args.seed)
    best = (-math.inf, -math.inf)
    with (args.out / "delta-ft-log.jsonl").open("w", encoding="utf-8") as log:
        for epoch in steps.epochs(args.epochs):
            rng.shuffle(train_index)
            fraction = (epoch - 1) / max(1, args.epochs - 1)
            lr = steps.set_lr(optimizer, schedule(args.lr, args.lr * args.lr_min_frac, fraction))
            model.train(not args.freeze_trunk)
            model.delta_adv_head.train()
            if model.delta_xattn is not None:
                model.delta_xattn.train()
            model.value_head.train(train_value or not args.freeze_trunk)
            list_sum = list_weight_sum = aux_list_sum = aux_weight_sum = 0
            for entries in batches(train_index, chunk_size):
                games = load_indexed_games(entries)
                traj_games = ([game for game in games if has_trajectory(game)]
                              if train_value or init_policy is not None else [])
                groups = [group for game in games for group in delta_groups(game, args)]
                rng.shuffle(groups)
                aux_groups = []
                if aux_teacher:
                    aux_groups = [group for game in games for group in delta_groups(game, args, teacher=aux_teacher)]
                    rng.shuffle(aux_groups)
                for group_batch, aux_batch in zip_longest(batches(groups, args.batch_groups),
                                                          batches(aux_groups, args.batch_groups)):
                    loss = None
                    if group_batch:
                        list_loss, _, _, _ = delta_sibling_loss(model, group_batch, vocab, args)
                        batch_weight = sum(g.weight for g in group_batch)
                        list_sum += batch_weight * list_loss.item()
                        list_weight_sum += batch_weight
                        loss = args.delta_w_adv * list_loss
                    if aux_batch:
                        aux_loss, _, _, _ = delta_sibling_loss(model, aux_batch, vocab, args, teacher_tau=args.delta_aux_tau)
                        batch_weight = sum(g.weight for g in aux_batch)
                        aux_list_sum += batch_weight * aux_loss.item()
                        aux_weight_sum += batch_weight
                        weighted_aux = args.delta_aux_weight * aux_loss
                        loss = weighted_aux if loss is None else loss + weighted_aux
                    if traj_games:
                        mini_games = rng.sample(traj_games, min(args.batch_games, len(traj_games)))
                        vf, aux, kl, val_anchor_loss, _, _ = delta_trajectory_losses(
                            model, init_policy, mini_games, vocab, args)
                        del mini_games
                        if args.delta_w_vf:
                            loss = loss + args.delta_w_vf * vf + args.aux_weight * aux
                        if len(kl):
                            loss = loss + args.policy_kl_weight * kl.mean()
                        if args.value_anchor_weight > 0:
                            loss = loss + args.value_anchor_weight * val_anchor_loss
                    optimize(model, optimizer, loss)
                    del loss
                    if steps.done:
                        break
                del games, groups, aux_groups, traj_games
                if steps.done:
                    break
            metrics = validate_delta_ft(model, init_policy, val_index, vocab, args, total_val_groups)
            if steps.limit:
                metrics.update(step=steps.step)
            metrics.update(epoch=epoch, lr=lr, train_list_loss=list_sum / list_weight_sum if list_weight_sum else None,
                           train_groups=total_train_groups, val_groups=total_val_groups)
            if aux_teacher:
                metrics["train_aux_list_loss"] = aux_list_sum / aux_weight_sum if aux_weight_sum else None
            if args.delta_turn_normalize:
                metrics["delta_turn_normalize"] = True
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            save_checkpoint(args.out / f"epoch-{epoch:04d}.pt", model, vocab, epoch=epoch)
            accuracy, list_loss = metrics["val_pair_acc"], metrics["val_list_loss"]
            if list_loss is None:
                accuracy, list_loss = metrics["val_aux_pair_acc"], metrics["val_aux_list_loss"]
            rank = (-1 if accuracy is None else accuracy, -list_loss)
            if rank > best:
                best = rank
                save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch)
    save_checkpoint(args.out / "final.pt", model, vocab, epoch=epoch, **({"step": steps.step} if steps.limit else {}))


def train_exit_offline(args):
    require_training_seeds(args)
    pairs = args.offline_pairs or [(directory, None) for directory in args.offline_dirs]
    train_index, val_index = index_offline_games(pairs, nested_limit=getattr(args, "nested_limit", None))
    if not train_index and not val_index:
        raise ValueError("No usable games in offline rollout shards")
    history_override = getattr(args, "history_mode", None)
    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    model, vocab = load_checkpoint(args.init, args.device, delta_arch=args.delta_arch,
                                   mask_eot_dead_features=mask_override, history_mode=history_override,
                                   eot_mask_version=eot_mask_version)
    base_vocab = vocab
    require_exit_delta_head(model, args)
    if history_override is None:
        init_policy = deepcopy(model).eval().requires_grad_(False)
    else:
        init_policy, init_vocab = load_checkpoint(args.init, args.device, delta_arch=args.delta_arch,
                                                   mask_eot_dead_features=mask_override,
                                                   eot_mask_version=eot_mask_version)
        if init_vocab != vocab:
            raise ValueError("Learner and initial policy checkpoints must share their vocabulary")
        init_policy.eval().requires_grad_(False)
    prior_models = {}
    for key in dict.fromkeys(path.resolve() if path is not None else None for _, path in pairs):
        if key is None:
            prior_models[key] = init_policy
        else:
            prior, prior_vocab = load_checkpoint(key, args.device)
            try:
                prior = align_reference_vocab(prior, prior_vocab, base_vocab)
            except ValueError as error:
                raise ValueError(f"Learner and collector checkpoints must share their vocabulary: {key}") from error
            prior_models[key] = prior.eval().requires_grad_(False)
    extra_embs = None
    if getattr(args, "expand_vocab_embeddings", None) is not None:
        extra_embs = json.loads(args.expand_vocab_embeddings.read_text(encoding="utf-8"))["embeddings"]
        model, vocab = expand_vocab_from_embeddings(model, base_vocab, extra_embs, init_policy, *prior_models.values())
    if args.dry_run_target_kl:
        sample = sample_offline_games(val_index or train_index, 500, args.seed)
        metrics = dry_run_target_kl(sample, prior_models, vocab, args, model.config)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        return

    if not train_index:
        raise ValueError("No offline training games with Seed % 10 != 0")
    if args.omniscient_critic is True and model.priv_critic is None:
        raise ValueError("--omniscient-critic requires a checkpoint with the auxiliary head")
    anchor = init_policy
    if args.anchor_mode != "self" and args.anchor is not None:
        anchor, anchor_vocab = load_checkpoint(args.anchor, args.device)
        try:
            anchor = align_reference_vocab(anchor, anchor_vocab, base_vocab)
        except ValueError as error:
            raise ValueError("Learner and anchor checkpoints must share their vocabulary") from error
        anchor.eval().requires_grad_(False)
        if extra_embs is not None:
            expand_model_vocab(anchor, base_vocab, extra_embs, zero_new=True)
    expert = load_online_expert(args)
    optimizer = online_optimizer(model, args.lr)
    steps = TrainingSteps(model, vocab, optimizer, args)
    rng = random.Random(args.seed)
    ids = list(range(len(train_index)))
    epoch_args = SimpleNamespace(**vars(args))
    epoch_args.update_epochs = 1
    pre = validate_own_games(model, init_policy, val_index, vocab, args, prior_models=prior_models)
    best = math.inf
    with (args.out / "exit-log.jsonl").open("w", encoding="utf-8") as log:
        for epoch in steps.epochs(args.update_epochs):
            rng.shuffle(ids)
            fraction = (steps.step / max(1, steps.limit - 1) if steps.limit else
                        (epoch - 1) / max(1, args.update_epochs - 1))
            lr = steps.set_lr(optimizer, schedule(args.lr, args.lr * args.lr_min_frac, fraction))
            updates = []
            for indices in batches(ids, args.batch_games):
                if steps.limit:
                    fraction = steps.step / max(1, steps.limit - 1)
                kl_weight = bc_anchor_weight(args, steps.step + 1 if steps.limit else epoch, fraction)
                bc_weight = schedule(args.bc_aux_weight, 0, fraction)
                entries = [train_index[i] for i in indices]
                updates.extend(online_update(model, anchor, init_policy, optimizer,
                                             load_indexed_games(entries), vocab, epoch_args, None,
                                             kl_weight, bc_weight, rng.choice(expert) if bc_weight else None,
                                             prior_keys=[entry.prior_key for entry in entries],
                                             prior_models=prior_models))
                if steps.done:
                    break
            if not sum(u["policy_steps"] for u in updates):
                raise RuntimeError("No eligible offline policy steps in this epoch")
            post = validate_own_games(model, init_policy, val_index, vocab, args, prior_models=prior_models)
            metrics = {key: float(np.mean([u[key] for u in updates]))
                       for key in ("pg_loss", "vf_loss", "kl_bc", "kl_self", "entropy",
                                   "eot_hist_consist")}
            if args.v_mono_weight > 0 and "v_mono_loss" in updates[0]:
                metrics.update({key: float(np.mean([u[key] for u in updates]))
                                for key in ("v_mono_loss", "v_mono_viol_hp", "v_mono_viol_attack")})
            if "delta_list_loss" in updates[0]:
                metrics.update({key: float(np.mean([u[key] for u in updates]))
                                for key in ("delta_list_loss", "value_anchor_mse")})
            if "delta_aux_list_loss" in updates[0]:
                metrics["delta_aux_list_loss"] = float(np.mean([u["delta_aux_list_loss"] for u in updates]))
            search_steps = sum(u["search_policy_steps"] for u in updates)
            target_kl = (sum(u["target_kl"] * u["search_policy_steps"] for u in updates) / search_steps
                         if search_steps else None)
            metrics.update(epoch=epoch, lr=lr, target_kl=target_kl, search_policy_steps=search_steps,
                           train_games=len(train_index), val_games=len(val_index))
            if steps.limit:
                metrics.update(step=steps.step)
            metrics.update({f"{phase}_{key}": value for phase, data in (("pre", pre), ("post", post))
                            for key, value in data.items()})
            if "val_aux_list_loss" in post:
                metrics.update(val_aux_list_loss=post["val_aux_list_loss"], val_aux_pair_acc=post["val_aux_pair_acc"])
            if args.delta_turn_normalize:
                metrics["delta_turn_normalize"] = True
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            save_checkpoint(args.out / f"epoch-{epoch:04d}.pt", model, vocab, epoch=epoch)
            score = offline_exit_score(post, getattr(args, "best_metric", "policy_kl"))
            if epoch == 1 or (score is not None and score < best):
                best = score if score is not None else math.inf
                save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch)
    save_checkpoint(args.out / "final.pt", model, vocab, epoch=epoch, **({"step": steps.step} if steps.limit else {}))


def require_exit_delta_head(model, args):
    if model.delta_adv_head is None:
        if getattr(args, "delta_w_adv", 0.0) > 0:
            raise ValueError("--delta-w-adv requires a checkpoint with delta_adv_head")
        if delta_aux_teacher(args):
            raise ValueError("--delta-aux-teacher with positive --delta-aux-weight requires a checkpoint with delta_adv_head")


def offline_exit_score(metrics, best_metric):
    if best_metric != "combo":
        return metrics.get(f"val_{best_metric}")
    scores = [metrics.get(key) for key in ("val_policy_kl", "val_eot_vf")]
    scores = [score for score in scores if score is not None]
    return sum(scores) if scores else None


def train_online(args):
    require_training_seeds(args)
    from autostone_gpu_server import control_rpc

    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    history_override = getattr(args, "history_mode", None)
    model, vocab = load_checkpoint(args.init, args.device, mask_eot_dead_features=mask_override,
                                   history_mode=history_override, eot_mask_version=eot_mask_version)
    base_vocab = vocab
    is_exit = args.mode == "exit"
    delta_enabled = is_exit and getattr(args, "delta_w_adv", 0.0) > 0
    if is_exit:
        require_exit_delta_head(model, args)
    anchor, anchor_vocab = load_checkpoint(args.anchor or args.init, args.device,
                                           mask_eot_dead_features=mask_override if args.anchor is None else None,
                                           eot_mask_version=eot_mask_version if args.anchor is None else None)
    if vocab != anchor_vocab:
        raise ValueError("Learner and anchor checkpoints must share their vocabulary")
    if args.omniscient_critic is True and model.priv_critic is None:
        raise ValueError("--omniscient-critic requires a checkpoint with the auxiliary head")
    anchor.eval().requires_grad_(False)
    init_policy = None
    if history_override is not None:
        init_policy, init_vocab = load_checkpoint(args.init, args.device,
                                                   mask_eot_dead_features=mask_override,
                                                   eot_mask_version=eot_mask_version)
        if init_vocab != vocab:
            raise ValueError("Learner and initial policy checkpoints must share their vocabulary")
        init_policy.eval().requires_grad_(False)
    elif delta_enabled or (is_exit and getattr(args, "value_anchor_weight", 0.0) > 0):
        init_policy = anchor if args.anchor is None else deepcopy(model).eval().requires_grad_(False)
    if getattr(args, "expand_vocab_embeddings", None) is not None:
        extra_embs = json.loads(args.expand_vocab_embeddings.read_text(encoding="utf-8"))["embeddings"]
        model, vocab = expand_vocab_from_embeddings(model, base_vocab, extra_embs, init_policy, anchor)
    expert = load_online_expert(args)
    optimizer = online_optimizer(model, args.lr)
    steps = TrainingSteps(model, vocab, optimizer, args)
    rng = random.Random(args.seed)
    pool_paths = list(dict.fromkeys(path.resolve() for path in (args.pool_ckpts or [args.init])))
    pool = [[path, 0.0, 0] for path in pool_paths[-args.pool_size:]]
    replay = deque(maxlen=args.replay_rounds)
    if is_exit and args.replay_rounds and args.replay_frac:
        for directory in args.replay_from[-args.replay_rounds:]:
            files = sorted(directory.glob("rollout-*.jsonl"))
            if not files:
                raise ValueError(f"No rollout shards available for replay in {directory}")
            games = read_games(files)
            previous_train, _ = split_own_games(list(games))
            replay.append(previous_train)
    log_path = args.out / f"{args.mode}-log.jsonl"
    with ExitStack() as stack:
        learner_start = opponent_start = args.init
        if vocab is not base_vocab:
            directory = Path(stack.enter_context(TemporaryDirectory(dir=args.out)))
            learner_start = directory / "learner.pt"
            save_checkpoint(learner_start, model, vocab)
            # The rollout server keeps a fixed vocabulary for each slot across reloads.
            pool_checkpoints = {}
            for path in dict.fromkeys([args.init.resolve(), *(entry[0] for entry in pool)]):
                opponent, opponent_vocab = load_checkpoint(path, "cpu")
                if opponent_vocab == base_vocab:
                    opponent, _ = expand_model_vocab(opponent, base_vocab, extra_embs, zero_new=True)
                    expanded_path = directory / f"opponent-{len(pool_checkpoints)}.pt"
                    save_checkpoint(expanded_path, opponent, vocab)
                    pool_checkpoints[path] = expanded_path
                elif opponent_vocab == vocab:
                    pool_checkpoints[path] = path
                else:
                    raise ValueError(f"Rollout checkpoint must share the base or expanded vocabulary: {path}")
                del opponent
            opponent_start = pool_checkpoints[args.init.resolve()]
            for entry in pool:
                entry[0] = pool_checkpoints[entry[0]]
        port = stack.enter_context(gpu_server(args, learner_start, opponent_start))
        log = stack.enter_context(log_path.open("w", encoding="utf-8"))
        for iteration in range(args.start_iter, args.start_iter + args.iterations):
            fraction = (iteration - 1) / max(1, args.total_iters - 1)
            lr = schedule(args.lr, args.lr * args.lr_min_frac, fraction)
            for group in optimizer.param_groups:
                group["lr"] = lr
            games, results, elapsed = collect_online(args, iteration, port, pool, rng)
            kl_weight = bc_anchor_weight(args, iteration, fraction)
            prog_pbrs = progress_pbrs_weight(args, iteration)
            bc_weight = schedule(args.bc_aux_weight, 0, fraction)
            rollout_policy = None
            if is_exit or args.kl_self_weight or (model.priv_critic is not None and args.omniscient_critic is not False):
                rollout_policy = deepcopy(model).eval().requires_grad_(False)
            train_games, val_games = split_own_games(games) if is_exit else (games, [])
            replay_games = []
            if is_exit and args.replay_frac and replay:
                available = [game for previous in replay for game in previous]
                replay_count = round(len(train_games) * args.replay_frac / (1 - args.replay_frac))
                replay_games = rng.sample(available, min(replay_count, len(available)))
            update_games = train_games + replay_games if replay_games else train_games
            if is_exit:
                pre = validate_own_games(model, init_policy if init_policy is not None else rollout_policy,
                                         val_games, vocab, args,
                                         init_policy=init_policy)
            adv, deviations = grouped_advantages(update_games, args.group_k if not is_exit else 1)
            stats = {}
            if v2:
                updates, stats = ppo_v2_iteration(model, anchor, rollout_policy, optimizer, games, vocab, args,
                                                  adv, kl_weight, bc_weight, expert, rng, progress_pbrs_coef=prog_pbrs)
            else:
                ids = list(range(len(update_games)))
                rng.shuffle(ids)
                updates = []
                for indices in batches(ids, args.batch_games):
                    expert_game = rng.choice(expert) if bc_weight else None
                    updates.extend(online_update(model, anchor, rollout_policy, optimizer, [update_games[i] for i in indices],
                                                 vocab, args, adv[indices], kl_weight, bc_weight, expert_game,
                                                 init_policy=init_policy, progress_pbrs_coef=prog_pbrs))
            if not sum(u["policy_steps"] for u in updates):
                raise RuntimeError("No eligible online policy steps in this iteration")
            metrics = {key: float(np.mean([u[key] for u in updates])) for key in updates[0]}
            metrics.update(iteration=iteration, games=len(games), games_per_sec=len(games) / elapsed, lr=lr,
                           kl_bc_weight=kl_weight, kl_self_weight=args.kl_self_weight,
                           progress_pbrs_coef=prog_pbrs,
                           group_reward_std=float(np.mean(deviations)) if deviations else 0.0,
                           paired_groups=len(deviations))
            if is_exit:
                post = validate_own_games(model, rollout_policy, val_games, vocab, args, init_policy=init_policy)
                metrics.update(train_games=len(train_games), val_games=len(val_games), replay_games=len(replay_games))
                metrics.update({f"{phase}_{key}": value for phase, data in (("pre", pre), ("post", post))
                                for key, value in data.items()})
                for key in ("search_policy_steps", "search_policy_losing_steps"):
                    metrics[key] = sum(u[key] for u in updates) // args.update_epochs
                if args.delta_turn_normalize:
                    metrics["delta_turn_normalize"] = True
                replay.append(train_games)
            del rollout_policy
            for name in ("self", "pool", "v6fast", "v5"):
                values = results[name]
                metrics[f"games_vs_{name}"] = len(values)
                metrics[f"winrate_vs_{name}"] = float(np.mean(values)) if values else None
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            path = args.out / f"iter-{iteration:04d}.pt"
            save_checkpoint(path, model, vocab, iteration=iteration)
            if iteration + 1 < args.start_iter + args.iterations:
                control_rpc(port, "reload", slot=0, path=str(path.resolve()))
            if iteration % args.pool_every == 0:
                pool.append([path, 0.0, 0])
                del pool[:-args.pool_size]
    steps.finish()


def add_delta_teacher_options(parser, default_tau):
    parser.add_argument("--delta-turn-normalize", action="store_true",
                        help="Weight each valid sibling group by the inverse count for its seat and turn.")
    parser.add_argument("--delta-teacher", default="v63_static", choices=DELTA_TEACHERS)
    parser.add_argument("--delta-teacher-lambda", type=float, default=1.0)
    parser.add_argument("--delta-teacher-tau", type=float, default=default_tau)
    parser.add_argument("--delta-student-tau", type=float, default=1.0)
    parser.add_argument("--delta-aux-teacher", choices=DELTA_TEACHERS, default=None)
    parser.add_argument("--delta-aux-weight", type=float, default=0.0)
    parser.add_argument("--delta-aux-tau", type=float, default=0.12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--device", default="cuda")
    common.add_argument("--bf16", action="store_true")
    common.add_argument("--allow-locked-test-seeds", action="store_true")
    common.add_argument("--in-turn-vf-weight", type=float, default=0.25)
    common.add_argument("--turn0-weight", type=float, default=1.5)
    common.add_argument("--aux-weight", type=float, default=0.1)
    common.add_argument("--priv-vf-weight", type=float, default=0.5)
    common.add_argument("--omniscient-critic", action=argparse.BooleanOptionalAction, default=None)
    eot_options = argparse.ArgumentParser(add_help=False)
    eot_options.add_argument("--mask-eot-dead-features", action="store_true", default=False,
                             help="Mask causally dead own features on end-of-turn inputs.")
    eot_options.add_argument("--eot-mask-version", type=int, choices=(1, 2, 3), default=None,
                             help="End-of-turn feature mask version. Versions 2 and 3 enable masking.")
    modes = parser.add_subparsers(dest="mode", required=True)

    def training_mode(name, *, seed=17, batch_games=2, **options):
        mode = modes.add_parser(name, parents=[common, eot_options], **options)
        mode.add_argument("--seed", type=int, default=seed)
        mode.add_argument("--batch-games", type=int, default=batch_games)
        mode.add_argument("--val-fair", type=Path)
        mode.add_argument("--eval-every", type=int, default=100)
        mode.add_argument("--eval-mode", choices=("neural", "delta"),
                          default="delta" if name == "delta-ft" else "neural")
        mode.add_argument("--fair-delta-v-beta", type=float, default=1.)
        if name not in ("grpo", "ppo"):
            mode.add_argument("--nested-limit", type=int)
            mode.add_argument("--max-steps", type=int)
            mode.add_argument("--train-dropout", type=float)
        return mode

    for name in ("action-q-ft", "delta-crn-ft"):
        crn = name == "delta-crn-ft"
        goal = modes.add_parser(name, help="Paired CRN sibling training" if crn else "Search-Q policy and EOT training")
        goal.add_argument("--init", type=Path, required=True)
        goal.add_argument("--data", type=Path, nargs="+", required=not crn)
        goal.add_argument("--out", type=Path, required=not crn)
        goal.add_argument("--device", default="cuda")
        goal.add_argument("--seed", type=int, default=17)
        goal.add_argument("--nested-limit", type=int)
        goal.add_argument("--max-steps", type=int, help="Exact optimizer budget. Defaults to one pass.")
        goal.add_argument("--prefetch-workers", type=int,
                          help="CPU prefetch processes. Defaults to 0 (synchronous). Specifying this option, "
                               "including 0, enables deterministic CUDA training for exact comparisons.")
        goal.add_argument("--train-dropout", type=float)
        goal.add_argument("--lr", type=float, default=1e-4 if crn else 3e-5)
        goal.add_argument("--wd", type=float, default=0.01)
        goal.add_argument("--val-fair", "--val", type=Path)
        goal.add_argument("--eval-every", type=int, default=100)
        goal.add_argument("--batch-roots", type=int, default=16)
        goal.add_argument("--eval-mode", choices=("neural", "delta"), default="delta" if crn else "neural")
        goal.add_argument("--delta-v-beta", type=float, default=1.)
        goal.add_argument("--resume", type=Path, help="Resume this run from last.pt")
        precision = goal.add_mutually_exclusive_group()
        precision.add_argument("--fp16", action="store_true")
        precision.add_argument("--bf16", action="store_true")
        goal.add_argument("--grad-checkpoint", action="store_true")
        goal.set_defaults(allow_locked_test_seeds=False, eval_fair_only=False)
        if crn:
            goal.add_argument("--eval-fair-only", action="store_true")
            goal.add_argument("--lambda-diff", type=float, default=0.5)
            trunk = goal.add_mutually_exclusive_group()
            trunk.add_argument("--freeze-trunk", action="store_true", default=True)
            trunk.add_argument("--unfreeze-trunk", action="store_false", dest="freeze_trunk")
            goal.add_argument("--train-value", action="store_true")
            goal.add_argument("--value-anchor-weight", type=float, default=0.,
                              help="MSE to the frozen initial EOT logits when training the trunk or value head.")
        else:
            goal.add_argument("--batch-games", type=int, default=2)
            goal.add_argument("--kl-weight", type=float, default=0.1)
            goal.add_argument("--rank-weight", type=float, default=0.25)
            goal.add_argument("--vf-weight", type=float, default=1.)
            goal.add_argument("--q-temp", type=float, default=0.5)
            goal.add_argument("--midgame-turn", type=int, default=3,
                              help="First turn receiving midgame weights (inclusive).")
            goal.add_argument("--midgame-vf-weight", type=float, default=1.)
            goal.add_argument("--midgame-policy-weight", type=float, default=1.)

    bc = training_mode("bc", help="trajectory behavior cloning")
    bc.add_argument("--expert-dirs", type=Path, nargs="+", required=True)
    bc.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    bc.add_argument("--config", type=Path)
    bc.add_argument("--init-ckpt", type=Path, help="Warm start with the checkpoint's config, vocabulary and dense stats")
    bc.add_argument("--epochs", type=int, default=10)
    bc.add_argument("--lr", type=float, default=3e-4)
    bc.add_argument("--wd", type=float, default=0.02)
    bc.add_argument("--forbid-seeds", default=FORBID)
    bc.add_argument("--card-delta-lr-mult", type=float, default=1.0)
    bc.add_argument("--card-delta-wd", type=float)
    bc.add_argument("--sot-vf-weight", type=float, default=0.0)
    bc.add_argument("--use-matchup-offset", action="store_true", help="train win logits relative to a matchup prior")
    bc.add_argument("--soft-kl-weight", type=float, default=0.5)
    bc.add_argument("--search-q-kl-weight", type=float, default=0.0)
    bc.add_argument("--search-q-tau", type=float, default=0.033)
    bc.add_argument("--root-v-distill-weight", type=float, default=0.0)
    bc.add_argument("--label-smoothing", type=float, default=0.02)
    bc.add_argument("--delta-aux-weight", type=float, default=0.25)

    value_ft = training_mode("value-ft", help="outcome value fine-tuning with optional policy BC")
    value_ft.add_argument("--init", type=Path, required=True)
    value_ft.add_argument("--data-dirs", type=Path, nargs="+", required=True,
                          help="Directories or individual HPSH or JSONL shards.")
    value_ft.add_argument("--val-dirs", type=Path, nargs="+", default=None,
                          help="Validation shards or directories, filtered by Seed %% val_mod == 0.")
    value_ft.add_argument("--epochs", type=int, default=6)
    value_ft.add_argument("--lr", type=float, default=1e-4)
    value_ft.add_argument("--lr-min-frac", type=float, default=0.1)
    value_ft.add_argument("--wd", type=float, default=0.01)
    value_ft.add_argument("--eot-vf-weight", type=float, default=2.5)
    value_ft.add_argument("--val-mod", type=int, default=10)
    value_ft.add_argument("--td-weight", type=float, default=0.0,
                          help="Blend weight for TD-lambda returns in value targets.")
    value_ft.add_argument("--lam-turn", type=float, default=0.8)
    value_ft.add_argument("--value-anchor-weight", type=float, default=0.0,
                          help="Weight on MSE to the initial value logits.")
    value_ft.add_argument("--freeze-trunk", action="store_true")
    value_ft.add_argument("--freeze-policy-delta", action="store_true",
                          help="Freeze policy and sibling-advantage head parameters.")
    value_ft.add_argument("--policy-kl-weight", type=float, default=0.5)
    value_ft.add_argument("--policy-bc-weight", type=float, default=0.0)
    value_ft.add_argument("--label-smoothing", type=float, default=0.02)
    value_ft.add_argument("--soft-kl-weight", type=float, default=0.5)
    delta_ft = training_mode("delta-ft", seed=42, batch_games=8, help="listwise sibling advantage fine-tuning")
    delta_ft.add_argument("--data", type=Path, nargs="+", required=True)
    delta_ft.add_argument("--init", type=Path, required=True)
    delta_ft.add_argument("--epochs", type=int, default=6)
    delta_ft.add_argument("--lr", type=float, default=1e-4)
    delta_ft.add_argument("--lr-min-frac", type=float, default=0.1)
    delta_ft.add_argument("--batch-groups", type=int, default=16)
    delta_ft.add_argument("--delta-arch", type=int, choices=(1, 2), default=None)
    add_delta_teacher_options(delta_ft, 0.5)
    delta_ft.add_argument("--delta-w-adv", type=float, default=1.0)
    delta_ft.add_argument("--delta-w-vf", type=float, default=1.0)
    delta_ft.add_argument("--policy-kl-weight", type=float, default=0.1)
    delta_ft.add_argument("--value-anchor-weight", type=float, default=0.0)
    delta_ft.add_argument("--freeze-trunk", action="store_true")
    for mode in ("grpo", "ppo", "exit"):
        is_exit = mode == "exit"
        online = training_mode(mode)
        if mode == "ppo":
            online.set_defaults(mode="grpo")
        online.add_argument("--init", type=Path, required=True)
        online.add_argument("--history-mode", choices=HISTORY_MODES, default=None)
        online.add_argument("--anchor", type=Path)
        online.add_argument("--expand-vocab-embeddings", type=Path, default=None)
        online.add_argument("--lr", type=float, default=3e-5)
        online.add_argument("--lr-min-frac", type=float, default=0.1)
        online.add_argument("--iterations", type=int, default=20)
        online.add_argument("--start-iter", type=int, default=1)
        online.add_argument("--total-iters", type=int)
        online.add_argument("--update-epochs", type=int, default=2)
        online.add_argument("--first", type=int, default=6900000)
        online.add_argument("--rollout-seeds", type=int, default=4)
        online.add_argument("--workers", type=int, default=4)
        online.add_argument("--rollout-procs", type=int, default=8)
        online.add_argument("--group-k", type=int, default=4)
        online.add_argument("--rollout-k", type=int, default=16 if is_exit else 1)
        online.add_argument("--search-mode", choices=("gumbel", "legacy"), default="gumbel" if is_exit else "legacy")
        online.add_argument("--gumbel-m", type=int, default=8)
        online.add_argument("--gumbel-scale", type=float, default=1.0 if is_exit else 0.0)
        online.add_argument("--gumbel-cvisit", type=float, default=10.0)
        online.add_argument("--gumbel-cscale", type=float, default=0.5)
        online.add_argument("--lethal-k", type=int, default=64 if is_exit else 0)
        online.add_argument("--plan-reuse", type=int, choices=(0, 1), default=0)
        add_reply_search_options(online)
        online.add_argument("--mull-draws", type=int, default=4)
        online.add_argument("--temperature", type=float, default=1.0)
        online.add_argument("--lam-turn", type=float, default=0.8)
        online.add_argument("--gae-weight", type=float, default=1.0)
        online.add_argument("--td-weight", type=float, default=0.5)
        online.add_argument("--eot-vf-weight", type=float, default=2.5 if is_exit else 1.0)
        online.add_argument("--pbrs-coef", type=float, default=0.0)
        online.add_argument("--pbrs-unistone")
        online.add_argument("--progress-pbrs-coef", type=float, default=0.0,
                            help="Initial weight for public progress shaping of policy advantages")
        online.add_argument("--progress-pbrs-zero-iter", type=int, default=0,
                            help="Iteration when linear progress shaping decay reaches zero (0 keeps it constant)")
        online.add_argument("--progress-pbrs-gamma", type=float, default=1.0,
                            help="Discount for the next progress potential in (0, 1]")
        online.add_argument("--anchor-mode", choices=("decay", "self", "bc"), default="decay" if is_exit else "bc")
        online.add_argument("--kl-self-weight", type=float, default=0.02 if is_exit else 0.0)
        online.add_argument("--kl-bc-start", type=float, default=0.01 if is_exit else 0.02)
        online.add_argument("--kl-bc-end", type=float, default=0.003)
        online.add_argument("--kl-bc-zero-iter", type=int, default=3)
        online.add_argument("--bc-aux-weight", type=float, default=0.0)
        online.add_argument("--bc-aux-dirs", type=Path, nargs="+")
        online.add_argument("--clip", type=float, default=0.2)
        online.add_argument("--entropy-coef", type=float, default=0.01)
        online.add_argument("--awr-temperature", type=float, default=0.5)
        online.add_argument("--self-weight", type=float, default=0.5)
        online.add_argument("--pool-weight", type=float, default=0.5)
        online.add_argument("--v6fast-weight", type=float, default=0.0)
        online.add_argument("--v6fast-unistone")
        online.add_argument("--v5-weight", type=float, default=0.0)
        online.add_argument("--pool-every", type=int, default=1)
        online.add_argument("--pool-size", type=int, default=8)
        online.add_argument("--pool-ckpts", nargs="+", type=Path)
        online.add_argument("--replay-rounds", type=int, default=1 if is_exit else 0)
        online.add_argument("--replay-frac", type=float, default=0.25)
        online.add_argument("--replay-from", type=Path, nargs="+", default=[],
                            help="Previous round output directories containing training rollout shards.")
        online.add_argument("--port", type=int, default=0)
        online.add_argument("--compile", action="store_true")
        add_worker_options(online)
        online.add_argument("--worker-timeout", type=int, default=3600)
        if is_exit:
            online.add_argument("--delta-arch", type=int, choices=(1, 2), default=None)
            online.add_argument("--delta-w-adv", type=float, default=0.0)
            add_delta_teacher_options(online, 0.12)
            online.add_argument("--delta-max-groups-per-step", type=int, default=24)
            online.add_argument("--exit-vf-weight", type=float, default=1.0)
            online.add_argument("--eot-hist-consist-coef", type=float, default=0.0)
            online.add_argument("--value-anchor-weight", type=float, default=0.0)
            online.add_argument("--v-mono-weight", type=float, default=0.0)
            online.add_argument("--v-mono-margin", type=float, default=0.010)
            online.add_argument("--v-mono-max-rows", type=int, default=32)
            offline = online.add_mutually_exclusive_group()
            offline.add_argument("--offline-dirs", type=Path, nargs="+", default=[],
                                 help="Train from saved rollout shards using --init as the collector prior.")
            offline.add_argument("--offline-pairs", type=parse_offline_pair, nargs="+", default=[],
                                 metavar="DIR=PRIOR_CKPT",
                                 help="Train jointly from saved rollout shards and their collector checkpoints.")
            online.add_argument("--dry-run-target-kl", action="store_true",
                                help="Measure offline target KL without training.")
            online.add_argument("--best-metric", choices=("policy_kl", "eot_vf", "combo"), default="policy_kl",
                                help="Validation metric to minimize when saving the best offline checkpoint.")
    argv = sys.argv[1:]
    if argv[:1] == ["--eval-fair-only"]:
        argv = ["delta-crn-ft", *argv]
    if argv[:1] == ["--mode"] and len(argv) > 1 and argv[1] in ("delta-ft", "exit"):
        argv = argv[1:]
    args = parser.parse_args(argv)
    check_seed_args(parser, args, (args.seed, 1))
    for name in ("batch_games", "batch_roots", "max_steps", "nested_limit", "eval_every", "midgame_turn"):
        if getattr(args, name, None) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if getattr(args, "train_dropout", None) is not None and not 0 <= args.train_dropout < 1:
        parser.error("--train-dropout must be in [0, 1)")
    if not math.isfinite(getattr(args, "fair_delta_v_beta", 1.)):
        parser.error("--fair-delta-v-beta must be finite")
    if args.mode in ("action-q-ft", "delta-crn-ft"):
        explicit_prefetch = args.prefetch_workers is not None
        if not explicit_prefetch:
            args.prefetch_workers = 0
        if args.prefetch_workers < 0:
            parser.error("--prefetch-workers must be nonnegative")
        if args.eval_fair_only:
            if not args.val_fair or args.resume:
                parser.error("--eval-fair-only requires --val and cannot resume training")
        elif not args.out or not args.data:
            parser.error("Training requires --out and --data")
        if args.fp16 and torch.device(args.device).type != "cuda":
            parser.error("--fp16 requires CUDA")
        for name in ("lr", "wd", "q_temp", "kl_weight", "rank_weight", "vf_weight", "lambda_diff", "delta_v_beta",
                     "value_anchor_weight", "midgame_vf_weight", "midgame_policy_weight"):
            value = getattr(args, name, 1.)
            if (not math.isfinite(value) or (name != "delta_v_beta" and value < 0)
                    or (name in ("lr", "q_temp", "midgame_vf_weight", "midgame_policy_weight") and value == 0)):
                parser.error(f"Invalid --{name.replace('_', '-')}")
        torch.set_num_threads(2)
        torch.manual_seed(args.seed)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
        if explicit_prefetch and not args.eval_fair_only and torch.device(args.device).type == "cuda":
            # Large CUDA embedding gradients otherwise vary even between two synchronous runs.
            previous = torch.get_deterministic_debug_mode()
            try:
                torch.use_deterministic_algorithms(True)
                return train_goal2(args)
            finally:
                torch.set_deterministic_debug_mode(previous)
        return train_goal2(args)
    if args.mode == "exit" and not (args.offline_dirs or args.offline_pairs) and (
            args.max_steps is not None or args.nested_limit is not None or args.train_dropout is not None):
        parser.error("Step, prefix and dropout overrides for exit require offline data")
    if getattr(args, "v5_weight", 0):
        parser.error("v5 cannot be used as a training opponent")
    if args.mode in ("delta-ft", "exit"):
        if not math.isfinite(args.delta_aux_weight) or args.delta_aux_weight < 0:
            parser.error("--delta-aux-weight must be finite and nonnegative")
        if not math.isfinite(args.delta_aux_tau) or args.delta_aux_tau <= 0:
            parser.error("--delta-aux-tau must be finite and positive")
        uses_scale_blend = args.delta_teacher in DELTA_SCALE_BLENDS or args.delta_aux_teacher in DELTA_SCALE_BLENDS
        if uses_scale_blend and not 0 <= args.delta_teacher_lambda <= 1:
            parser.error("--delta-teacher-lambda must be in [0, 1] for scale-matched blends")
    if args.mode == "bc":
        if args.epochs < 1 or not (0 <= args.soft_kl_weight <= 1 and 0 <= args.label_smoothing < 1):
            parser.error("Invalid BC epochs, KL weight, or label smoothing")
        if not math.isfinite(args.delta_aux_weight) or args.delta_aux_weight < 0:
            parser.error("--delta-aux-weight must be finite and nonnegative")
        try:
            seed_ranges(args.forbid_seeds)
            check_bc_init_path(args.init_ckpt)
        except ValueError as exc:
            parser.error(str(exc))
        for name in ("card_delta_lr_mult", "card_delta_wd", "sot_vf_weight", "search_q_kl_weight",
                     "root_v_distill_weight"):
            value = getattr(args, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
        if not math.isfinite(args.search_q_tau) or args.search_q_tau <= 0:
            parser.error("--search-q-tau must be finite and positive")
    elif args.mode == "delta-ft":
        if min(args.epochs, args.batch_groups) < 1:
            parser.error("--epochs and --batch-groups must be positive")
        for name in ("lr", "delta-teacher-tau", "delta-student-tau"):
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value <= 0:
                parser.error(f"--{name} must be finite and positive")
        if not 0 < args.lr_min_frac <= 1 or not math.isfinite(args.delta_teacher_lambda):
            parser.error("Expected --lr-min-frac in (0, 1] and a finite --delta-teacher-lambda")
        for name in ("delta-w-adv", "delta-w-vf", "policy-kl-weight", "value-anchor-weight", "aux-weight"):
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value < 0:
                parser.error(f"--{name} must be finite and nonnegative")
    elif args.mode == "value-ft":
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
        if args.val_mod < 2:
            parser.error("--val-mod must be at least 2")
        if not 0 < args.lr_min_frac <= 1.0:
            parser.error("--lr-min-frac must be in (0, 1]")
        for name in ("lr", "wd", "eot-vf-weight", "policy-kl-weight", "policy-bc-weight", "value-anchor-weight"):
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value < 0:
                parser.error(f"--{name} must be finite and nonnegative")
        for name in ("td-weight", "lam-turn"):
            if not 0 <= getattr(args, name.replace("-", "_")) <= 1:
                parser.error(f"--{name} must be in [0, 1]")
        if not 0 <= args.soft_kl_weight <= 1:
            parser.error("--soft-kl-weight must be in [0, 1]")
        if not 0 <= args.label_smoothing < 1:
            parser.error("--label-smoothing must be in [0, 1)")
        if args.policy_bc_weight > 0 and args.freeze_trunk:
            parser.error("--policy-bc-weight must be zero with --freeze-trunk")
        if args.freeze_policy_delta and args.freeze_trunk:
            parser.error("--freeze-policy-delta cannot be combined with --freeze-trunk")
        if args.freeze_policy_delta and args.policy_bc_weight > 0:
            parser.error("--policy-bc-weight must be zero with --freeze-policy-delta")
    else:
        try:
            effective_search = nondefault_search_options(args)
        except ValueError as error:
            parser.error(str(error))
        args.q_norm = effective_search.get("q_norm", "none")
        if args.rollout_procs < 1:
            parser.error("--rollout-procs must be positive")
        if args.mode == "exit":
            if args.dry_run_target_kl and not (args.offline_dirs or args.offline_pairs):
                parser.error("--dry-run-target-kl requires --offline-dirs or --offline-pairs")
            for name in ("delta-w-adv", "exit-vf-weight", "eot-hist-consist-coef", "value-anchor-weight"):
                value = getattr(args, name.replace("-", "_"))
                if not math.isfinite(value) or value < 0:
                    parser.error(f"--{name} must be finite and nonnegative")
            if not math.isfinite(args.v_mono_weight) or args.v_mono_weight < 0:
                parser.error("--v-mono-weight must be finite and nonnegative")
            if not math.isfinite(args.v_mono_margin):
                parser.error("--v-mono-margin must be finite")
            if args.v_mono_max_rows < 1:
                parser.error("--v-mono-max-rows must be positive")
            for name in ("delta-teacher-tau", "delta-student-tau"):
                value = getattr(args, name.replace("-", "_"))
                if not math.isfinite(value) or value <= 0:
                    parser.error(f"--{name} must be finite and positive")
            if not math.isfinite(args.delta_teacher_lambda):
                parser.error("--delta-teacher-lambda must be finite")
            if args.delta_max_groups_per_step < 1:
                parser.error("--delta-max-groups-per-step must be positive")
        if not 0 < args.lr_min_frac <= 1.0:
            parser.error("--lr-min-frac must be in (0, 1]")
        last_iter = args.start_iter + args.iterations - 1
        if args.total_iters is None:
            args.total_iters = last_iter
        if not 1 <= args.group_k <= 8 or min(args.rollout_seeds, args.workers, args.iterations,
                                              args.update_epochs, args.pool_size, args.pool_every, args.start_iter) < 1:
            parser.error("Invalid online batch or iteration sizes")
        if args.total_iters < last_iter:
            parser.error("--total-iters must include the last requested iteration")
        if args.mode != "exit" or not (args.offline_dirs or args.offline_pairs):
            check_seed_args(parser, args, (args.first, last_iter * args.rollout_seeds))
        if not (1 <= args.rollout_k <= 65535 and 0 <= args.lethal_k <= 65535 and
                min(args.gumbel_m, args.mull_draws) >= 1 and min(args.reply_w, args.reply_top) >= 0):
            parser.error("Invalid online search budget")
        regularization = (args.kl_self_weight, args.kl_bc_start, args.kl_bc_end, args.eot_vf_weight)
        search_coefficients = (args.gumbel_scale, args.gumbel_cvisit, args.gumbel_cscale)
        if any(not math.isfinite(x) or x < 0 for x in regularization + search_coefficients):
            parser.error("Search, EOT and KL weights must be finite and nonnegative")
        if args.kl_bc_zero_iter < 1 or args.replay_rounds < 0 or not 0 <= args.replay_frac < 1:
            parser.error("Invalid BC KL decay or replay options")
        if args.mode == "grpo" and args.rollout_k != 1:
            parser.error("GRPO requires direct sampling (--rollout-k 1)")
        weights = (args.self_weight, args.pool_weight, args.v6fast_weight, args.v5_weight)
        if min(weights) < 0 or sum(weights) <= 0 or (args.v6fast_weight and not args.v6fast_unistone):
            parser.error("Invalid opponent mix or missing --v6fast-unistone")
        if args.temperature <= 0 or args.awr_temperature <= 0 or not 0 <= args.lam_turn <= 1 or not 0 <= args.td_weight <= 1:
            parser.error("Invalid temperature, lambda, or TD weight")
        if args.pbrs_coef and not args.pbrs_unistone:
            parser.error("--pbrs-coef requires --pbrs-unistone")
        if not math.isfinite(args.progress_pbrs_coef) or args.progress_pbrs_coef < 0:
            parser.error("--progress-pbrs-coef must be finite and nonnegative")
        if args.progress_pbrs_zero_iter < 0:
            parser.error("--progress-pbrs-zero-iter must be nonnegative")
        if not math.isfinite(args.progress_pbrs_gamma) or not 0 < args.progress_pbrs_gamma <= 1:
            parser.error("--progress-pbrs-gamma must be finite and in (0, 1]")
        if args.bc_aux_weight < 0 or (args.bc_aux_weight and not args.bc_aux_dirs):
            parser.error("A positive --bc-aux-weight requires --bc-aux-dirs")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.mode == "exit" and args.dry_run_target_kl:
        return train_exit_offline(args)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "bc":
        train_bc(args)
    elif args.mode == "value-ft":
        train_value_ft(args)
    elif args.mode == "delta-ft":
        train_delta_ft(args)
    elif args.mode == "exit" and (args.offline_dirs or args.offline_pairs):
        train_exit_offline(args)
    else:
        train_online(args)


if __name__ == "__main__":
    main()
