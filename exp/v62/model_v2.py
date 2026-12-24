import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .encoder_v2 import catalog, numeric_dims
from .model import Block, Numeric, V62RawPolicyModel


def gather(h, pos):
    index = pos.long().clamp_min(0).unsqueeze(-1).expand(-1, -1, h.size(-1))
    return h.gather(1, index) * (pos >= 0).unsqueeze(-1)


@dataclass
class V622Config:
    version: str = "v6.2.2"
    vocab_size: int = 4096
    d_model: int = 384
    n_reader_layers: int = 2
    n_game_layers: int = 10
    n_card_tokens: int = 1
    max_card_len: int = 256
    n_heads: int = 6
    ffn_dim: int = 1024
    max_seq_len: int = 1024
    max_refs: int = 192
    max_entities: int = 128
    rope_theta: float = 10000.0
    permute_pointers: bool = True
    ptr_dim: int = 64
    value_dropout: float = 0.2
    categorical: bool = False
    canonical_hand_slot: bool = False
    dueling_advantage: bool = False
    q_head: bool = False
    max_events: int = 64
    macro_skip_hidden: int = 0
    card_id_vocab: int = 0
    comp_role_vocab: int = 8

    def __post_init__(self):
        if self.comp_role_vocab not in (8, 9):
            raise ValueError("comp_role_vocab must be 8 or 9")



def rope(module, cfg, length):
    hd = cfg.d_model // cfg.n_heads
    assert cfg.d_model % cfg.n_heads == 0 and hd % 2 == 0
    angles = torch.outer(torch.arange(length), cfg.rope_theta ** (-torch.arange(0, hd, 2)/hd))
    module.register_buffer("cos", angles.cos(), persistent=False)
    module.register_buffer("sin", angles.sin(), persistent=False)


class CardTextReader(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.theta = cfg.rope_theta
        self.tok_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.reader_blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_reader_layers))
        self.card_queries = nn.Parameter(torch.randn(cfg.n_card_tokens, d)*0.02)
        self.norm_q = nn.RMSNorm(d, eps=1e-6)
        self.norm_kv = nn.RMSNorm(d, eps=1e-6)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.kv_proj = nn.Linear(d, 2*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d, eps=1e-6)
        self.up = nn.Linear(d, 2*cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, d, bias=False)
        self.norm = nn.RMSNorm(d, eps=1e-6)
        rope(self, cfg, cfg.max_card_len)

    def forward(self, ids, valid):
        return self._forward_chunk(ids, valid)

    def _forward_chunk(self, ids, valid):
        u, t = ids.shape
        k, d = self.card_queries.shape
        if not u:
            return self.card_queries.new_empty(0, k, d)
        x = self.tok_emb(ids)
        mask = valid[:, None, None, :]
        cos, sin = self.cos[:t], self.sin[:t]
        if t > len(self.cos):
            # Runtime text can exceed the catalog's precomputed RoPE range.
            hd = d // self.heads
            angles = torch.outer(torch.arange(t, device=x.device),
                                 self.theta ** (-torch.arange(0, hd, 2, device=x.device)/hd))
            cos, sin = angles.cos(), angles.sin()
        for block in self.reader_blocks:
            x = block(x, cos, sin, mask)
        q = self.q_proj(self.norm_q(self.card_queries)).view(k, self.heads, -1)
        key, val = self.kv_proj(self.norm_kv(x)).view(u, t, 2, self.heads, -1).transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(q.transpose(0, 1).expand(u, -1, -1, -1),
                                           key, val, attn_mask=mask)
        x = self.card_queries + self.out(y.transpose(1, 2).reshape(u, k, d))
        gate, h = self.up(self.norm2(x)).chunk(2, -1)
        return self.norm(x + self.down(F.silu(gate)*h))


class V622Model(nn.Module):
    pointers = V62RawPolicyModel.pointers

    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or V622Config()
        d = cfg.d_model
        self.reader = CardTextReader(cfg)
        self.card_scale = nn.Parameter(torch.tensor(0.04))
        self.src_card_proj = nn.Linear(d, d, bias=False)
        self.tgt_card_proj = nn.Linear(d, d, bias=False)
        self.kinds = ["ent"]
        if cfg.n_card_tokens > 1:
            self.card_slot_emb = nn.Embedding(cfg.n_card_tokens, d)
            self.kinds.append("ref")
        for kind in self.kinds:
            size = cfg.max_refs if kind == "ref" else cfg.max_entities
            seed = 20261215 if kind == "ref" else 20261216
            rows = torch.randn(size-1, cfg.ptr_dim, generator=torch.Generator().manual_seed(seed))
            self.register_buffer(kind + "_codes", F.pad(F.normalize(rows, dim=-1), (0, 0, 1, 0)))
            for prefix in ("", "src_", "tgt_"):
                setattr(self, prefix + kind + "_proj", nn.Linear(cfg.ptr_dim, d, bias=False))
        dims = numeric_dims(cfg.categorical, cfg.comp_role_vocab)
        self.numeric = nn.ModuleDict({k: Numeric(width, d) for k, width in dims.items()})
        self.game_blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_game_layers))
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.policy_head = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, 1))
        self.value_head = nn.Sequential(nn.Dropout(cfg.value_dropout), nn.Linear(d, d),
                                        nn.SiLU(), nn.Linear(d, 1))
        if cfg.macro_skip_hidden > 0:
            h = cfg.macro_skip_hidden
            self.macro_value_head = nn.Sequential(
                nn.LayerNorm(128), nn.Linear(128, h), nn.SiLU(),
                nn.Dropout(cfg.value_dropout), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
            self.macro_res_scale = nn.Parameter(torch.tensor(1.0))
        else:
            self.macro_value_head = None
            self.macro_res_scale = None
        self.card_id_delta = (nn.Embedding(cfg.card_id_vocab, d, padding_idx=0)
                              if cfg.card_id_vocab > 0 else None)
        rope(self, cfg, cfg.max_seq_len)
        self.invalidate_card_cache()
        self._init_weights()
        self.q_head = None
        if cfg.q_head:
            self.q_head = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, 1))
            nn.init.normal_(self.q_head[-1].weight, std=0.01)
            nn.init.zeros_(self.q_head[-1].bias)

    @property
    def tok_emb(self):
        return self.reader.tok_emb

    @torch.no_grad()
    def _init_weights(self):
        self.card_scale.fill_(0.04)
        reader = [*self.reader.reader_blocks, self.reader]
        depth = {layer: len(group) for group in (reader, self.game_blocks)
                 for block in group for layer in (block.out, block.down)}
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                std = 0.02 / math.sqrt(2*depth[layer]) if layer in depth else 0.02
                if layer in (self.src_card_proj, self.tgt_card_proj):
                    std = 1.0 / math.sqrt(self.config.d_model)
                nn.init.normal_(layer.weight, std=std)
                if getattr(layer, "bias", None) is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, Numeric):
                layer.scale.fill_(0.04)
        self.tok_emb.weight[0].zero_()
        if self.card_id_delta is not None:
            self.card_id_delta.weight.zero_()

    def encode_card_bpe(self, card_bpe_ids, card_bpe_mask):
        return self.reader(card_bpe_ids, card_bpe_mask)

    def invalidate_card_cache(self):
        self._card_scaled = self._src_scaled = self._tgt_scaled = self._ptr_cache = None
        self._card_cache = self._card_cache_sig = self._summary = None
        self._freeze_reader_cache = False

    def train(self, mode=True):
        if mode and self._freeze_reader_cache:
            assert all(not p.requires_grad for p in self.reader.parameters())
            res = super().train(True)
            self.reader.eval()
            return res
        if mode:
            self.invalidate_card_cache()
        return super().train(mode)

    def _apply(self, *args, **kwargs):
        self.invalidate_card_cache()
        return super()._apply(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        self.invalidate_card_cache()
        return super().load_state_dict(*args, **kwargs)

    @torch.no_grad()
    def build_card_cache(self, tokenizer, batch_size=256, allow_train=False):
        if allow_train:
            assert all(not p.requires_grad for p in self.reader.parameters())
            self.reader.eval()
        else:
            assert not self.training
        cat = catalog(tokenizer)
        if self.card_id_delta is not None:
            assert self.card_id_delta.num_embeddings >= cat.size+1, "Card ID vocabulary is smaller than the catalog"
        w = self.tok_emb.weight
        table = w.new_zeros(cat.size+1, *self.reader.card_queries.shape)
        for i in range(1, len(table), batch_size):
            ids, mask = cat.bpe(range(i, min(i+batch_size, len(table))))
            table[i:i+batch_size] = self.encode_card_bpe(ids.to(w.device), mask.to(w.device))
        self.invalidate_card_cache()
        self._card_cache = table
        self._summary = table.mean(1)
        self._card_cache_sig = (id(tokenizer), cat.size, w.device, w.dtype)
        self._freeze_reader_cache = allow_train
        if not allow_train:
            scale = self.card_scale.to(self._summary.dtype)
            eff_summary = self._summary
            if self.card_id_delta is not None:
                eff_summary = eff_summary + self.card_id_delta.weight[:len(eff_summary)].to(eff_summary.dtype)
                eff_summary[0].zero_()
            self._card_scaled = eff_summary * scale
            self._src_scaled = self.src_card_proj(eff_summary) * scale
            self._tgt_scaled = self.tgt_card_proj(eff_summary) * scale
            self._src_scaled[0].zero_()
            self._tgt_scaled[0].zero_()
            self._ptr_cache = {}
            for kind in self.kinds:
                codes = getattr(self, kind + "_codes")
                for prefix in ("", "src_", "tgt_"):
                    proj = getattr(self, prefix + kind + "_proj")
                    tbl = proj(codes).to(self._summary.dtype).clone()
                    tbl[0].zero_()
                    self._ptr_cache[kind, prefix] = tbl

    @property
    def advantage_head(self):
        return self.policy_head

    @staticmethod
    def q_values(adv, value_logit):
        return (value_logit.sigmoid().unsqueeze(-1) + adv).clamp(0.0, 1.0)

    def _compute_value(self, h, batch):
        base = self.value_head(gather(h, batch["value_pos"][:, None])).flatten()
        if self.macro_value_head is None:
            return base
        dense = batch["dense"]
        assert dense.shape == (h.size(0), 128)
        macro = self.macro_value_head(dense.to(h.dtype)).flatten()
        return macro + self.macro_res_scale.to(h.dtype) * base

    def forward(self, batch, return_q: bool = False, value_only: bool = False):
        if return_q and self.q_head is None:
            raise ValueError("return_q=True requires q_head=True")
        cached = ((not self.training or self._freeze_reader_cache) and self._card_cache is not None
                  and "card_bpe_ids" not in batch and "card_short_ids" not in batch)
        static = cached and not self.training and self._ptr_cache is not None
        if cached:
            table, summary = self._card_cache, self._summary
            if not static and self.card_id_delta is not None:
                summary = summary + self.card_id_delta.weight[:len(summary)].to(summary.dtype)
                # Direct weight slicing bypasses Embedding's padding_idx handling.
                summary[0].zero_()
        else:
            if self.card_id_delta is not None:
                raise ValueError("card_id_delta requires cached global card IDs; uncached batches use local IDs")
            if "card_short_ids" in batch:
                short = self.reader._forward_chunk(batch["card_short_ids"], batch["card_short_mask"])
                long = self.reader._forward_chunk(batch["card_long_ids"], batch["card_long_mask"])
                sem = short.new_empty(short.size(0) + long.size(0), *short.shape[1:])
                sem[batch["card_short_idx"]] = short
                sem[batch["card_long_idx"]] = long
            else:
                sem = self.encode_card_bpe(batch["card_bpe_ids"], batch["card_bpe_mask"])
            table = F.pad(sem, (0, 0, 0, 0, 1, 0))
            summary = table.mean(1)
        x = self.tok_emb(batch["token_ids"])
        if x.is_cuda and torch.is_autocast_enabled():
            dtype = torch.get_autocast_dtype("cuda")
            x, table, summary = x.to(dtype), table.to(dtype), summary.to(dtype)
        length = x.size(1)
        gid = batch["card_gid"]
        scale = self.card_scale.to(x.dtype)
        # Gather frozen rows before introducing the trainable scale.
        def lookup(tbl, index):
            return (tbl if tbl.dtype == x.dtype else tbl.to(x.dtype))[index]

        card = lookup(self._card_scaled, gid) if static else summary[gid] * scale
        if self.config.n_card_tokens > 1:
            slots = batch["card_slot"].clamp_min(0)
            semantic = table[gid, slots] * scale + self.card_slot_emb(slots).to(x.dtype)
            card = torch.where((batch["card_slot"] >= 0).unsqueeze(-1), semantic, card)
        if static:
            x = x + card + lookup(self._src_scaled, batch["src_gid"])
            x = x + lookup(self._tgt_scaled, batch["tgt_gid"])
        else:
            x = x + card + self.src_card_proj(summary[batch["src_gid"]]) * scale
            x = x + self.tgt_card_proj(summary[batch["tgt_gid"]]) * scale
        for kind in self.kinds:
            codes = getattr(self, kind + "_codes")
            ids = self.pointers(batch, kind, len(codes))
            for prefix, index in zip(("", "src_", "tgt_"), ids):
                if static:
                    x = x + lookup(self._ptr_cache[kind, prefix], index)
                    continue
                proj = getattr(self, prefix + kind + "_proj")
                x = x + F.embedding(index, proj(codes).to(x.dtype), padding_idx=0)
        flat = x.flatten(0, 1)
        for k, proj in self.numeric.items():
            flat.index_add_(0, batch[k + "_idx"], proj(batch[k].to(x.dtype)).to(x.dtype))
        mask = batch.get("mask")
        if mask is not None:
            mask = mask[:, None, None, :]
        for block in self.game_blocks:
            x = block(x, self.cos[:length], self.sin[:length], mask)
        h = self.norm(x)
        if value_only and not return_q:
            return None, self._compute_value(h, batch)
        features = torch.cat([gather(h, batch[k]) for k in
                              ("action_pos", "action_src_pos", "action_tgt_pos")], -1)
        scores = self.policy_head(features).squeeze(-1)
        if self.config.dueling_advantage:
            scores = torch.tanh(scores)
        value = self._compute_value(h, batch)
        invalid = batch["action_pos"] < 0
        scores = scores.masked_fill(invalid, -torch.inf)
        if not return_q:
            return scores, value
        q = value.detach().unsqueeze(-1) + self.q_head(features).squeeze(-1)
        return scores, value, q.masked_fill(invalid, -torch.inf)
