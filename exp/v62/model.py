import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .encoder import DIMS


@dataclass
class V62Config:
    version: str = "v6.2.1"
    vocab_size: int = 4096
    d_model: int = 384
    n_layers: int = 12
    n_heads: int = 6
    ffn_dim: int = 1024
    max_seq_len: int = 4096
    max_refs: int = 192
    max_entities: int = 128
    rope_theta: float = 10000.0
    permute_pointers: bool = True
    ptr_dim: int = 64
    value_dropout: float = 0.2


class Numeric(nn.Module):
    def __init__(self, width, d):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(width, d), nn.RMSNorm(d, eps=1e-6))
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        return self.proj(x) * self.scale


def rotate(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.n_heads
        self.norm1 = nn.RMSNorm(d, eps=1e-6)
        self.norm2 = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2*cfg.ffn_dim, bias=False)
        self.down = nn.Linear(cfg.ffn_dim, d, bias=False)

    def forward(self, x, cos, sin, mask):
        b, length, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, length, 3, self.heads, -1).transpose(1, 3).unbind(2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        y = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v,
                                           attn_mask=mask)
        x = x + self.out(y.transpose(1, 2).reshape(b, length, d))
        gate, h = self.up(self.norm2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * h)


def gather(h, pos):
    rows = torch.arange(h.size(0), device=h.device)[:, None]
    return h[rows, pos.clamp_min(0)] * (pos >= 0).unsqueeze(-1)


class V62RawPolicyModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or V62Config()
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        if cfg.version == "v6.2.1":
            width = cfg.ptr_dim
            for kind, size, seed in (("ref", cfg.max_refs, 20261215), ("ent", cfg.max_entities, 20261216)):
                rows = torch.randn(size - 1, width, generator=torch.Generator().manual_seed(seed))
                self.register_buffer(kind + "_codes", F.pad(F.normalize(rows, dim=-1), (0, 0, 1, 0)))
            self.ref_proj = nn.Linear(width, d, bias=False)
            self.ent_proj = nn.Linear(width, d, bias=False)
        elif cfg.version == "v6.2.0":
            width = d
            self.ref_emb = nn.Embedding(cfg.max_refs, d, padding_idx=0)
            self.ent_emb = nn.Embedding(cfg.max_entities, d, padding_idx=0)
        else:
            raise ValueError(f"Unsupported model version: {cfg.version}")
        self.src_ref_proj = nn.Linear(width, d, bias=False)
        self.tgt_ref_proj = nn.Linear(width, d, bias=False)
        self.src_ent_proj = nn.Linear(width, d, bias=False)
        self.tgt_ent_proj = nn.Linear(width, d, bias=False)
        self.numeric = nn.ModuleDict({k: Numeric(width, d) for k, width in DIMS.items()})
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.policy_head = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, 1))
        layers = [nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1)]
        if cfg.version == "v6.2.1":
            layers.insert(0, nn.Dropout(cfg.value_dropout))
        self.value_head = nn.Sequential(*layers)
        if cfg.version == "v6.2.1":
            self._init_weights()
        hd = d // cfg.n_heads
        assert d % cfg.n_heads == 0 and hd % 2 == 0
        angles = torch.outer(torch.arange(cfg.max_seq_len), cfg.rope_theta ** (-torch.arange(0, hd, 2)/hd))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    @torch.no_grad()
    def _init_weights(self):
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.tok_emb.weight[0].zero_()
        residual = {layer for block in self.blocks for layer in (block.out, block.down)}
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                std = 0.02 / math.sqrt(2 * self.config.n_layers) if layer in residual else 0.02
                nn.init.normal_(layer.weight, std=std)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, Numeric):
                layer.scale.fill_(0.04)

    def pointers(self, batch, kind, size):
        ids = [batch[p + kind + "_id"].long() for p in ("", "src_", "tgt_")]
        if self.training and self.config.permute_pointers:
            scores = torch.rand(ids[0].size(0), size, device=ids[0].device)
            scores[:, 0] = -1
            perm = scores.argsort(1)
            ids = [perm.gather(1, i) for i in ids]
        return ids

    def forward(self, batch):
        x = self.tok_emb(batch["token_ids"])
        length = x.size(1)
        for kind, src, tgt in (("ref", self.src_ref_proj, self.tgt_ref_proj),
                               ("ent", self.src_ent_proj, self.tgt_ent_proj)):
            if self.config.version == "v6.2.1":
                codes = getattr(self, kind + "_codes")
                table = getattr(self, kind + "_proj")(codes)
            else:
                table = codes = getattr(self, kind + "_emb").weight
            direct, s, t = self.pointers(batch, kind, len(codes))
            # Project the small shared tables once, before looking up repeated IDs.
            x = x + F.embedding(direct, table, padding_idx=0) + F.embedding(s, src(codes), padding_idx=0)
            x = x + F.embedding(t, tgt(codes), padding_idx=0)
        flat = x.flatten(0, 1)
        for k, proj in self.numeric.items():
            flat.index_add_(0, batch[k + "_idx"], proj(batch[k].to(x.dtype)).to(x.dtype))
        mask = batch.get("mask")
        if mask is not None:
            mask = mask[:, None, None, :]
        for block in self.blocks:
            x = block(x, self.cos[:length], self.sin[:length], mask)
        h = self.norm(x)
        features = torch.cat([gather(h, batch[k]) for k in
                              ("action_pos", "action_src_pos", "action_tgt_pos")], -1)
        logits = self.policy_head(features).squeeze(-1)
        value = self.value_head(gather(h, batch["value_pos"][:, None])).flatten()
        return logits.masked_fill(batch["action_pos"] < 0, -torch.inf), value
