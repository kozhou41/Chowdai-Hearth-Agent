"""Fused BF16 inference kernels for the frozen single-card-token V622 model."""
from types import MethodType
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl



from v62.model_v2 import gather


@triton.jit
def _add(a, b):
    return (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _input_kernel(OUT, TOK, CARD, SRC, TGT, ENT, SENT, TENT,
                  W0, W1, W2, W3, W4, W5, W6, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(W0 + tl.load(TOK+row)*D + col, mask, 0)
    x = _add(x, tl.load(W1 + tl.load(CARD+row)*D + col, mask, 0))
    x = _add(x, tl.load(W2 + tl.load(SRC+row)*D + col, mask, 0))
    x = _add(x, tl.load(W3 + tl.load(TGT+row)*D + col, mask, 0))
    x = _add(x, tl.load(W4 + tl.load(ENT+row).to(tl.int32)*D + col, mask, 0))
    x = _add(x, tl.load(W5 + tl.load(SENT+row).to(tl.int32)*D + col, mask, 0))
    x = _add(x, tl.load(W6 + tl.load(TENT+row).to(tl.int32)*D + col, mask, 0))
    tl.store(OUT + row*D + col, x, mask)


@triton.jit
def _rms_kernel(X, ADD, W, OUT, RES, SCALE, D: tl.constexpr, BLOCK: tl.constexpr,
                EPS: tl.constexpr, HAS_ADD: tl.constexpr, HAS_SCALE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    ix = row*D + col
    mask = col < D
    x = tl.load(X+ix, mask, 0)
    if HAS_ADD:
        x = _add(x, tl.load(ADD+ix, mask, 0))
        tl.store(RES+ix, x, mask)
    xf = x.to(tl.float32)
    square = (xf*xf).to(tl.bfloat16).to(tl.float32)
    mean = (tl.sum(square, axis=0)/D).to(tl.bfloat16).to(tl.float32)
    denom = (mean+EPS).to(tl.bfloat16).to(tl.float32)
    rms = tl.rsqrt(denom).to(tl.bfloat16).to(tl.float32)
    y = (xf*rms).to(tl.bfloat16)
    w = tl.load(W+col, mask, 0).to(tl.float32)
    y = (y.to(tl.float32)*w).to(tl.bfloat16)
    if HAS_SCALE:
        y = (y.to(tl.float32)*tl.load(SCALE).to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT+ix, y, mask)


@triton.jit
def _rope_kernel(QKV, COS, SIN, QK, B, L, H: tl.constexpr, HD: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    half: tl.constexpr = HD//2
    n = B*L*H*half
    mask = idx < n
    col = idx % half
    head = (idx//half) % H
    pos = (idx//(half*H)) % L
    row = idx//(half*H*L)
    base = (row*L+pos)*3*H*HD + head*HD + col
    c = tl.load(COS+pos*half+col, mask, 0).to(tl.float32)
    s = tl.load(SIN+pos*half+col, mask, 0).to(tl.float32)
    dest = ((row*H+head)*L+pos)*HD + col
    for i in tl.static_range(2):
        a = tl.load(QKV+base+i*H*HD, mask, 0).to(tl.float32)
        b = tl.load(QKV+base+i*H*HD+half, mask, 0).to(tl.float32)
        ac = (a*c).to(tl.bfloat16).to(tl.float32)
        bs = (b*s).to(tl.bfloat16).to(tl.float32)
        bc = (b*c).to(tl.bfloat16).to(tl.float32)
        ass = (a*s).to(tl.bfloat16).to(tl.float32)
        tl.store(QK+i*B*H*L*HD+dest, ac-bs, mask)
        tl.store(QK+i*B*H*L*HD+dest+half, bc+ass, mask)


@triton.jit
def _swiglu_kernel(X, Y, N, F: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    p = (i//F)*2*F+i%F
    g = tl.load(X+p, i<N, 0).to(tl.float32)
    h = tl.load(X+p+F, i<N, 0).to(tl.float32)
    s = (g/(1.+tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+i, s*h, i<N)


def rms(x, norm, *, add=None, scale=None):
    d = x.shape[-1]
    out = torch.empty_like(x)
    res = torch.empty_like(x) if add is not None else x
    _rms_kernel[(x.numel()//d,)](x, add if add is not None else x, norm.weight, out, res,
                                 scale if scale is not None else norm.weight,
                                 d, triton.next_power_of_2(d), norm.eps,
                                 add is not None, scale is not None, num_warps=4, enable_fp_fusion=False)
    return (res, out) if add is not None else out


def rope(qkv, cos, sin, heads):
    b, length, width = qkv.shape
    hd = width//(3*heads)
    qk = torch.empty((2,b,heads,length,hd), dtype=qkv.dtype, device=qkv.device)
    n = b*length*heads*hd//2
    _rope_kernel[(triton.cdiv(n, 256),)](qkv, cos, sin, qk, b, length, heads, hd, 256,
                                        num_warps=4, enable_fp_fusion=False)
    return qk[0], qk[1]


def swiglu(up):
    f = up.shape[-1]//2
    y = torch.empty((*up.shape[:-1], f), dtype=up.dtype, device=up.device)
    n = y.numel()
    _swiglu_kernel[(triton.cdiv(n, 256),)](up, y, n, f, 256, num_warps=4, enable_fp_fusion=False)
    return y


def block_forward(block, x, cos, sin, mask):
    b, length, d = x.shape
    qkv = block.qkv(rms(x, block.norm1))
    q, k = rope(qkv, cos, sin, block.heads)
    v = qkv.view(b,length,3,block.heads,-1)[:,:,2].transpose(1,2)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x, normed = rms(x, block.norm2, add=block.out(y.transpose(1, 2).reshape(b,length,d)))
    return x + block.down(swiglu(block.up(normed)))


def fused_forward(model, batch, return_q=False, value_only=False):
    if return_q or model.training or not model._ptr_cache or "card_bpe_ids" in batch:
        return model._eval2x_reference_forward(batch, return_q=return_q, value_only=value_only)
    b, length = batch["token_ids"].shape
    d = model.config.d_model
    x = torch.empty((b,length,d), dtype=torch.bfloat16, device=model.tok_emb.weight.device)
    _input_kernel[(b*length,)](x, batch["token_ids"], batch["card_gid"], batch["src_gid"], batch["tgt_gid"],
                              batch["ent_id"], batch["src_ent_id"], batch["tgt_ent_id"],
                              model.tok_emb.weight, model._card_scaled, model._src_scaled, model._tgt_scaled,
                              model._ptr_cache["ent", ""], model._ptr_cache["ent", "src_"],
                              model._ptr_cache["ent", "tgt_"], d, triton.next_power_of_2(d), num_warps=4)
    flat = x.flatten(0, 1)
    for name, proj in model.numeric.items():
        if len(batch[name]):
            y = proj.proj[0](batch[name].to(x.dtype))
            y = rms(y, proj.proj[1], scale=proj.scale)
            flat.index_add_(0, batch[name+"_idx"], y)
    mask = batch.get("mask")
    if mask is not None:
        mask = mask[:, None, None, :]
    for block in model.game_blocks:
        x = block_forward(block, x, model.cos[:length], model.sin[:length], mask)
    h = rms(x, model.norm)
    values = model._compute_value(h, batch)
    if value_only:
        return None, values
    features = torch.cat([gather(h, batch[k]) for k in
                          ("action_pos", "action_src_pos", "action_tgt_pos")], -1)
    scores = model.policy_head(features).squeeze(-1)
    if model.config.dueling_advantage:
        scores = torch.tanh(scores)
    return scores.masked_fill(batch["action_pos"] < 0, -torch.inf), values


def enable(model):
    model._eval2x_reference_forward = model.forward
    model.forward = MethodType(fused_forward, model)
