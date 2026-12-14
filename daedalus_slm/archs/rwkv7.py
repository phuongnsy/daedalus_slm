"""RWKV-7: an RNN that trains like a transformer. No attention, constant memory per token.

Each layer has two halves, both of which mix the current token with the previous one ("token
shift") through learned per-channel interpolations:
- Time mix: a state S (head_size x head_size per head) is updated at every token t:
      S_t = S_{t-1} diag(w_t) + v_t k_t^T + (S_{t-1} a_t) b_t^T
  w_t decays each key channel, v_t k_t^T writes the token, and the last term is a delta-rule
  correction with a = -kk and b = kk * iclr: it removes what S already holds along the key
  direction kk before writing, at a learned in-context learning rate. The output reads S_t r_t.
- Channel mix: a feed-forward with squared ReLU.
Small low-rank (LoRA) projections make the decay, learning rate, value mix and output gate
depend on the token. Layers after the first mix their values with the first layer's.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel


@dataclass
class Config:
    arch: ClassVar[str] = "rwkv7"
    vocab_size: int
    context: int = 128
    dim: int = 128
    n_layers: int = 4
    head_size: int = 64  # llama.cpp's CUDA kernel takes 64 or 128
    ffn_dim: int = 512
    lora_rank: int = 32  # rank of the decay, learning-rate, value-mix and gate projections
    eps: float = 1e-5


def shift(x):
    """The previous token's vector at each position; zeros before the first token."""
    return F.pad(x, (0, 0, 1, -1))


def lora(c, bias_init=0.0, zero_up=True):
    """x -> up(down(x)), the shape of llama.cpp's *1/*2 tensor pairs."""
    down, up = nn.Linear(c.dim, c.lora_rank, bias=False), nn.Linear(c.lora_rank, c.dim, bias=False)
    nn.init.normal_(down.weight, std=0.1)
    if zero_up:
        nn.init.zeros_(up.weight)  # start from the constant (*0) term alone
    return down, up, nn.Parameter(torch.full((c.dim,), bias_init))


class TimeMix(nn.Module):
    def __init__(self, c, first):
        super().__init__()
        self.c, self.first = c, first
        self.lerp = nn.Parameter(torch.full((6, c.dim), 0.5))  # r, w, k, v, a, g
        self.receptance = nn.Linear(c.dim, c.dim, bias=False)
        self.key = nn.Linear(c.dim, c.dim, bias=False)
        self.value = nn.Linear(c.dim, c.dim, bias=False)
        self.output = nn.Linear(c.dim, c.dim, bias=False)
        self.w1, self.w2, self.w0 = lora(c)
        self.w0.data = torch.linspace(-6, 2, c.dim)  # decays from ~1 to ~0.5
        self.a1, self.a2, self.a0 = lora(c)
        if not first:
            self.v1, self.v2, self.v0 = lora(c)
        self.g1, self.g2 = nn.Linear(c.dim, c.lora_rank, bias=False), nn.Linear(c.lora_rank, c.dim, bias=False)
        self.k_k = nn.Parameter(torch.full((c.dim,), 0.85))
        self.k_a = nn.Parameter(torch.ones(c.dim))
        self.r_k = nn.Parameter(torch.zeros(c.dim // c.head_size, c.head_size))
        self.ln_x = nn.LayerNorm(c.dim)

    def forward(self, x, v_first):
        c = self.c
        B, T, C = x.shape
        H, N = C // c.head_size, c.head_size
        xr, xw, xk, xv, xa, xg = (x + (shift(x) - x) * m for m in self.lerp)

        r = self.receptance(xr)
        w = torch.exp(-0.606531 * torch.sigmoid(self.w0 + self.w2(torch.tanh(self.w1(xw)))))  # 0.606531 = e^-0.5
        k = self.key(xk)
        v = self.value(xv)
        if self.first:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + self.v2(self.v1(xv)))
        g = self.g2(torch.sigmoid(self.g1(xg)))
        a = torch.sigmoid(self.a0 + self.a2(self.a1(xa)))  # in-context learning rate

        kk = F.normalize((k * self.k_k).view(B, T, H, N), dim=-1, eps=1e-12)
        k = k * (1 + (a - 1) * self.k_a)

        heads = lambda t: t.view(B, T, H, N)
        r, w, k, v, a = map(heads, (r, w, k, v, a))
        neg_kk, kk_a = -kk, kk * a
        S = x.new_zeros(B, H, N, N)  # S[i, j]: value i, key j
        out = []
        for t in range(T):
            sa = S @ neg_kk[:, t, :, :, None]  # (B, H, N, 1)
            S = S * w[:, t, :, None, :] + v[:, t, :, :, None] * k[:, t, :, None, :] + sa * kk_a[:, t, :, None, :]
            out.append((S @ r[:, t, :, :, None]).squeeze(-1))
        y = torch.stack(out, dim=1)  # (B, T, H, N)

        y = F.layer_norm(y, (N,), eps=64e-5).reshape(B, T, C)  # norm per head, then scale
        y = y * self.ln_x.weight + self.ln_x.bias
        bonus = (r * k * self.r_k).sum(-1, keepdim=True) * v  # direct path for this token
        y = y + bonus.reshape(B, T, C)
        return self.output(y * g), v_first


class ChannelMix(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lerp_k = nn.Parameter(torch.full((c.dim,), 0.5))
        self.key = nn.Linear(c.dim, c.ffn_dim, bias=False)
        self.value = nn.Linear(c.ffn_dim, c.dim, bias=False)

    def forward(self, x):
        xk = x + (shift(x) - x) * self.lerp_k
        return self.value(torch.relu(self.key(xk)) ** 2)


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.attn_norm, self.time_mix = nn.LayerNorm(c.dim, eps=c.eps), TimeMix(c, first=i == 0)
        self.ffn_norm, self.channel_mix = nn.LayerNorm(c.dim, eps=c.eps), ChannelMix(c)

    def forward(self, x, v_first):
        y, v_first = self.time_mix(self.attn_norm(x), v_first)
        x = x + y
        x = x + self.channel_mix(self.ffn_norm(x))
        return x, v_first


class Model(LanguageModel):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        self.embed_norm = nn.LayerNorm(c.dim, eps=c.eps)
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.n_layers))
        self.norm = nn.LayerNorm(c.dim, eps=c.eps)
        self.output = nn.Linear(c.dim, c.vocab_size, bias=False)

    def logits(self, idx):
        x = self.embed_norm(self.embed(idx))
        v_first = None
        for layer in self.layers:
            x, v_first = layer(x, v_first)
        return self.output(self.norm(x))


TOP = {
    "embed.weight": "token_embd.weight",
    "embed_norm.weight": "token_embd_norm.weight",
    "embed_norm.bias": "token_embd_norm.bias",
    "norm.weight": "output_norm.weight",
    "norm.bias": "output_norm.bias",
    "output.weight": "output.weight",
}
PER_LAYER = {
    "attn_norm.weight": "attn_norm.weight",
    "attn_norm.bias": "attn_norm.bias",
    "ffn_norm.weight": "attn_norm_2.weight",
    "ffn_norm.bias": "attn_norm_2.bias",
    "time_mix.lerp": "time_mix_lerp_fused.weight",
    "time_mix.receptance.weight": "time_mix_receptance.weight",
    "time_mix.key.weight": "time_mix_key.weight",
    "time_mix.value.weight": "time_mix_value.weight",
    "time_mix.output.weight": "time_mix_output.weight",
    "time_mix.k_k": "time_mix_k_k.weight",
    "time_mix.k_a": "time_mix_k_a.weight",
    "time_mix.r_k": "time_mix_r_k.weight",
    "time_mix.ln_x.weight": "time_mix_ln.weight",
    "time_mix.ln_x.bias": "time_mix_ln.bias",
    "channel_mix.lerp_k": "channel_mix_lerp_k.weight",
    "channel_mix.key.weight": "channel_mix_key.weight",
    "channel_mix.value.weight": "channel_mix_value.weight",
    **{
        f"time_mix.{p}{n}{'' if n == '0' else '.weight'}": f"time_mix_{p}{n}.weight"
        for p in "wavg"
        for n in ("0", "1", "2")
    },
}


def write_gguf(model, w):
    c = model.config
    w.add_feed_forward_length(c.ffn_dim)
    w.add_head_count(0)  # unused, but llama.cpp reads it
    w.add_layer_norm_eps(c.eps)
    w.add_wkv_head_size(c.head_size)
    for add in (w.add_decay_lora_rank, w.add_iclr_lora_rank, w.add_value_residual_mix_lora_rank, w.add_gate_lora_rank):
        add(c.lora_rank)
    w.add_token_shift_count(2)
    for name, a in gguf_tensors(model, TOP, {k: v for k, v in PER_LAYER.items() if k != "time_mix.g0"}):
        if name.endswith("time_mix_lerp_fused.weight"):
            a = a.reshape(6, 1, 1, c.dim)
        elif name.endswith("time_mix_r_k.weight"):
            a = a.reshape(-1)
        w.add_tensor(name, a)
        # llama.cpp requires value-mix tensors on the first layer too, though it never uses
        # them; its converter copies the learning-rate (a) tensors, and so does this.
        if name.startswith("blk.0.time_mix_a"):
            w.add_tensor(name.replace("time_mix_a", "time_mix_v"), np.copy(a))
