"""Llama: RMSNorm before each sublayer, rotary positions, causal attention, SwiGLU feed-forward."""
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel, RMSNorm, SwiGLU, causal_attention, rope


@dataclass
class Config:
    arch: ClassVar[str] = "llama"
    vocab_size: int
    context: int = 128   # max tokens the model sees at once
    dim: int = 128       # numbers per token (Llama 3 8B: 4096)
    n_layers: int = 4    # transformer layers (Llama 3 8B: 32)
    n_heads: int = 4     # attention heads (Llama 3 8B: 32)
    ffn_dim: int = 384   # feed-forward width (Llama 3 8B: 14336)


class Attention(nn.Module):
    """Each token builds a query, compares it with earlier tokens' keys, and mixes their values."""

    def __init__(self, c):
        super().__init__()
        self.n_heads = c.n_heads
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.k = nn.Linear(c.dim, c.dim, bias=False)
        self.v = nn.Linear(c.dim, c.dim, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (proj(x).view(B, T, self.n_heads, -1).transpose(1, 2) for proj in (self.q, self.k, self.v))
        pos = torch.arange(T, device=x.device)
        y = causal_attention(rope(q, pos), rope(k, pos), v)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    """One transformer layer. Each half adds its result to the input (the residual)."""

    def __init__(self, c):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(c.dim), Attention(c)
        self.ffn_norm, self.ffn = RMSNorm(c.dim), SwiGLU(c.dim, c.ffn_dim)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Model(LanguageModel):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)          # token id -> vector
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.dim)
        self.output = nn.Linear(c.dim, c.vocab_size, bias=False)  # vector -> score per token

    def logits(self, idx):
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x)
        return self.output(self.norm(x))


TOP = {"embed.weight": "token_embd.weight", "norm.weight": "output_norm.weight", "output.weight": "output.weight"}
PER_LAYER = {
    "attn_norm.weight": "attn_norm.weight",
    "attn.q.weight": "attn_q.weight",
    "attn.k.weight": "attn_k.weight",
    "attn.v.weight": "attn_v.weight",
    "attn.out.weight": "attn_output.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn.gate.weight": "ffn_gate.weight",
    "ffn.up.weight": "ffn_up.weight",
    "ffn.down.weight": "ffn_down.weight",
}


def write_gguf(model, w):
    # No reordering is needed: rope() rotates neighbouring pairs, as llama.cpp's "llama" does.
    c = model.config
    w.add_feed_forward_length(c.ffn_dim)
    w.add_head_count(c.n_heads)
    w.add_head_count_kv(c.n_heads)
    w.add_rope_dimension_count(c.dim // c.n_heads)
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(model.norm.eps)
    for name, array in gguf_tensors(model, TOP, PER_LAYER):
        w.add_tensor(name, array)
