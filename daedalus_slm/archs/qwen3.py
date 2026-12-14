"""Qwen 3: Llama plus QK-norm, grouped-query attention and tied embeddings.

QK-norm: each head's query and key are RMS-normalized before RoPE, which keeps attention
scores in a steady range as training goes on. Grouped-query attention: fewer key/value heads
than query heads, so the KV cache is smaller. RoPE uses the "neox" pairing (llama.cpp fixes it
per architecture), and the output layer reuses the embedding matrix.
"""
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel, RMSNorm, SwiGLU, causal_attention, rope


@dataclass
class Config:
    arch: ClassVar[str] = "qwen3"
    vocab_size: int
    context: int = 128
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2   # each key/value head serves n_heads / n_kv_heads query heads
    head_dim: int = 32
    ffn_dim: int = 384
    eps: float = 1e-6


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q = nn.Linear(c.dim, c.n_heads * c.head_dim, bias=False)
        self.k = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim, c.eps), RMSNorm(c.head_dim, c.eps)
        self.out = nn.Linear(c.n_heads * c.head_dim, c.dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        c = self.c
        q = self.q_norm(self.q(x).view(B, T, c.n_heads, c.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k(x).view(B, T, c.n_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        y = causal_attention(rope(q, pos, neox=True), rope(k, pos, neox=True), v)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(c.dim, c.eps), Attention(c)
        self.ffn_norm, self.ffn = RMSNorm(c.dim, c.eps), SwiGLU(c.dim, c.ffn_dim)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class Model(LanguageModel):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.dim, c.eps)
        nn.init.normal_(self.embed.weight, std=0.02)   # tied output: keep untrained scores small

    def logits(self, idx):
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x)
        return F.linear(self.norm(x), self.embed.weight)


TOP = {"embed.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}
PER_LAYER = {
    "attn_norm.weight": "attn_norm.weight",
    "attn.q.weight": "attn_q.weight",
    "attn.k.weight": "attn_k.weight",
    "attn.v.weight": "attn_v.weight",
    "attn.q_norm.weight": "attn_q_norm.weight",
    "attn.k_norm.weight": "attn_k_norm.weight",
    "attn.out.weight": "attn_output.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn.gate.weight": "ffn_gate.weight",
    "ffn.up.weight": "ffn_up.weight",
    "ffn.down.weight": "ffn_down.weight",
}


def write_attention_metadata(c, w):
    w.add_head_count(c.n_heads)
    w.add_head_count_kv(c.n_kv_heads)
    w.add_key_length(c.head_dim)
    w.add_value_length(c.head_dim)
    w.add_rope_dimension_count(c.head_dim)
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(c.eps)


def write_gguf(model, w):
    # No output tensor: llama.cpp falls back to token_embd, which is the tie.
    c = model.config
    w.add_feed_forward_length(c.ffn_dim)
    write_attention_metadata(c, w)
    for name, array in gguf_tensors(model, TOP, PER_LAYER):
        w.add_tensor(name, array)
