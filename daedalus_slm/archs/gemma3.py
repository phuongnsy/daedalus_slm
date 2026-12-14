"""Gemma 3: local and global attention layers, extra norms, a GELU-gated feed-forward.

Differences from Qwen 3, which it otherwise resembles (QK-norm, grouped-query attention, tied
embeddings, "neox" RoPE):
- Sliding-window layers: most layers attend only to the last `window` tokens, which caps their
  KV cache; every `pattern`-th layer is global and sees the whole context. Local layers use a
  lower RoPE base (shorter wavelengths), global layers a higher one.
- A norm after each sublayer as well as before it ("sandwich" norms).
- GeGLU feed-forward: GELU instead of SiLU on the gate.
- The input embedding is multiplied by sqrt(dim).
"""

import math
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel, RMSNorm, SwiGLU, causal_attention, rope


@dataclass
class Config:
    arch: ClassVar[str] = "gemma3"
    vocab_size: int
    context: int = 128
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 32
    ffn_dim: int = 384
    window: int = 32  # tokens a local layer sees, itself included
    pattern: int = 2  # every 2nd layer is global (Gemma 3 itself uses 6)
    local_rope_base: float = 10000.0
    global_rope_base: float = 1000000.0
    eps: float = 1e-6

    def is_local(self, i):
        return (i + 1) % self.pattern != 0


class Attention(nn.Module):
    def __init__(self, c, local):
        super().__init__()
        self.c, self.local = c, local
        self.q = nn.Linear(c.dim, c.n_heads * c.head_dim, bias=False)
        self.k = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim, c.eps), RMSNorm(c.head_dim, c.eps)
        self.out = nn.Linear(c.n_heads * c.head_dim, c.dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        c = self.c
        base = c.local_rope_base if self.local else c.global_rope_base
        pos = torch.arange(T, device=x.device)
        q = self.q_norm(self.q(x).view(B, T, c.n_heads, c.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k(x).view(B, T, c.n_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        q, k = rope(q, pos, neox=True, base=base), rope(k, pos, neox=True, base=base)
        y = causal_attention(q, k, v, window=c.window if self.local else None)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.attn_norm, self.attn, self.attn_post_norm = (
            RMSNorm(c.dim, c.eps),
            Attention(c, c.is_local(i)),
            RMSNorm(c.dim, c.eps),
        )
        gelu = lambda t: F.gelu(t, approximate="tanh")
        self.ffn_norm, self.ffn, self.ffn_post_norm = (
            RMSNorm(c.dim, c.eps),
            SwiGLU(c.dim, c.ffn_dim, act=gelu),
            RMSNorm(c.dim, c.eps),
        )

    def forward(self, x):
        x = x + self.attn_post_norm(self.attn(self.attn_norm(x)))
        x = x + self.ffn_post_norm(self.ffn(self.ffn_norm(x)))
        return x


class Model(LanguageModel):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.n_layers))
        self.norm = RMSNorm(c.dim, c.eps)
        nn.init.normal_(self.embed.weight, std=0.02)  # tied output: keep untrained scores small

    def logits(self, idx):
        x = self.embed(idx) * math.sqrt(self.config.dim)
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
    "attn_post_norm.weight": "post_attention_norm.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn.gate.weight": "ffn_gate.weight",
    "ffn.up.weight": "ffn_up.weight",
    "ffn.down.weight": "ffn_down.weight",
    "ffn_post_norm.weight": "post_ffw_norm.weight",
}


def write_gguf(model, w):
    # Norm weights are stored as they are: Hugging Face's Gemma stores (weight - 1) and its
    # converter adds the 1 back, but this model multiplies by the weight directly, as llama.cpp does.
    # No output tensor: llama.cpp falls back to token_embd, which is the tie.
    c = model.config
    w.add_feed_forward_length(c.ffn_dim)
    w.add_head_count(c.n_heads)
    w.add_head_count_kv(c.n_kv_heads)
    w.add_key_length(c.head_dim)
    w.add_value_length(c.head_dim)
    w.add_layer_norm_rms_eps(c.eps)
    w.add_sliding_window(c.window)
    w.add_sliding_window_pattern([c.is_local(i) for i in range(c.n_layers)])
    w.add_rope_freq_base(c.global_rope_base)
    w.add_rope_freq_base_swa(c.local_rope_base)
    for name, array in gguf_tensors(model, TOP, PER_LAYER):
        w.add_tensor(name, array)
