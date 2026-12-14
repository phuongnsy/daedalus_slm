"""GPT-2: the design Llama improved on.

Differences from Llama: LayerNorm (with a bias) instead of RMSNorm, learned position vectors
added to the input instead of rotary positions, a GELU feed-forward instead of SwiGLU, bias
terms on every linear layer, and an output layer that reuses the embedding matrix (tied).
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel, causal_attention


@dataclass
class Config:
    arch: ClassVar[str] = "gpt2"
    vocab_size: int
    context: int = 128
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: int = 512  # GPT-2 uses 4 x dim
    eps: float = 1e-5


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_heads = c.n_heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim)  # query, key and value in one matrix
        self.out = nn.Linear(c.dim, c.dim)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in self.qkv(x).split(C, dim=-1))
        y = causal_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(B, T, C))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm, self.attn = nn.LayerNorm(c.dim, eps=c.eps), Attention(c)
        self.ffn_norm = nn.LayerNorm(c.dim, eps=c.eps)
        self.up, self.down = nn.Linear(c.dim, c.ffn_dim), nn.Linear(c.ffn_dim, c.dim)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.down(F.gelu(self.up(self.ffn_norm(x)), approximate="tanh"))
        return x


class Model(LanguageModel):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        self.pos_embed = nn.Embedding(c.context, c.dim)  # one learned vector per position
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = nn.LayerNorm(c.dim, eps=c.eps)
        # Tied output: small embeddings keep the untrained scores near zero, as GPT-2 does.
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.02)

    def logits(self, idx):
        x = self.embed(idx) + self.pos_embed(torch.arange(idx.shape[1], device=idx.device))
        for layer in self.layers:
            x = layer(x)
        return F.linear(self.norm(x), self.embed.weight)


TOP = {
    "embed.weight": "token_embd.weight",
    "pos_embed.weight": "position_embd.weight",
    "norm.weight": "output_norm.weight",
    "norm.bias": "output_norm.bias",
}
PER_LAYER = {
    f"{ours}.{kind}": f"{theirs}.{kind}"
    for ours, theirs in [
        ("attn_norm", "attn_norm"),
        ("attn.qkv", "attn_qkv"),
        ("attn.out", "attn_output"),
        ("ffn_norm", "ffn_norm"),
        ("up", "ffn_up"),
        ("down", "ffn_down"),
    ]
    for kind in ("weight", "bias")
}


def write_gguf(model, w):
    # No output tensor: llama.cpp falls back to token_embd, which is the tie.
    c = model.config
    w.add_feed_forward_length(c.ffn_dim)
    w.add_head_count(c.n_heads)
    w.add_layer_norm_eps(c.eps)
    for name, array in gguf_tensors(model, TOP, PER_LAYER):
        w.add_tensor(name, array)
