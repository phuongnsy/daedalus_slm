"""Qwen3-MoE: Qwen 3 with a mixture-of-experts feed-forward.

Each layer has n_experts small feed-forwards. A router scores them for each token, keeps the
top n_active, and mixes their outputs by the renormalized scores, so each token uses only a
fraction of the parameters. Training adds a load-balancing loss so the router spreads tokens
across experts instead of collapsing onto a few.
"""
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel, RMSNorm
from .qwen3 import Attention, write_attention_metadata


@dataclass
class Config:
    arch: ClassVar[str] = "qwen3moe"
    vocab_size: int
    context: int = 128
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 32
    n_experts: int = 8
    n_active: int = 2            # experts used per token
    expert_dim: int = 192        # 2 active x 192 = Llama's 384 feed-forward width per token
    balance_weight: float = 0.01
    eps: float = 1e-6


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.router = nn.Linear(c.dim, c.n_experts, bias=False)
        # One SwiGLU per expert, stored as stacked matrices: (experts, out, in).
        scale = c.dim ** -0.5
        self.gate = nn.Parameter(torch.randn(c.n_experts, c.expert_dim, c.dim) * scale)
        self.up = nn.Parameter(torch.randn(c.n_experts, c.expert_dim, c.dim) * scale)
        self.down = nn.Parameter(torch.randn(c.n_experts, c.dim, c.expert_dim) * c.expert_dim ** -0.5)
        self.balance_loss = None

    def forward(self, x):
        probs = self.router(x).softmax(-1)                          # (B, T, experts)
        top, chosen = probs.topk(self.c.n_active, dim=-1)
        weights = torch.zeros_like(probs).scatter(-1, chosen, top / top.sum(-1, keepdim=True))

        # Every expert runs on every token, then unchosen outputs get weight 0. At this size
        # that is simpler and faster than gathering each expert's tokens.
        h = F.silu(torch.einsum("btd,efd->btef", x, self.gate)) * torch.einsum("btd,efd->btef", x, self.up)
        y = torch.einsum("btef,edf->bted", h, self.down)
        out = (weights.unsqueeze(-1) * y).sum(dim=2)

        # Switch Transformer balance loss: experts x sum(share of tokens routed x mean probability).
        routed = torch.zeros_like(probs).scatter(-1, chosen, 1.0).mean(dim=(0, 1)) / self.c.n_active
        self.balance_loss = self.c.n_experts * (routed * probs.mean(dim=(0, 1))).sum()
        return out


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(c.dim, c.eps), Attention(c)
        self.ffn_norm, self.moe = RMSNorm(c.dim, c.eps), MoE(c)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        x = x + self.moe(self.ffn_norm(x))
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

    def forward(self, idx, targets=None):
        logits, loss = super().forward(idx, targets)
        if loss is not None and self.training:
            loss = loss + self.config.balance_weight * sum(l.moe.balance_loss for l in self.layers)
        return logits, loss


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
    "moe.router.weight": "ffn_gate_inp.weight",
    "moe.gate": "ffn_gate_exps.weight",
    "moe.up": "ffn_up_exps.weight",
    "moe.down": "ffn_down_exps.weight",
}


def write_gguf(model, w):
    c = model.config
    write_attention_metadata(c, w)
    w.add_expert_count(c.n_experts)
    w.add_expert_used_count(c.n_active)
    w.add_expert_feed_forward_length(c.expert_dim)
    for name, array in gguf_tensors(model, TOP, PER_LAYER):
        w.add_tensor(name, array)
