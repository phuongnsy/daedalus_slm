"""Qwen3.5: a hybrid of Gated DeltaNet layers and gated full-attention layers.

Three of every four layers (`interval`) are Gated DeltaNet, a linear-attention layer that keeps
a fixed-size state per head instead of a growing KV cache. For each token it decays the state,
then applies the delta rule: it reads what the state holds for the key k, and moves that
toward the value v at a learned rate beta:
    S = exp(g) * S
    S = S + beta * k (v - S^T k)^T
    o = S^T q / sqrt(head_dim)
The fourth layer is full attention, so the model can still look up exact earlier tokens. Its
output is multiplied by a learned per-channel sigmoid gate, and RoPE rotates only the first
`rope_dims` numbers of each head. Every layer is followed by a SwiGLU feed-forward.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel, RMSNorm, SwiGLU, causal_attention, rope


@dataclass
class Config:
    arch: ClassVar[str] = "qwen35"
    vocab_size: int
    context: int = 128
    dim: int = 128
    n_layers: int = 4
    interval: int = 4  # every 4th layer is full attention, the rest Gated DeltaNet
    ffn_dim: int = 384
    # full attention
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 32
    rope_dims: int = 8  # Qwen3.5 rotates a quarter of each head
    # Gated DeltaNet
    k_heads: int = 2  # query/key heads; each serves v_heads / k_heads value heads
    v_heads: int = 4
    state_dim: int = 32  # key and value size per head (llama.cpp needs them equal)
    conv_kernel: int = 4
    eps: float = 1e-6

    def is_linear(self, i):
        return (i + 1) % self.interval != 0


class GatedAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q = nn.Linear(c.dim, c.n_heads * c.head_dim * 2, bias=False)  # per head: [query | gate]
        self.k = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.dim, c.n_kv_heads * c.head_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim, c.eps), RMSNorm(c.head_dim, c.eps)
        self.out = nn.Linear(c.n_heads * c.head_dim, c.dim, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        c = self.c
        q, gate = self.q(x).view(B, T, c.n_heads, 2 * c.head_dim).split(c.head_dim, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k(x).view(B, T, c.n_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        q, k = rope(q, pos, n_dims=c.rope_dims, neox=True), rope(k, pos, n_dims=c.rope_dims, neox=True)
        y = causal_attention(q, k, v).transpose(1, 2)  # (B, T, heads, head_dim)
        return self.out((y * torch.sigmoid(gate)).reshape(B, T, -1))


class GatedDeltaNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        key_dim, value_dim = c.k_heads * c.state_dim, c.v_heads * c.state_dim
        self.conv_dim = 2 * key_dim + value_dim
        self.qkv = nn.Linear(c.dim, self.conv_dim, bias=False)
        self.z = nn.Linear(c.dim, value_dim, bias=False)  # output gate
        self.beta = nn.Linear(c.dim, c.v_heads, bias=False)  # learning rate
        self.alpha = nn.Linear(c.dim, c.v_heads, bias=False)  # decay
        self.conv = nn.Conv1d(
            self.conv_dim, self.conv_dim, c.conv_kernel, groups=self.conv_dim, padding=c.conv_kernel - 1, bias=False
        )
        dt = torch.exp(torch.rand(c.v_heads) * (np.log(0.1) - np.log(0.001)) + np.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(c.v_heads).uniform_(1, 16)))
        self.norm = nn.Parameter(torch.ones(c.state_dim))
        self.out_proj = nn.Linear(value_dim, c.dim, bias=False)

    def forward(self, x):
        c = self.c
        B, T, _ = x.shape
        Hk, Hv, D = c.k_heads, c.v_heads, c.state_dim
        qkv = F.silu(self.conv(self.qkv(x).transpose(1, 2))[..., :T].transpose(1, 2))  # causal conv
        q, k, v = qkv.split([Hk * D, Hk * D, Hv * D], dim=-1)
        # Each value head h reads query/key head h % k_heads (tiled, as llama.cpp does).
        # L2-normalize q and k per head, as llama.cpp does: x / sqrt(sum(x^2) + eps).
        l2 = lambda t: t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + c.eps)
        q, k = (l2(t.view(B, T, Hk, D)).repeat(1, 1, Hv // Hk, 1) for t in (q, k))
        v = v.view(B, T, Hv, D)
        beta = torch.sigmoid(self.beta(x))  # (B, T, Hv)
        g = -torch.exp(self.A_log) * F.softplus(self.alpha(x) + self.dt_bias)  # log of the decay, <= 0

        S = x.new_zeros(B, Hv, D, D)  # S[key, value]
        out = []
        for t in range(T):
            S = S * torch.exp(g[:, t])[..., None, None]
            kt, vt = k[:, t], v[:, t]
            delta = (vt - (S * kt[..., None]).sum(-2)) * beta[:, t, :, None]  # v - S^T k, scaled
            S = S + kt[..., None] * delta[..., None, :]
            out.append((S * q[:, t, ..., None]).sum(-2) / D**0.5)
        y = torch.stack(out, dim=1)  # (B, T, Hv, D)

        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + c.eps) * self.norm  # RMSNorm per head
        y = y * F.silu(self.z(x).view(B, T, Hv, D))
        return self.out_proj(y.reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        self.linear = c.is_linear(i)
        self.attn_norm = RMSNorm(c.dim, c.eps)
        self.mixer = GatedDeltaNet(c) if self.linear else GatedAttention(c)
        self.ffn_norm, self.ffn = RMSNorm(c.dim, c.eps), SwiGLU(c.dim, c.ffn_dim)

    def forward(self, x):
        x = x + self.mixer(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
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
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x)
        return F.linear(self.norm(x), self.embed.weight)


TOP = {"embed.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}
PER_LAYER = {
    "attn_norm.weight": "attn_norm.weight",
    "ffn_norm.weight": "post_attention_norm.weight",
    "ffn.gate.weight": "ffn_gate.weight",
    "ffn.up.weight": "ffn_up.weight",
    "ffn.down.weight": "ffn_down.weight",
    # full-attention layers
    "mixer.q.weight": "attn_q.weight",
    "mixer.k.weight": "attn_k.weight",
    "mixer.v.weight": "attn_v.weight",
    "mixer.q_norm.weight": "attn_q_norm.weight",
    "mixer.k_norm.weight": "attn_k_norm.weight",
    "mixer.out.weight": "attn_output.weight",
    # Gated DeltaNet layers
    "mixer.qkv.weight": "attn_qkv.weight",
    "mixer.z.weight": "attn_gate.weight",
    "mixer.beta.weight": "ssm_beta.weight",
    "mixer.alpha.weight": "ssm_alpha.weight",
    "mixer.conv.weight": "ssm_conv1d.weight",
    "mixer.dt_bias": "ssm_dt.bias",
    "mixer.A_log": "ssm_a",
    "mixer.norm": "ssm_norm.weight",
    "mixer.out_proj.weight": "ssm_out.weight",
}


def write_gguf(model, w):
    # Hugging Face's Qwen3.5 stores most norm weights as (weight - 1) and its converter adds the
    # 1 back; this model multiplies by the weight directly, as llama.cpp does, so they go as is.
    # No output tensor: llama.cpp falls back to token_embd, which is the tie.
    c = model.config
    w.add_feed_forward_length(c.ffn_dim)
    w.add_head_count(c.n_heads)
    w.add_head_count_kv(c.n_kv_heads)
    w.add_key_length(c.head_dim)
    w.add_value_length(c.head_dim)
    w.add_rope_dimension_count(c.rope_dims)
    # Qwen3.5's RoPE has sections for images (time, height, width); text gives all three the
    # same position, which reduces it to plain "neox" RoPE. llama.cpp requires the key.
    w.add_rope_dimension_sections([11, 11, 10, 0])
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(c.eps)
    w.add_full_attention_interval(c.interval)
    w.add_ssm_conv_kernel(c.conv_kernel)
    w.add_ssm_state_size(c.state_dim)
    w.add_ssm_group_count(c.k_heads)
    w.add_ssm_time_step_rank(c.v_heads)
    w.add_ssm_inner_size(c.v_heads * c.state_dim)
    for name, a in gguf_tensors(model, TOP, PER_LAYER):
        if name.endswith(".ssm_a"):
            a = -np.exp(a)  # llama.cpp stores A itself, not log(-A)
        elif name.endswith("ssm_conv1d.weight"):
            a = a.reshape(a.shape[0], c.conv_kernel)  # (channels, 1, kernel) -> (channels, kernel)
        w.add_tensor(name, a)
