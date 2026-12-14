"""Mamba-2: a state-space model. No attention: each layer carries a fixed-size state forward.

Per head, the state S (head_dim x d_state) is updated at every token t:
    S_t = exp(dt_t * A) * S_{t-1} + dt_t * x_t B_t^T       (decay the old state, write the new token)
    y_t = S_t C_t + D * x_t                                (read the state)
dt_t (how much this token counts), B_t (where to write) and C_t (what to read) depend on the
token, which is what makes the model selective. Memory per token is constant, unlike attention's
growing KV cache. A short causal convolution before the scan mixes each token with its last few
neighbours, and a gate z decides how much of the output passes.

Training unrolls the recurrence into one matrix product (the "state-space duality" form):
y_t = sum_{s<=t} exp(A * (dt_{s+1} + ... + dt_t)) * dt_s * (C_t . B_s) * x_s + D * x_t,
which is attention with a decay mask instead of a softmax.
"""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gguf_names import gguf_tensors
from ..layers import LanguageModel, RMSNorm


@dataclass
class Config:
    arch: ClassVar[str] = "mamba2"
    vocab_size: int
    context: int = 128
    dim: int = 128
    n_layers: int = 4
    inner_dim: int = 256  # 2 x dim, split into heads
    head_dim: int = 64
    d_state: int = 128  # numbers each head's state holds per channel
    n_groups: int = 1  # heads in a group share B and C
    conv_kernel: int = 4
    eps: float = 1e-5


class Mixer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.n_heads = c.inner_dim // c.head_dim
        conv_dim = c.inner_dim + 2 * c.n_groups * c.d_state  # x, B and C are convolved
        self.inp = nn.Linear(c.dim, c.inner_dim + conv_dim + self.n_heads, bias=False)  # z, xBC, dt
        self.conv = nn.Conv1d(conv_dim, conv_dim, c.conv_kernel, groups=conv_dim, padding=c.conv_kernel - 1)
        # dt starts between 0.001 and 0.1, A between -1 and -16, as in the Mamba-2 reference code.
        dt = torch.exp(
            torch.rand(self.n_heads) * (torch.log(torch.tensor(0.1)) - torch.log(torch.tensor(0.001)))
            + torch.log(torch.tensor(0.001))
        )
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        self.norm = nn.Parameter(torch.ones(c.inner_dim))
        self.out = nn.Linear(c.inner_dim, c.dim, bias=False)

    def forward(self, u):
        c, H, P, N, G = self.c, self.n_heads, self.c.head_dim, self.c.d_state, self.c.n_groups
        B_, T, _ = u.shape
        z, xBC, dt = self.inp(u).split([c.inner_dim, c.inner_dim + 2 * G * N, H], dim=-1)
        xBC = F.silu(self.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2))  # causal: drop the look-ahead
        x, Bm, Cm = xBC.split([c.inner_dim, G * N, G * N], dim=-1)

        x = x.view(B_, T, H, P)
        Bm = Bm.view(B_, T, G, N).repeat_interleave(H // G, dim=2)  # (B, T, H, N)
        Cm = Cm.view(B_, T, G, N).repeat_interleave(H // G, dim=2)
        dt = F.softplus(dt + self.dt_bias)  # (B, T, H)
        A = -torch.exp(self.A_log)

        # decay[t, s] = exp(A * sum of dt over s+1..t) for s <= t, else 0.
        cum = torch.cumsum(dt * A, dim=1).transpose(1, 2)  # (B, H, T)
        diff = cum[..., :, None] - cum[..., None, :]
        causal = torch.ones(T, T, dtype=torch.bool, device=u.device).tril()
        decay = torch.exp(diff.masked_fill(~causal, float("-inf")))
        scores = torch.einsum("bthn,bshn->bhts", Cm, Bm) * decay  # (B, H, T, T)
        y = torch.einsum("bhts,bshp->bthp", scores, x * dt[..., None])
        y = y + self.D[:, None] * x

        # Gated RMSNorm, per group: normalize y * silu(z), then scale.
        y = (y.reshape(B_, T, -1) * F.silu(z)).view(B_, T, G, -1)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + c.eps)
        return self.out(y.reshape(B_, T, -1) * self.norm)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm, self.mixer = RMSNorm(c.dim, c.eps), Mixer(c)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class Model(LanguageModel):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.dim, c.eps)
        nn.init.normal_(self.embed.weight, std=0.02)  # tied output: keep untrained scores small

    def logits(self, idx):
        x = self.embed(idx)
        for layer in self.layers:
            x = layer(x)
        return F.linear(self.norm(x), self.embed.weight)


TOP = {"embed.weight": "token_embd.weight", "norm.weight": "output_norm.weight"}
PER_LAYER = {
    "norm.weight": "attn_norm.weight",
    "mixer.inp.weight": "ssm_in.weight",
    "mixer.conv.weight": "ssm_conv1d.weight",
    "mixer.conv.bias": "ssm_conv1d.bias",
    "mixer.dt_bias": "ssm_dt.bias",
    "mixer.A_log": "ssm_a",
    "mixer.D": "ssm_d",
    "mixer.norm": "ssm_norm.weight",
    "mixer.out.weight": "ssm_out.weight",
}


def write_gguf(model, w):
    # No output tensor: llama.cpp falls back to token_embd, which is the tie.
    c = model.config
    n_heads = c.inner_dim // c.head_dim
    w.add_feed_forward_length(0)  # unused, but llama.cpp reads it
    w.add_head_count(0)
    w.add_ssm_conv_kernel(c.conv_kernel)
    w.add_ssm_inner_size(c.inner_dim)
    w.add_ssm_state_size(c.d_state)
    w.add_ssm_time_step_rank(n_heads)
    w.add_ssm_group_count(c.n_groups)
    w.add_layer_norm_rms_eps(c.eps)
    for name, a in gguf_tensors(model, TOP, PER_LAYER):
        kind = name.split(".")[2] if name.startswith("blk.") else ""
        if kind == "ssm_a":
            a = -np.exp(a).reshape(n_heads, 1)  # llama.cpp stores A itself, not log(-A)
        elif kind == "ssm_d":
            a = a.reshape(n_heads, 1)
        elif kind == "ssm_conv1d" and name.endswith("weight"):
            a = a.reshape(a.shape[0], c.conv_kernel)  # (channels, 1, kernel) -> (channels, kernel)
        elif kind == "ssm_norm":
            a = a.reshape(c.n_groups, -1)
        w.add_tensor(name, a)
