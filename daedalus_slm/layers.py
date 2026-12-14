"""Building blocks shared by the architectures, and the base class every model extends."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Rescale each token's vector to a steady size, then apply a learned gain."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, positions, n_dims=None, neox=False, base=10000.0):
    """Rotary position embedding: rotate pairs of numbers by an angle that grows with position.

    Only the first n_dims numbers of each head are rotated (all by default). llama.cpp has two
    pairings and fixes one per architecture: "normal" rotates neighbours (0,1), (2,3), ...;
    "neox" rotates each number with the one half a rotation away, (0, d/2), (1, d/2+1), ...
    """
    d = n_dims or x.shape[-1]
    rot, rest = x[..., :d], x[..., d:]
    freqs = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device) / d))
    angles = positions[:, None] * freqs[None, :]          # (T, d/2)
    cos, sin = angles.cos(), angles.sin()
    if neox:
        x1, x2 = rot[..., : d // 2], rot[..., d // 2:]
        rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    else:
        x1, x2 = rot[..., 0::2], rot[..., 1::2]
        rot = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([rot, rest], dim=-1)


def causal_attention(q, k, v, scale=None, window=None):
    """Each query mixes the values of keys at its own or earlier positions.

    q: (B, heads, T, head_dim); k, v: (B, kv_heads, T, head_dim). When there are fewer key/value
    heads than query heads (grouped-query attention), each one serves a group of query heads.
    window limits each query to the last `window` positions, itself included.
    """
    T = q.shape[2]
    if k.shape[1] != q.shape[1]:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        v = v.repeat_interleave(q.shape[1] // v.shape[1], dim=1)
    scores = q @ k.transpose(-2, -1) * (scale or 1 / math.sqrt(q.shape[-1]))
    i = torch.arange(T, device=q.device)
    hidden = i[None, :] > i[:, None]                      # no looking ahead
    if window:
        hidden |= i[None, :] <= i[:, None] - window       # nor too far back
    scores = scores.masked_fill(hidden, float("-inf"))
    return scores.softmax(dim=-1) @ v


class SwiGLU(nn.Module):
    """Expand, gate, shrink. Each token is processed on its own."""

    def __init__(self, dim, hidden, act=F.silu):
        super().__init__()
        self.act = act
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


class LanguageModel(nn.Module):
    """What every architecture shares: the loss and the sampling loop.

    A subclass sets self.config and implements logits(idx) -> (B, T, vocab_size) scores, where
    position t sees only tokens 0..t.
    """

    def forward(self, idx, targets=None):
        logits = self.logits(idx)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, n_tokens, temperature=0.8, top_k=None):
        for _ in range(n_tokens):
            logits = self.logits(idx[:, -self.config.context:])   # no cache: recompute every step
            logits = logits[:, -1] / temperature                  # only the last position predicts
            if top_k:
                cutoff = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            next_id = torch.multinomial(logits.softmax(-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
