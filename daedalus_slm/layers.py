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
    angles = positions[:, None] * freqs[None, :]  # (T, d/2)
    cos, sin = angles.cos(), angles.sin()
    if neox:
        x1, x2 = rot[..., : d // 2], rot[..., d // 2 :]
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
    hidden = i[None, :] > i[:, None]  # no looking ahead
    if window:
        hidden |= i[None, :] <= i[:, None] - window  # nor too far back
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


def delta_rule_loop(r, w, k, v, a, b):
    """The state update RWKV-7 and Gated DeltaNet share, one token at a time.

    Per head, a state S (value x key) is updated at each token t and read with r_t:
        S_t = S_{t-1} (diag(w_t) + a_t b_t^T) + v_t k_t^T
        o_t = S_t r_t
    w_t decays each key channel; v_t k_t^T writes the token; the a_t b_t^T term reads what S
    holds along a_t and writes it back along b_t, which with a = -b removes an old association
    before the new one is written (the delta rule).
    All inputs are (B, T, heads, N), and so is the output. delta_rule computes the same thing
    faster; this version is the reference it's tested against.
    """
    B, T, H, N = k.shape
    S = k.new_zeros(B, H, v.shape[-1], N)
    out = []
    for t in range(T):
        Sa = S @ a[:, t, :, :, None]  # (B, H, value, 1): what S holds along a_t
        S = S * w[:, t, :, None, :] + Sa * b[:, t, :, None, :] + v[:, t, :, :, None] * k[:, t, :, None, :]
        out.append((S @ r[:, t, :, :, None]).squeeze(-1))
    return torch.stack(out, dim=1)


def delta_rule(r, w, k, v, a, b, chunk=16):
    """delta_rule_loop computed a chunk of tokens at a time.

    The loop launches a few tiny GPU operations per token, so the GPU mostly waits. Here the
    sequence is cut into chunks; inside a chunk every token's contribution is computed at once
    with matrix products, and only the state passed from chunk to chunk is a loop.

    Write x_t = S_{t-1} a_t. Then S_t = S_{t-1} diag(w_t) + x_t b_t^T + v_t k_t^T, which only
    decays and adds rank-1 writes, so S at any step in a chunk is S_0 decayed plus every earlier
    write decayed. x_t itself depends on the earlier x_s, a lower-triangular linear system that
    triangular_solve handles for the whole chunk at once.
    """
    B, T, H, N = k.shape
    L, pad = chunk, -T % chunk
    if pad:  # pad with tokens that write nothing and don't decay; their outputs are dropped
        r, k, v, a, b = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (r, k, v, a, b))
        w = F.pad(w, (0, 0, 0, 0, 0, pad), value=1.0)
    n = (T + pad) // L
    # (B, H, chunks, L, N): positions inside a chunk on the second-to-last dimension
    r, w, k, v, a, b = (t.reshape(B, n, L, H, -1).permute(0, 3, 1, 2, 4) for t in (r, w, k, v, a, b))

    # Decay between steps as exp(difference of cumulative log decays), so it stays in range.
    cum = torch.log(w).cumsum(-2)  # log of w_1 ... w_t
    before = cum - torch.log(w)  # log of w_1 ... w_{t-1}
    i = torch.arange(L, device=k.device)
    # decay[t, s, j]: how much a write at step s has decayed in key channel j by step t
    to_prev = (before[..., :, None, :] - cum[..., None, :, :]).masked_fill(
        (i[None, :] >= i[:, None])[..., None], -torch.inf
    )
    to_now = (cum[..., :, None, :] - cum[..., None, :, :]).masked_fill((i[None, :] > i[:, None])[..., None], -torch.inf)
    to_prev, to_now = to_prev.exp(), to_now.exp()

    def pairs(x, y, decay):  # [t, s] = sum_j x_t[j] y_s[j] decay[t, s, j]
        return torch.einsum("...tj,...sj,...tsj->...ts", x, y, decay)

    # x = S_0-part + Mab x + Mak v, so x = (I - Mab)^-1 (S_0-part + Mak v).
    eye = torch.eye(L, dtype=k.dtype, device=k.device)
    inv = torch.linalg.solve_triangular(
        eye - pairs(a, b, to_prev), eye.expand(B, H, n, L, L), upper=False, unitriangular=True
    )
    x_from_S = inv @ (a * before.exp())  # x = x_from_S @ S_0^T + x_from_v
    x_from_v = inv @ (pairs(a, k, to_prev) @ v)
    read_x, read_v = pairs(r, b, to_now), pairs(r, k, to_now) @ v
    r_decayed = r * cum.exp()
    last = cum[..., -1:, :]  # decay over the whole chunk
    b_to_end, v_to_end = b * (last - cum).exp(), v.transpose(-1, -2) @ (k * (last - cum).exp())

    S = k.new_zeros(B, H, v.shape[-1], N)
    out = []
    for c in range(n):
        St = S.transpose(-1, -2)
        x = x_from_S[:, :, c] @ St + x_from_v[:, :, c]
        out.append(r_decayed[:, :, c] @ St + read_x[:, :, c] @ x + read_v[:, :, c])
        S = S * last[:, :, c].exp() + x.transpose(-1, -2) @ b_to_end[:, :, c] + v_to_end[:, :, c]
    y = torch.stack(out, dim=2)  # (B, H, chunks, L, N)
    return y.permute(0, 2, 3, 1, 4).reshape(B, n * L, H, -1)[:, :T]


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
            logits = self.logits(idx[:, -self.config.context :])  # no cache: recompute every step
            logits = logits[:, -1] / temperature  # only the last position predicts
            if top_k:
                cutoff = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            next_id = torch.multinomial(logits.softmax(-1), 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
