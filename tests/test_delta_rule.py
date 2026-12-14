"""Check the chunked delta rule equals the token-by-token loop.  Run: pixi run test

rwkv7 and qwen35 train with delta_rule; llama.cpp runs the loop. They must agree, outputs and
gradients, for lengths that do and don't fill the last chunk."""

import torch
import torch.nn.functional as F

from daedalus_slm.layers import delta_rule, delta_rule_loop


def rwkv7(r, k, v, raw_kk, lr, decay):
    """A decay per key channel, a = -kk, b = kk * learning rate."""
    kk = F.normalize(raw_kk, dim=-1)
    return r, torch.exp(-0.6 * decay.sigmoid()), k, v, -kk, kk * lr.sigmoid()


def qwen35(r, k, v, _, lr, decay):
    """One decay and one learning rate per head: w = gamma, a = -gamma * k, b = beta * k."""
    gamma, beta = decay[..., :1].sigmoid(), lr[..., :1].sigmoid()
    return r, gamma.expand_as(k), k, v, -gamma * k, beta * k


torch.manual_seed(0)
B, H, N = 2, 2, 16
for T in (1, 5, 16, 37, 128):
    raw = [torch.randn(B, T, H, N, dtype=torch.double, requires_grad=True) for _ in range(6)]
    for inputs in (rwkv7, qwen35):
        want, got = delta_rule_loop(*inputs(*raw)), delta_rule(*inputs(*raw))
        assert torch.allclose(got, want, atol=1e-10), (inputs.__name__, T, (got - want).abs().max())
        g = torch.randn_like(want)
        want_grads = torch.autograd.grad((want * g).sum(), raw, allow_unused=True)
        got_grads = torch.autograd.grad((got * g).sum(), raw, allow_unused=True)
        for gw, gg in zip(want_grads, got_grads, strict=True):
            assert (gw is None) == (gg is None)
            assert gw is None or torch.allclose(gg, gw, atol=1e-9), (inputs.__name__, T, (gg - gw).abs().max())
print("delta rule: chunked form matches the loop, outputs and gradients")
