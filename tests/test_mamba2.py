"""Check Mamba-2's parallel training form equals its token-by-token recurrence.  Run: pixi run test

Training computes the scan as one masked matrix product; llama.cpp runs the recurrence. They
must agree, or the exported model would generate different text."""

import torch
import torch.nn.functional as F

from daedalus_slm.archs import mamba2

torch.manual_seed(0)
c = mamba2.Config(vocab_size=50)
mixer = mamba2.Mixer(c).double()
u = torch.randn(2, 20, c.dim, dtype=torch.double)
B, T, _ = u.shape
H, P, N, G = mixer.n_heads, c.head_dim, c.d_state, c.n_groups

# The recurrence, written out from the update rule in mamba2.py's docstring.
z, xBC, dt = mixer.inp(u).split([c.inner_dim, c.inner_dim + 2 * G * N, H], dim=-1)
xBC = F.silu(mixer.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2))
x, Bm, Cm = xBC.split([c.inner_dim, G * N, G * N], dim=-1)
dt = F.softplus(dt + mixer.dt_bias)
A = -torch.exp(mixer.A_log)
S = torch.zeros(B, H, P, N, dtype=torch.double)
ys = []
for t in range(T):
    xt = x[:, t].view(B, H, P)
    Bt = Bm[:, t].view(B, G, N).repeat_interleave(H // G, 1)
    Ct = Cm[:, t].view(B, G, N).repeat_interleave(H // G, 1)
    S = torch.exp(dt[:, t] * A)[..., None, None] * S + dt[:, t][..., None, None] * xt[..., None] * Bt[:, :, None, :]
    ys.append((S @ Ct[..., None]).squeeze(-1) + mixer.D[:, None] * xt)
y = (torch.stack(ys, 1).reshape(B, T, -1) * F.silu(z)).view(B, T, G, -1)
y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + c.eps)
want = mixer.out(y.reshape(B, T, -1) * mixer.norm)

assert torch.allclose(mixer(u), want, atol=1e-12), (mixer(u) - want).abs().max()
print("mamba2: parallel form matches the recurrence")
