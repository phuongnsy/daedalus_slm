"""Quick checks that every architecture is wired correctly.  Run: pixi run test"""

import math

import torch

from daedalus_slm.archs import ARCHS

V, T = 50, 16

for name, arch in ARCHS.items():
    torch.manual_seed(0)
    model = arch.Model(arch.Config(vocab_size=V, context=T)).eval()
    x = torch.randint(V, (2, T))

    # 1. Shapes: one score per vocabulary entry, at every position.
    logits, _ = model(x)
    assert logits.shape == (2, T, V), name

    # 2. Causality: changing a later token must not change earlier predictions.
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % V
    logits2, _ = model(x2)
    assert torch.allclose(logits[:, :10], logits2[:, :10], atol=1e-5), f"{name} looks ahead"
    assert not torch.allclose(logits[:, 10:], logits2[:, 10:]), f"{name}: later positions should change"

    # 3. An untrained model is guessing, so its loss is close to ln(vocab_size).
    _, loss = model(x, x)
    assert abs(loss.item() - math.log(V)) < 0.5, (name, loss.item())

    # 4. Generation adds the requested number of tokens, also past the context.
    assert model.generate(x[:1, :4], n_tokens=T).shape == (1, 4 + T), name

    print(f"{name}: ok")

print("all tests passed")
