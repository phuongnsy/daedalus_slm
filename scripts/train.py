"""Train models on data/input.txt with a character-level tokenizer.

ARCH picks the architectures: one name, a comma-separated list, or "all" (default "llama").
STEPS sets the number of training steps (default 3000). Each model is saved to out/<arch>.pt.
"""

import os

import torch

from daedalus_slm.archs import ARCHS
from daedalus_slm.checkpoint import path, save
from daedalus_slm.tokenizer import CharTokenizer

STEPS = int(os.environ.get("STEPS", 3000))
BATCH = 32
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data, context):
    """Random chunks of text; the target is the same chunk shifted one token right."""
    i = torch.randint(len(data) - context - 1, (BATCH,))
    x = torch.stack([data[j : j + context] for j in i])
    y = torch.stack([data[j + 1 : j + context + 1] for j in i])
    return x, y


@torch.no_grad()
def val_loss(model, data):
    model.eval()
    loss = sum(model(*get_batch(data, model.config.context))[1].item() for _ in range(20)) / 20
    model.train()
    return loss


def train(arch, tokenizer, train_data, val_data):
    torch.manual_seed(0)
    model = arch.Model(arch.Config(vocab_size=len(tokenizer.tokens))).to(device)
    print(
        f"{arch.Config.arch}: {sum(p.numel() for p in model.parameters()):,} parameters, "
        f"{len(tokenizer.tokens)} tokens in vocabulary, on {device}"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(STEPS + 1):
        _, loss = model(*get_batch(train_data, model.config.context))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 250 == 0:
            print(f"step {step:5d}  train loss {loss.item():.3f}  val loss {val_loss(model, val_data):.3f}")
    return model


names = os.environ.get("ARCH", "llama")
names = list(ARCHS) if names == "all" else names.split(",")
unknown = [n for n in names if n not in ARCHS]
if unknown:
    raise SystemExit(f"unknown ARCH {', '.join(unknown)}; choose from {', '.join(ARCHS)} or all")

text = open("data/input.txt", encoding="utf-8").read()
tokenizer = CharTokenizer.from_text(text)
data = torch.tensor(tokenizer.encode(text), device=device)
split = int(0.9 * len(data))

os.makedirs("out", exist_ok=True)
for name in names:
    model = train(ARCHS[name], tokenizer, data[:split], data[split:])
    save(model, tokenizer, path(name))
    print(f"saved {path(name)}")
