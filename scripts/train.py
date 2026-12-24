"""Train models on a text file with a character-level tokenizer.

ARCH picks the architectures: one name, a comma-separated list, or "all" (default "llama").
STEPS sets the number of training steps (default 3000). DATA is the text (default data/input.txt).
Each model is saved to out/<arch>.pt.
"""

import os

import torch

from daedalus_slm.archs import ARCHS
from daedalus_slm.checkpoint import data_id, path, save
from daedalus_slm.tokenizer import CharTokenizer

STEPS = int(os.environ.get("STEPS", 3000))
DATA = os.environ.get("DATA", "data/input.txt")
SPLIT = 0.9  # the first 90% trains; the last 10% is never trained on and measures validation loss
BATCH = 32
device = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(data, context, gen):
    """Random chunks of text; the target is the same chunk shifted one token right.

    gen is the run's own generator, so nothing else drawing random numbers in the same process
    (the web UI's requests) changes which chunks training reads.
    """
    i = torch.randint(len(data) - context - 1, (BATCH,), generator=gen)
    x = torch.stack([data[j : j + context] for j in i])
    y = torch.stack([data[j + 1 : j + context + 1] for j in i])
    return x, y


@torch.no_grad()
def val_loss(model, data, gen):
    model.eval()
    loss = sum(model(*get_batch(data, model.config.context, gen))[1].item() for _ in range(20)) / 20
    model.train()
    return loss


def new_model(arch, tokenizer):
    """The model as training starts it: weights from seed 0."""
    torch.manual_seed(0)
    return arch.Model(arch.Config(vocab_size=len(tokenizer.tokens))).to(device)


def train(arch, tokenizer, train_data, val_data, steps=STEPS):
    model = new_model(arch, tokenizer)
    gen = torch.Generator().manual_seed(0)
    print(
        f"{arch.Config.arch}: {sum(p.numel() for p in model.parameters()):,} parameters, "
        f"{len(tokenizer.tokens)} tokens in vocabulary, on {device}"
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(steps + 1):
        _, loss = model(*get_batch(train_data, model.config.context, gen))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 250 == 0:
            print(f"step {step:5d}  train loss {loss.item():.3f}  val loss {val_loss(model, val_data, gen):.3f}")
    return model


def load_data(file=DATA):
    """The tokenizer, and the text as ids split into training and validation parts.

    The split is one cut, not random chunks: training reads random overlapping windows, so
    validation text mixed in among them would share characters with what the model trained on.
    """
    return split_text(open(file, encoding="utf-8").read())


def split_text(text):
    """load_data() for a text already read."""
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), device=device)
    split = int(SPLIT * len(data))
    return tokenizer, data[:split], data[split:]


def main():
    names = os.environ.get("ARCH", "llama")
    names = list(ARCHS) if names == "all" else names.split(",")
    unknown = [n for n in names if n not in ARCHS]
    if unknown:
        raise SystemExit(f"unknown ARCH {', '.join(unknown)}; choose from {', '.join(ARCHS)} or all")

    tokenizer, train_data, val_data = load_data()
    os.makedirs("out", exist_ok=True)
    for name in names:
        model = train(ARCHS[name], tokenizer, train_data, val_data)
        save(model, tokenizer, path(name), data_id(tokenizer, train_data, val_data))
        print(f"saved {path(name)}")


if __name__ == "__main__":
    main()
