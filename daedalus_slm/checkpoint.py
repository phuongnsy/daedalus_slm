"""The checkpoint format: scripts/train.py writes it, the other scripts and tests read it."""

import torch

from .archs import ARCHS
from .tokenizer import CharTokenizer


def path(arch):
    return f"out/{arch}.pt"


def save(model, tokenizer, file):
    """Save the architecture name, the config, the weights and the tokenizer's vocabulary."""
    c = model.config
    torch.save({"arch": c.arch, "config": vars(c), "model": model.state_dict(), "chars": tokenizer.tokens}, file)


def load(file, device="cpu"):
    """Load a checkpoint written by save(). Returns the model in eval mode and its tokenizer."""
    ckpt = torch.load(file, map_location=device)
    arch = ARCHS[ckpt["arch"]]
    model = arch.Model(arch.Config(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), CharTokenizer(ckpt["chars"])
