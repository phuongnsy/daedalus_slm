"""The checkpoint format: scripts/train.py writes it, the other scripts and tests read it."""

import hashlib

import torch

from .archs import ARCHS
from .tokenizer import CharTokenizer


def path(arch):
    return f"out/{arch}.pt"


def data_id(tokenizer, *parts):
    """A short fingerprint of the text a model trains on: its vocabulary and every token id.

    Two texts with the same characters get different ids, so a page can tell a checkpoint
    trained on this text from one trained on another with the same alphabet.
    """
    h = hashlib.sha256("".join(tokenizer.tokens).encode())
    for ids in parts:
        h.update(ids.cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def save(model, tokenizer, file, data=None):
    """Save the architecture name, the config, the weights, the vocabulary and data_id()."""
    c = model.config
    ckpt = {"arch": c.arch, "config": vars(c), "model": model.state_dict(), "chars": tokenizer.tokens, "data": data}
    torch.save(ckpt, file)


def load(file, device="cpu"):
    """Load a checkpoint written by save(). Returns the model in eval mode and its tokenizer."""
    ckpt = torch.load(file, map_location=device)
    arch = ARCHS[ckpt["arch"]]
    model = arch.Model(arch.Config(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), CharTokenizer(ckpt["chars"])
