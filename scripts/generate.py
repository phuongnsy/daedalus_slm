"""Generate text from a trained model.  Usage: [ARCH=llama] pixi run generate "ROMEO:" [temperature]"""

import os
import sys

import torch

from daedalus_slm.checkpoint import load, path

device = "cuda" if torch.cuda.is_available() else "cpu"
model, tokenizer = load(path(os.environ.get("ARCH", "llama")), device)

prompt = sys.argv[1] if len(sys.argv) > 1 else "\n"
temperature = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8

try:
    ids = tokenizer.encode(prompt)
except ValueError as e:
    sys.exit(f"prompt has {e}")
idx = torch.tensor([ids], device=device)
out = model.generate(idx, n_tokens=500, temperature=temperature, top_k=20)
print(tokenizer.decode(out[0].tolist()))
