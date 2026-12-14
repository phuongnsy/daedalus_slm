"""Check that llama.cpp runs each exported model as PyTorch does.  Run: pixi run test-export

Tests every architecture with a trained out/<arch>.pt: an untrained model's top scores are
nearly tied, so small float differences between the two runtimes would flip greedy choices."""

import ast
import os
import subprocess
import sys
import tempfile

import torch

from daedalus_slm.archs import ARCHS
from daedalus_slm.checkpoint import load, path
from daedalus_slm.export import export

PROMPT = "ROMEO:"
device = "cuda" if torch.cuda.is_available() else "cpu"


def run(*args):
    return subprocess.run(args, capture_output=True, encoding="utf-8", check=True).stdout


def check(arch, tmp):
    model, tokenizer = load(path(arch), device)
    gguf_path = os.path.join(tmp, f"{arch}.gguf")
    export(model, tokenizer, gguf_path)

    # 1. Tokenizer: the same ids for text with a newline, spaces and punctuation.
    text = "ROMEO:\nWhat, ho! Juliet?"
    ids = ast.literal_eval(
        run("llama-tokenize", "-m", gguf_path, "-p", text, "--ids", "--log-disable").strip().splitlines()[-1]
    )
    assert ids == tokenizer.encode(text), ids

    # 2. Greedy decoding (always take the top score) writes the same text, up to the full context.
    n = model.config.context - len(PROMPT)
    got = run("llama-simple", "-m", gguf_path, "-n", str(n), "-ngl", "99", PROMPT).removesuffix(
        "\n"
    )  # it ends with a newline
    idx = torch.tensor([tokenizer.encode(PROMPT)], device=device)
    want = tokenizer.decode(model.generate(idx, n, top_k=1)[0].tolist())
    assert got == want, f"{arch}: llama.cpp:\n{got}\n\nPyTorch:\n{want}"
    return n


trained = [a for a in ARCHS if os.path.exists(path(a))]
untrained = [a for a in ARCHS if a not in trained]
if not trained:
    sys.exit("no trained models in out/: run ARCH=all pixi run train")

failed = []
with tempfile.TemporaryDirectory() as tmp:
    for arch in trained:
        try:
            n = check(arch, tmp)
            print(f"{arch}: llama.cpp matches PyTorch: same token ids, same {n} greedy tokens")
        except (AssertionError, subprocess.CalledProcessError) as e:
            detail = e.stderr[-2000:] if isinstance(e, subprocess.CalledProcessError) else e
            print(f"{arch}: FAILED\n{detail}")
            failed.append(arch)

if untrained:
    print(f"not tested, no checkpoint: {', '.join(untrained)}")
if failed:
    sys.exit(f"failed: {', '.join(failed)}")
