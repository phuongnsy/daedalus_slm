"""Check the outputs the docs print still match what the code produces.  Run: pixi run check

Regenerates each output shown in docs/ and checks it appears on its page. When this fails,
update the page and this check together."""

import math
import re
from pathlib import Path

import torch

from daedalus_slm.archs import ARCHS, llama
from daedalus_slm.tokenizer import CharTokenizer

DOCS = Path("docs")
failures = []


def expect(page, text):
    if text not in (DOCS / page).read_text(encoding="utf-8"):
        failures.append(f"{page}: missing {text!r}")


# how-it-works.md: the tokenizer.
tok = CharTokenizer.from_text(Path("data/input.txt").read_text(encoding="utf-8"))
expect("how-it-works.md", f'{len(tok.tokens)} "{"".join(tok.tokens).encode("unicode_escape").decode()}"')
expect("how-it-works.md", str(tok.encode("ROMEO:")))

# how-it-works.md: shapes and the untrained loss.
torch.manual_seed(0)
model = llama.Model(llama.Config(vocab_size=65)).eval()
idx = torch.tensor([tok.encode("ROMEO:")])
expect("how-it-works.md", str(tuple(model.embed(idx).shape)))
logits, loss = model(idx, torch.tensor([tok.encode("OMEO:\n")]))
expect("how-it-works.md", str(tuple(logits.shape)))
expect("how-it-works.md", f"{round(loss.item(), 3)} {round(math.log(65), 3)}")


# architectures.md: floats kept while generating, per token and fixed.
def memory(name, c):
    if name in ("llama", "gpt2"):
        return 2 * c.n_layers * c.dim, 0
    if name in ("qwen3", "qwen3moe"):
        return 2 * c.n_layers * c.n_kv_heads * c.head_dim, 0
    if name == "gemma3":
        local = sum(c.is_local(i) for i in range(c.n_layers))
        kv = 2 * c.n_kv_heads * c.head_dim
        return (c.n_layers - local) * kv, local * kv * c.window
    if name == "mamba2":
        conv = (c.conv_kernel - 1) * (c.inner_dim + 2 * c.n_groups * c.d_state)
        return 0, c.n_layers * (c.inner_dim * c.d_state + conv)
    if name == "rwkv7":
        return 0, c.n_layers * (c.dim * c.head_size + 2 * c.dim)  # wkv state + two token shifts
    if name == "qwen35":
        linear = sum(c.is_linear(i) for i in range(c.n_layers))
        conv = (c.conv_kernel - 1) * (2 * c.k_heads + c.v_heads) * c.state_dim
        attn = 2 * (c.n_layers - linear) * c.n_kv_heads * c.head_dim
        return attn, linear * (c.v_heads * c.state_dim**2 + conv)
    raise KeyError(f"add {name} to memory() and to the table in docs/architectures.md")


for name, arch in ARCHS.items():
    c = arch.Config(vocab_size=65)
    per_token, fixed = memory(name, c)
    expect("architectures.md", f"| `{name}` | {per_token:,} | {fixed:,} | {per_token * c.context + fixed:,} |")

    # architectures.md: parameter counts in the training table.
    torch.manual_seed(0)
    n = sum(p.numel() for p in arch.Model(c).parameters())
    expect("architectures.md", f"| `{name}` | {n:,} |")

# inference.md: the line test_export.py prints.
line = re.search(r'f"\{arch\}: (llama\.cpp matches PyTorch: [^"]+)"', Path("tests/test_export.py").read_text())
expect("inference.md", "qwen3: " + line.group(1).replace("{n}", str(llama.Config(65).context - len("ROMEO:"))))

if failures:
    raise SystemExit("docs are out of date:\n" + "\n".join(failures))
print("docs match the code")
