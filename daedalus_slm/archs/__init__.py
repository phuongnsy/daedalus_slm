"""The architectures, by llama.cpp's name for each.

Each module provides:
- Config: a dataclass with `arch` (a ClassVar), `vocab_size` and defaults for everything else,
  including `context`, `dim` and `n_layers`.
- Model(config): a LanguageModel that implements logits(idx).
- write_gguf(model, writer): adds the architecture's metadata and its tensors under
  llama.cpp's names. export.py writes the shared header and the tokenizer.
"""

from . import gemma3, gpt2, llama, mamba2, qwen3, qwen3moe, qwen35, rwkv7

ARCHS = {m.Config.arch: m for m in (llama, gpt2, qwen3, qwen3moe, gemma3, mamba2, rwkv7, qwen35)}
