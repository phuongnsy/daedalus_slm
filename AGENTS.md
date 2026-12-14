# AGENTS.md

Small language models in PyTorch, one module per architecture, each exported to llama.cpp and checked against it. Human docs are in `docs/`.

## Commands

Run everything through pixi from the repo root; scripts and tests run as modules (`python -m scripts.train`) so `import daedalus_slm` works without installing.

| When | Command |
|---|---|
| Before finishing any change | `pixi run check` (format check, lint, unit tests, docs check, docs build with warnings as errors) |
| After editing Python | `pixi run fmt` (ruff format and import sort) |
| After changing a model | `pixi run test` (shapes, causality, untrained loss, generation, for every `ARCH`) |
| After changing a model or its export | `ARCH=<arch> STEPS=1500 pixi run train`, then `pixi run test-export` |
| Docs only | `pixi run docs` |

`test-export` needs a trained `out/<arch>.pt`: an untrained model's scores are nearly tied, so greedy text diverges between runtimes for no real reason. It skips architectures with no checkpoint and says so.

No GPU: add `-e cpu` (`pixi run -e cpu test`).

## Rules

- A model's PyTorch math must match llama.cpp's graph for the GGUF architecture of the same name (`Config.arch`). Read llama.cpp's `src/models/<arch>.cpp` at the build `pixi.toml` pins before changing a model; `test-export` is the only proof.
- Every parameter needs an entry in its module's `TOP` or `PER_LAYER` table; `gguf_tensors` raises `KeyError` otherwise (`daedalus_slm/gguf_names.py:15`).
- RoPE pairing is fixed per llama.cpp architecture: `llama` uses `neox=False`, the Qwen and Gemma models `neox=True` (`daedalus_slm/layers.py:22`).
- Tied-embedding models initialize the embedding with `std=0.02`, or the untrained-loss check in `tests/test_model.py` fails.
- llama.cpp's CUDA kernels limit recurrent sizes: `mamba2` `d_state` in {64, 96, 128, 256}; conv channels a multiple of 128; `rwkv7` `head_size` 64 or 128; `qwen35` `state_dim` in {16, 32, 64, 128}. See the table in `docs/inference.md`.
- `Config.arch` is a `ClassVar` and every other field needs a default: `scripts/train.py` builds configs from `vocab_size` alone, and `daedalus_slm/checkpoint.py` saves `vars(config)`.
- The tokenizer is one token per character; export relies on llama.cpp's `rwkv` tokenizer splitting text the same way (`daedalus_slm/export.py:22`).
- A new architecture goes in the tuple in `daedalus_slm/archs/__init__.py:13`, in `memory()` in `tests/test_docs.py`, and in the tables in `docs/architectures.md` and `README.md`.
- When code changes an output the docs print, update the page and `tests/test_docs.py` together.
- Diagrams are PlantUML files in `docs/diagrams/`, rendered by `pixi run docs`. After editing one, open the built page and look at it: the build only checks that each output is an SVG (`docs/conf.py`).

## Map

| Path | Owns |
|---|---|
| `daedalus_slm/archs/<arch>.py` | One architecture: `Config`, `Model`, `write_gguf` and its tensor-name tables |
| `daedalus_slm/archs/__init__.py` | `ARCHS`, the registry by name |
| `daedalus_slm/layers.py` | Shared parts (RMSNorm, RoPE, causal attention, SwiGLU, the delta rule) and `LanguageModel` (loss, `generate`) |
| `daedalus_slm/tokenizer.py` | `CharTokenizer` |
| `daedalus_slm/checkpoint.py` | `out/<arch>.pt` format |
| `daedalus_slm/export.py`, `gguf_names.py` | GGUF header, tokenizer, tensor renaming |
| `scripts/` | What pixi tasks run: `prepare_data`, `train`, `generate`, `export_gguf` |
| `tests/` | `test_model`, `test_tokenizer`, `test_mamba2`, `test_delta_rule`, `test_docs`, `test_export` |
| `docs/` | Sphinx (MyST Markdown) site for people learning how LLMs work |
| `docs/plans/` | Agreed work not done yet, one page per plan; tick steps as they land, delete the page when the plan is done |
