# daedalus-slm

Small language models built from scratch in PyTorch to compare architectures: train on any text, run in llama.cpp.

Each architecture is a few hundred lines at most and about 1 to 3 million parameters, so it trains on an NVIDIA GPU or a CPU. Each one exports to llama.cpp's architecture of the same name, and a test checks llama.cpp writes the same text as PyTorch.

| `ARCH` | What it adds | Where |
|---|---|---|
| `llama` | RMSNorm, rotary position embeddings (RoPE), causal self-attention, SwiGLU feed-forward | `archs/llama.py` |
| `gpt2` | The design Llama improved on: LayerNorm, learned positions, GELU, biases, tied embeddings | `archs/gpt2.py` |
| `qwen3` | Llama plus QK-norm, grouped-query attention and tied embeddings | `archs/qwen3.py` |
| `qwen3moe` | Qwen 3 with a mixture-of-experts feed-forward: each token uses 2 of 8 experts | `archs/qwen3moe.py` |

## Quick start

Install [pixi](https://pixi.sh), then:

```bash
pixi run test                       # check every architecture is wired correctly
pixi run data                       # download Tiny Shakespeare to data/input.txt
pixi run train                      # train llama for 3,000 steps, saves out/llama.pt
ARCH=qwen3 pixi run train           # or another architecture; ARCH=all trains every one
ARCH=qwen3 pixi run generate "ROMEO:"   # write 500 characters starting from a prompt
```

The default environment has the CUDA builds of PyTorch and llama.cpp and needs an NVIDIA driver for CUDA 13. On a machine without one, add `-e cpu` to every command: `pixi run -e cpu train`. The scripts use the GPU when PyTorch can see one and the CPU otherwise.

`ARCH` defaults to `llama` and takes a name, a comma-separated list for `train`, or `all`. Use `STEPS=500` for a quicker run, or put any text you like in `data/input.txt`. Pass a temperature as a second argument to `generate`: `0.5` is safer, `1.2` is wilder.

## Run it in llama.cpp

```bash
ARCH=qwen3 pixi run export          # write out/qwen3.pt as out/qwen3.gguf
pixi run test-export                # check llama.cpp matches PyTorch for every trained model
pixi run llama-simple -m out/qwen3.gguf -n 120 "ROMEO:"
```

llama.cpp has no character tokenizer, so the file uses its `rwkv` tokenizer, which matches the longest vocabulary entry against raw bytes and adds no start or end token: with one-character entries, it splits text exactly as `CharTokenizer` does. Keep generations inside the 128-token context: past it, llama.cpp keeps counting positions, while `generate.py` slides a 128-token window.

## How it works

Using `llama` as the example:

| Step | Where | What happens |
|---|---|---|
| Tokenize | `CharTokenizer` | Each distinct character becomes a token id. Real models use BPE with about 100k tokens. |
| Embed | `Model.embed` | Each id is looked up as a vector of `dim` numbers. |
| Layers | `Block` × `n_layers` | Each layer runs attention, then feed-forward, and adds each result back to its input. |
| Attention | `Attention`, `causal_attention` | Each token compares its query with earlier tokens' keys and mixes in their values. A mask stops it from seeing the future. |
| Feed-forward | `SwiGLU` | Each token is processed on its own: expand, gate, shrink. |
| Logits | `Model.output` | The final vector becomes one score per vocabulary entry. |
| Train | `scripts/train.py` | The model predicts the next character at every position, and cross-entropy loss pushes it toward the right answer. |
| Sample | `LanguageModel.generate` | Scale the scores by temperature, keep the top k, draw one token, append it, and repeat. |

## Compared with a real LLM

| | daedalus-slm `llama` | Llama 3.1 8B |
|---|---|---|
| Parameters | about 0.9 M | 8 billion |
| Layers | 4 | 32 |
| Vector width | 128 | 4,096 |
| Vocabulary | about 65 characters | 128,256 BPE tokens |
| Context | 128 tokens | 131,072 tokens |
| Training text | about 1 MB | about 15 trillion tokens |

Real models also add things this project leaves out on purpose:

- **KV cache.** `generate` recomputes the whole context for every new token. Real inference engines such as llama.cpp store each token's keys and values so that only the new token is computed.
- **Instruction tuning.** These models only continue text. Chat models are trained further on conversations.

## Files

- `daedalus_slm/`: the library
  - `archs/`: one module per architecture, each with a `Config`, a `Model` and `write_gguf`; `archs/__init__.py` lists them
  - `layers.py`: parts the architectures share (RMSNorm, RoPE, causal attention, SwiGLU) and `LanguageModel`, which adds the loss and sampling
  - `tokenizer.py`: turns text into token ids and back, one token per character
  - `checkpoint.py`: `save`/`load` for `out/<arch>.pt`
  - `export.py`, `gguf_names.py`: write a model and its tokenizer as GGUF for llama.cpp
- `scripts/`: what the pixi tasks run
  - `prepare_data.py`: downloads the training text
  - `train.py`: training loop
  - `generate.py`: text generation
  - `export_gguf.py`: exports `out/<arch>.pt`
- `tests/`
  - `test_model.py`: checks shapes, causality, starting loss and generation for every architecture
  - `test_tokenizer.py`: checks encoding round-trips, id order and unknown characters
  - `test_export.py`: checks llama.cpp runs each trained model as PyTorch does
- `data/`: training text; `out/`: checkpoints and GGUF files (both gitignored)
- `pixi.toml`: the environments (CUDA and CPU) and the tasks above

The scripts and tests run as modules from the project root (`python -m scripts.train`), which is how they import `daedalus_slm` without installing it. The pixi tasks do this for you.
