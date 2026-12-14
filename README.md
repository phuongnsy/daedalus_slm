# daedalus-slm

[![CI](https://github.com/phuongnsy/daedalus_slm/actions/workflows/ci.yml/badge.svg)](https://github.com/phuongnsy/daedalus_slm/actions/workflows/ci.yml)
[![Docs](https://github.com/phuongnsy/daedalus_slm/actions/workflows/docs.yml/badge.svg)](https://phuongnsy.github.io/daedalus_slm/)

Small language models built from scratch in PyTorch to compare architectures: train on any text, run in llama.cpp.

Eight architectures, each one file and about a million parameters, small enough to train on a laptop in minutes. They train on the same text with the same loop, and each exports to llama.cpp, which must write the same text as the PyTorch code.

| `ARCH` | What it adds |
|---|---|
| `llama` | The baseline: RMSNorm, rotary positions (RoPE), causal attention, SwiGLU feed-forward |
| `gpt2` | The design Llama improved on: LayerNorm, learned positions, GELU, biases, tied embeddings |
| `qwen3` | QK-norm and grouped-query attention |
| `qwen3moe` | Mixture of experts: each token uses 2 of 8 feed-forward experts |
| `gemma3` | Sliding-window attention on most layers, sandwich norms, GeGLU |
| `mamba2` | No attention: a state-space model with a fixed-size state |
| `rwkv7` | An RNN with a delta-rule state update, trained in parallel |
| `qwen35` | A hybrid: three Gated DeltaNet layers per attention layer |

## Quick start

Install [pixi](https://pixi.sh), then:

```bash
pixi run test                           # check every architecture is wired correctly
pixi run data                           # download Tiny Shakespeare to data/input.txt
ARCH=qwen3 pixi run train               # train, saves out/qwen3.pt; ARCH=all trains every one
ARCH=qwen3 pixi run generate "ROMEO:"   # write 500 characters after a prompt
ARCH=qwen3 pixi run export              # write out/qwen3.gguf for llama.cpp
pixi run test-export                    # check llama.cpp writes the same text as PyTorch
```

The default environment needs an NVIDIA driver for CUDA 13; on a machine without one, add `-e cpu`: `pixi run -e cpu train`. Put any text you like in `data/input.txt`.

## Learn how it works

[The docs](https://phuongnsy.github.io/daedalus_slm/) walk through how a language model writes text, what each architecture changes and why, and how a model gets into an inference engine. To build them locally, run `pixi run docs` and open `docs/_build/html/index.html`.

## License

MIT
