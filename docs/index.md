# daedalus-slm

Small language models built from scratch in PyTorch to compare architectures: train on any text, run in llama.cpp.

## In one minute

Large language models are hard to look inside: billions of weights, a dozen optimizations, and code spread over many files. This project builds eight of their architectures at about a million parameters each, small enough to train on a laptop in minutes and read in an afternoon. Each one is a single file, trains on the same text with the same loop, and exports to llama.cpp, which must produce the same text as the PyTorch code.

## What these docs answer

| Question | Where |
|---|---|
| How does a language model turn text into the next character? | [How a language model writes text](how-it-works.md) |
| What does attention actually compute? | [What happens inside a layer?](how-it-works.md#what-happens-inside-a-layer) |
| How does training know how wrong the model is? | [How wrong is an untrained model?](how-it-works.md#how-wrong-is-an-untrained-model) |
| What do temperature and top-k do? | [How does the model pick the next character?](how-it-works.md#how-does-the-model-pick-the-next-character) |
| What changed between GPT-2 and Llama, and why? | [gpt2: what llama improved on](architectures.md#gpt2-what-llama-improved-on) |
| What are mixture of experts, sliding windows and grouped-query attention for? | [The eight architectures](architectures.md) |
| How can a model work without attention? | [mamba2](architectures.md#mamba2-a-state-instead-of-attention), [rwkv7](architectures.md#rwkv7-an-rnn-that-trains-in-parallel) |
| Why does memory grow while a model generates? | [Which architecture needs the least memory to generate?](architectures.md#which-architecture-needs-the-least-memory-to-generate) |
| How does a model get from PyTorch into llama.cpp? | [Running a model in an inference engine](inference.md) |
| How do I add an architecture? | [Adding an architecture](add-architecture.md) |

Terms are defined in the [glossary](glossary.md).

## What they don't

- **Tokenizers beyond one character per token.** The models use a character tokenizer; the tokenizers chapter of Hugging Face's LLM course covers BPE.
- **Instruction tuning, chat and RLHF.** These models only continue text.
- **Training at scale**: parallelism, mixed precision, data pipelines.
- **llama.cpp itself**: see its repository's `docs/` folder.

## Quick start

Install [pixi](https://pixi.sh), then from the repository root:

```bash
pixi run test                         # check every architecture is wired correctly
pixi run data                         # download Tiny Shakespeare to data/input.txt
ARCH=llama pixi run train             # train, saves out/llama.pt
ARCH=llama pixi run generate "ROMEO:"
pixi run ui                           # or do all of it in the browser, at http://127.0.0.1:8000
```

`ARCH` takes `llama`, `gpt2`, `qwen3`, `qwen3moe`, `gemma3`, `mamba2`, `rwkv7`, `qwen35`, a comma-separated list, or `all`.

```{toctree}
:hidden:

how-it-works
architectures
inference
add-architecture
glossary
plans/index
```
