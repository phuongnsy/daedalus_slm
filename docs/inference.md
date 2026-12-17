# Running a model in an inference engine

## In one minute

Training happens in PyTorch, but people run models in an {term}`inference engine`: a program built only to generate text fast, with a KV cache, fused GPU kernels and quantized weights. This project's first engine is llama.cpp. Each model is written to a {term}`GGUF` file under llama.cpp's architecture of the same name, and a test checks that llama.cpp writes exactly the text PyTorch does.

That test is the most useful part. llama.cpp is an independent implementation of each architecture, so when it agrees with this code on 122 characters in a row, both the export and the PyTorch model match a model the rest of the world uses.

What you'll see:

- the commands: [Does llama.cpp write the same text as PyTorch?](#does-llamacpp-write-the-same-text-as-pytorch)
- what goes in the file: [What's in a GGUF file?](#whats-in-a-gguf-file)
- the character tokenizer trick: [How does llama.cpp read a character tokenizer?](#how-does-llamacpp-read-a-character-tokenizer)
- why the comparison is greedy: [Why compare greedy text and not scores?](#why-compare-greedy-text-and-not-scores)

## Does llama.cpp write the same text as PyTorch?

Train a model, export it, and compare:

```bash
ARCH=qwen3 STEPS=1500 pixi run train
ARCH=qwen3 pixi run export            # writes out/qwen3.gguf
pixi run llama-simple -m out/qwen3.gguf -n 120 "ROMEO:"
pixi run test-export                  # every trained model in out/
```

`test-export` prints one line per trained model:

```text
qwen3: llama.cpp matches PyTorch: same token ids, same 122 greedy tokens
```

The test, in `tests/test_export.py`, checks two things for each model:

1. `llama-tokenize` turns `ROMEO:\nWhat, ho! Juliet?` into the same token ids as `CharTokenizer`.
2. `llama-simple` continues `ROMEO:` greedily for 122 tokens (filling the 128-token context), and the text equals `model.generate(..., top_k=1)`.

**Watch it:** with `pixi run ui` running, [Into llama.cpp](http://127.0.0.1:8000/#ship) exports the model you picked and compares the two texts letter by letter.

## What's in a GGUF file?

A GGUF file holds three things, all written by `daedalus_slm/export.py` and the architecture's `write_gguf`:

- **Metadata**: key-value pairs such as `qwen3.block_count = 4` and `qwen3.attention.head_count_kv = 2`. The architecture name prefixes each key, and llama.cpp reads the ones its loader for that architecture asks for.
- **The tokenizer**: the vocabulary and which algorithm splits text.
- **Tensors**: every weight, under llama.cpp's name for it, such as `blk.0.attn_q.weight`.

```{literalinclude} ../daedalus_slm/archs/qwen3.py
:language: python
:start-at: "TOP = "
:end-before: "def write_attention_metadata"
```

Each architecture keeps a table from its PyTorch parameter names to llama.cpp's. `gguf_tensors` in `daedalus_slm/gguf_names.py` raises `KeyError` on a parameter missing from the table, so a new weight can't be silently left out. Some tensors also change form on the way: `mamba2` and `qwen35` store `A_log` in PyTorch but llama.cpp wants A = −exp(A_log), and convolution weights lose their middle dimension.

## How does llama.cpp read a character tokenizer?

llama.cpp has no plain one-character-per-token tokenizer. Its `rwkv` tokenizer matches the longest vocabulary entry against the raw bytes of the text and adds no start or end token. With a vocabulary of single characters, the longest match is always one character, so it splits text exactly as `CharTokenizer` does. Its entries are stored with backslash escapes, so the newline token is written as `\n`.

```{literalinclude} ../daedalus_slm/export.py
:language: python
:pyobject: export
```

## Why compare greedy text and not scores?

llama.cpp computes in a different order than PyTorch and on different kernels, so its scores differ in the last few bits. Comparing scores would need a tolerance, and picking one is guesswork. Greedy text is exact: either both programs pick the same top character 122 times in a row or they don't.

This only works on a trained model. An untrained model's top scores are nearly tied, so tiny differences flip which character wins, and the texts split apart without anything being wrong. That's why `test-export` skips any architecture without a checkpoint in `out/`.

<details>
<summary>Limits llama.cpp's GPU kernels put on model sizes</summary>

The recurrent architectures use llama.cpp CUDA kernels that only support some sizes, so their configs are chosen to fit:

| `ARCH` | Setting | Allowed |
|---|---|---|
| `mamba2` | `d_state` | 64, 96, 128 or 256 |
| `mamba2`, `qwen35` | convolution channels | a multiple of 128 |
| `mamba2`, `qwen35` | `conv_kernel` | 3, 4, 5, 7, 9 or 15 |
| `rwkv7` | `head_size` | 64 or 128 |
| `qwen35` | `state_dim` | 16, 32, 64 or 128; key and value sizes equal |

Changing a setting outside these makes llama.cpp stop with an error, or `test-export` fail.

</details>

<details>
<summary>Adding another inference engine</summary>

llama.cpp is the only engine so far, and it touches three places: each architecture's `write_gguf`, `daedalus_slm/export.py`, and `tests/test_export.py`. A second engine would add its own writer per architecture (for example safetensors with a Hugging Face config) and its own comparison test. The PyTorch models don't change.

</details>
