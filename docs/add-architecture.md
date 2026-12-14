# Adding an architecture

## In one minute

An architecture is one module in `daedalus_slm/archs/` with three things: a `Config`, a `Model`, and a `write_gguf` function. Register it in `daedalus_slm/archs/__init__.py` and the training script, the tests and the export pick it up by name. The hard part is not the code but matching an inference engine's implementation exactly, and `test-export` tells you when you have.

What you'll see:

- the contract: [What does an architecture module provide?](#what-does-an-architecture-module-provide)
- the steps: [How do I add one?](#how-do-i-add-one)

## What does an architecture module provide?

```{literalinclude} ../daedalus_slm/archs/__init__.py
:language: python
```

- `Config` is a dataclass. Its `arch` is a `ClassVar`, so it's the same for every instance and isn't saved as a field; `scripts/train.py` builds it with only `vocab_size`, so every other field needs a default.
- `Model` extends `LanguageModel` from `daedalus_slm/layers.py` and implements `logits(idx)`. `LanguageModel` adds the loss and `generate`.
- `write_gguf(model, writer)` writes the architecture's metadata keys and its tensors. `export.py` has already written the name, context length, width, layer count and tokenizer.

```{literalinclude} ../daedalus_slm/layers.py
:language: python
:pyobject: LanguageModel
```

## How do I add one?

1. Find the architecture in llama.cpp (`src/models/<arch>.cpp` at the version `pixi.toml` pins). Read the graph builder for the order of operations, and the loader for the tensor names and shapes it requires. The converter in `conversion/` shows how the original weights are transformed.
2. Write `daedalus_slm/archs/<arch>.py`, copying the closest existing module. Keep the defaults near 1 million parameters.
3. Add the module to the tuple in `daedalus_slm/archs/__init__.py`.
4. Run `pixi run test`. It checks shapes, that no position sees the future, that the untrained loss is near ln(vocabulary size), and that `generate` works. If the loss check fails, look at the initial weights: tied embeddings need small values (`std=0.02`).
5. Train and compare: `ARCH=<arch> STEPS=1500 pixi run train`, then `pixi run test-export`.

When `test-export` fails, the texts usually agree for a few characters and then split. Check, in this order: the tensor table (a `KeyError` or a llama.cpp "missing tensor" error), the RoPE pairing (`neox=True` or not, fixed per architecture in llama.cpp), a norm's epsilon, and the order of operations in the graph builder.
