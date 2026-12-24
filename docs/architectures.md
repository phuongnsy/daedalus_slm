# The eight architectures

## In one minute

Every model here does the same job, scoring the next character, and trains on the same text with the same loop. The architectures differ in how a position gets information from earlier positions, and in what they spend parameters and memory on. Most of the ideas come from making models cheaper to run at large sizes, so this page asks two questions of each: what changes from `llama`, and what it costs while generating text.

What you'll see:

- a side-by-side comparison: [Which architecture learns fastest?](#which-architecture-learns-fastest)
- memory while generating: [Which architecture needs the least memory to generate?](#which-architecture-needs-the-least-memory-to-generate)
- the attention family: [gpt2](#gpt2-what-llama-improved-on), [qwen3](#qwen3-steadier-attention-smaller-cache), [qwen3moe](#qwen3moe-more-parameters-same-compute), [gemma3](#gemma3-mostly-local-attention)
- models without attention: [mamba2](#mamba2-a-state-instead-of-attention), [rwkv7](#rwkv7-an-rnn-that-trains-in-parallel)
- a hybrid of both: [qwen35](#qwen35-three-linear-layers-to-one-attention-layer)
- why recurrent models train in chunks: [Why train a recurrence a chunk at a time?](#why-train-a-recurrence-a-chunk-at-a-time)

The `llama` model itself is walked through on [How a language model writes text](how-it-works.md).

## Which architecture learns fastest?

Guess first: the mixture-of-experts model has three times the parameters of the others. Does it end up with the lowest loss?

```bash
ARCH=all STEPS=1500 pixi run train
```

The parameter count each model prints first, and the validation loss it prints at step 1,500:

| `ARCH` | Parameters | Validation loss |
|---|---|---|
| `llama` | 869,760 | 1.558 |
| `gpt2` | 818,048 | 1.711 |
| `qwen3` | 796,160 | 1.556 |
| `qwen3moe` | 2,569,728 | 1.531 |
| `gemma3` | 797,184 | 1.541 |
| `mamba2` | 546,608 | 1.563 |
| `rwkv7` | 936,064 | 1.547 |
| `qwen35` | 867,768 | 1.562 |

The {term}`validation loss` is the cross-entropy on text the model never trained on; lower is better, and ln 65 = 4.17 is pure guessing. These are from one run on a GPU after 1,500 steps of 32 × 128 characters, so your numbers will differ in the second decimal, and a longer run can change the order.

What to read from it: at this size and this little training, every architecture except `gpt2` lands within 0.04 of the others. The differences between them show up mostly in cost (the next section) and at scales this project can't reach. The MoE model has the lowest loss, but not by much despite three times the parameters, because each token's answer still comes from only 2 of the 8 experts, the same feed-forward width as `qwen3`.

## Which architecture needs the least memory to generate?

When an attention model generates, it keeps every earlier position's keys and values (the {term}`KV cache`), so its memory grows with every token. A recurrent model keeps a fixed-size {term}`state` instead. Guess: at the full 128-token context, which needs more, `llama`'s cache or `mamba2`'s state?

Numbers of floats kept while generating, from each model's default config:

| `ARCH` | per token | fixed | total at 128 tokens |
|---|---|---|---|
| `llama` | 1,024 | 0 | 131,072 |
| `gpt2` | 1,024 | 0 | 131,072 |
| `qwen3` | 512 | 0 | 65,536 |
| `qwen3moe` | 512 | 0 | 65,536 |
| `gemma3` | 256 | 8,192 | 40,960 |
| `mamba2` | 0 | 137,216 | 137,216 |
| `rwkv7` | 0 | 33,792 | 33,792 |
| `qwen35` | 128 | 14,592 | 30,976 |

At 128 tokens `mamba2`'s state is about the same size as `llama`'s cache. The difference is the shape: `llama` grows by 1,024 floats for every token, so at 100,000 tokens it needs 100 million, while `mamba2` stays at 137,216 forever. That trade, a fixed memory for not being able to look back at exact earlier tokens, is the whole story of the recurrent models below.

- `per token` is 2 (key and value) × layers that attend × {term}`key/value heads <grouped-query attention>` × head size.
- `gemma3`'s local layers keep only their last 32 positions, so their cache is fixed once full.
- `qwen35`'s three linear layers have a fixed state; its one attention layer still grows.

## gpt2: what llama improved on

GPT-2 (2019) is the design most later models start from. Llama keeps its overall shape (embed, layers of attention then feed-forward, scores) and changes five parts:

| | `gpt2` | `llama` | Why llama's choice |
|---|---|---|---|
| Norm | {term}`LayerNorm` (subtract mean, divide by spread, add bias) | {term}`RMSNorm` (divide by size only) | Same effect, less work |
| Position | a learned vector per position, added to the input | {term}`RoPE`, a rotation inside attention | Works on relative distance; no table that limits length |
| Feed-forward | GELU | {term}`SwiGLU` | A learned gate trains better per parameter |
| Biases | on every linear layer | none | Barely help, cost memory |
| Output | reuses the embedding matrix ({term}`tied embeddings`) | a separate matrix | Separate is more flexible once the vocabulary is large |

```{literalinclude} ../daedalus_slm/archs/gpt2.py
:language: python
:pyobject: Model.logits
```

`pos_embed` is the learned position table: 128 rows, one per position, which is also why GPT-2 can't read past its training length. `F.linear(..., self.embed.weight)` is the tie: scoring a character uses the same row that described it on the way in.

## qwen3: steadier attention, smaller cache

Qwen 3 is Llama with three changes, all in attention or the output:

- **{term}`QK-norm`**: each head's query and key are RMS-normalized before RoPE. Without it, attention scores can grow during training until softmax saturates on one position; with it, their size stays fixed.
- **{term}`Grouped-query attention`**: 4 query heads but only 2 key/value heads, each shared by 2 query heads. This halves the KV cache (512 floats per token instead of 1,024) at little cost in quality.
- **Tied embeddings**, as in GPT-2, which saves 65 × 128 parameters here and hundreds of millions in a real model.

```{literalinclude} ../daedalus_slm/archs/qwen3.py
:language: python
:pyobject: Attention.forward
```

`q_norm` and `k_norm` run on each head's 32 numbers. `causal_attention` sees 4 query heads and 2 key/value heads and repeats each key/value head for its 2 query heads.

## qwen3moe: more parameters, same compute

A {term}`mixture of experts` replaces the one feed-forward network with 8 smaller ones (experts) and a {term}`router` that picks 2 of them for each token. The model has 3 times the parameters, but each token needs only the same amount of feed-forward work as `qwen3`, since 2 × 192 = 384. The PyTorch code here doesn't make that saving: it runs all 8 experts, 4 times the work, as step 3 below explains.

```{literalinclude} ../daedalus_slm/archs/qwen3moe.py
:language: python
:pyobject: MoE.forward
```

1. `probs` are the router's softmax scores over the 8 experts.
2. `topk` keeps the best 2, and their scores are renormalized to sum to 1.
3. Every expert runs on every token here, and unchosen outputs get weight 0. A real implementation sends each token only to its experts; at this size computing all 8 is simpler and just as fast.
4. The {term}`balance loss` is small when tokens spread evenly over experts. Without it, the router tends to send everything to one or two experts, and the rest never train.

## gemma3: mostly local attention

Gemma 3 makes most layers look only at a recent window, and keeps a few global layers for long-range lookups:

- **Sliding-window layers**: layers 0 and 2 attend only to the last 32 positions (`window`), so their cache stops growing at 32 entries. Layers 1 and 3 are global. Gemma 3 itself uses 5 local layers per global one and a 1,024-token window.
- Local layers use a lower RoPE base (shorter wavelengths, finer position detail) and global layers a higher one (longer wavelengths, positions far apart stay distinguishable).
- **Sandwich norms**: a norm after each sublayer as well as before.
- **GeGLU**: GELU instead of SiLU in the gate. The embedding is multiplied by √128 on the way in.

```{literalinclude} ../daedalus_slm/archs/gemma3.py
:language: python
:pyobject: Block.forward
```

`attn_post_norm` and `ffn_post_norm` are the second half of the sandwich: they normalize each sublayer's result before it's added to the residual.

## mamba2: a state instead of attention

A {term}`state-space model` drops attention. Each layer carries a fixed-size state forward one token at a time: decay what it holds, write the new token, read out a result. The decay, where to write (B) and what to read (C) all depend on the current token, so the model can choose to keep or forget.

```{literalinclude} ../daedalus_slm/archs/mamba2.py
:language: python
:start-at: "Per head, the state S"
:end-before: "Training unrolls"
```

Running that loop token by token is slow on a GPU, so training uses a different but equal form: the whole sequence at once as a matrix product, which looks like attention with a decay mask in place of softmax. `tests/test_mamba2.py` checks the two forms agree, and llama.cpp, which runs the loop, must produce the same text.

```{literalinclude} ../daedalus_slm/archs/mamba2.py
:language: python
:start-at: "# decay[t, s]"
:end-at: "y = y + self.D"
```

`cum` is the running sum of `dt × A`, so `exp(cum[t] - cum[s])` is the total decay between positions s and t. `scores` is C·B weighted by that decay, the same T × T table attention builds, and the rest is a weighted sum of inputs.

## rwkv7: an RNN that trains in parallel

RWKV-7 is a {term}`recurrent` model like `mamba2`, but its state update is a {term}`delta rule`: before writing a new key and value, it removes what the state already holds along that key's direction, at a learned rate. So the state works like a small associative memory it overwrites, instead of one that only decays and accumulates.

`qwen35` uses the same kind of update, so both call one function in `daedalus_slm/layers.py`. Here it is one token at a time:

```{literalinclude} ../daedalus_slm/layers.py
:language: python
:pyobject: delta_rule_loop
```

- `S * w` decays each key channel by its own rate.
- `v k^T` writes the new token.
- `Sa * b` reads what S holds along `a` and writes it back along `b`. RWKV-7 sets `a = -kk` and `b = kk × a`, where `kk` is the normalized key and `a` a learned rate, so this term removes the old value stored for `kk` before the new one is added.
- `S @ r` reads the state with the receptance `r`, RWKV's name for the query.

```{literalinclude} ../daedalus_slm/archs/rwkv7.py
:language: python
:start-at: "y = delta_rule("
:end-at: "y = delta_rule("
```

Each layer also mixes every input with the previous token's ({term}`token shift`), and its feed-forward ("channel mix") uses squared ReLU.

## qwen35: three linear layers to one attention layer

Qwen3.5 is a hybrid: three {term}`Gated DeltaNet` layers for every full-attention layer. The linear layers carry most of the context cheaply; the attention layer can still find an exact earlier token, which a fixed state can lose.

Gated DeltaNet updates its state S per token like this:

1. `S = exp(g) × S` decays the whole state of a head by one learned amount.
2. `delta = v - Sᵀk` is the error: what the state should return for this key minus what it does return.
3. `S = S + beta × k deltaᵀ` moves the state toward returning `v` for `k`, at learning rate `beta`.
4. `o = Sᵀq / √32` reads the state for the query.

Multiplied out and transposed, that's `delta_rule_loop`'s update with `w = exp(g)` in every channel, `a = -exp(g) × k`, `b = beta × k`, and `beta × v` as the value written:

```{literalinclude} ../daedalus_slm/archs/qwen35.py
:language: python
:start-at: "gamma, beta ="
:end-at: "y = delta_rule("
```

The attention layer adds an output gate, a per-channel sigmoid that lets each head switch itself off for a token, and RoPE on only 8 of each head's 32 numbers, leaving the rest free to match on content alone.

## Why train a recurrence a chunk at a time?

Guess first: `delta_rule_loop` takes 128 steps for a 128-token sequence, each needing the one before. How much of that can a GPU do at once?

Run as written, very little. Each step is a few operations on tiny matrices, so the GPU finishes each one in microseconds and then waits for Python to start the next. A training step runs the loop in every layer, forward and backward, which adds up to thousands of small operations one after another while the GPU sits mostly idle.

`delta_rule` gets the same result with far fewer steps. It cuts the sequence into chunks of 16 tokens:

- Inside a chunk, a token's state is the chunk's starting state, decayed, plus every earlier write in the chunk, decayed. Those sums for all 16 tokens are a few matrix products, the kind of work a GPU is built for.
- The delta term makes each write depend on the state before it, so the writes inside a chunk depend on each other. That dependence is a lower-triangular system of equations, and one triangular solve handles a whole chunk.
- Only the state handed from one chunk to the next is a loop: 8 steps for 128 tokens instead of 128.

`tests/test_delta_rule.py` checks that `delta_rule` and `delta_rule_loop` give the same outputs and gradients, and `test-export` checks both models against llama.cpp, which runs the loop. `mamba2` uses the same idea without the delta term: its state only decays and adds, so the whole sequence fits in one masked matrix product with no loop at all. The real RWKV and Gated DeltaNet code goes one step further and computes the chunked form in one custom GPU kernel.

<details>
<summary>The chunked form in full</summary>

```{literalinclude} ../daedalus_slm/layers.py
:language: python
:pyobject: delta_rule
```

</details>

<details>
<summary>Where these ideas appear in real models</summary>

| Idea | Here | Real models |
|---|---|---|
| RMSNorm, RoPE, SwiGLU | `llama` | Llama 2 and 3, Mistral, Qwen, most open models since 2023 |
| QK-norm | `qwen3`, `gemma3`, `qwen35` | Qwen 3, Gemma 3, OLMo 2 |
| Grouped-query attention | `qwen3`, `qwen3moe`, `gemma3`, `qwen35` | Llama 3, Mistral, Qwen 2 and later |
| Mixture of experts | `qwen3moe` | Mixtral, DeepSeek V3, Qwen 3 MoE, Kimi K2 |
| Sliding-window layers | `gemma3` | Gemma 2 and 3, Mistral 7B, gpt-oss |
| State-space layers | `mamba2` | Mamba, Jamba, Nemotron-H, Granite 4 |
| Delta-rule recurrence | `rwkv7`, `qwen35` | RWKV-7, Qwen3-Next, Qwen3.5, Kimi Linear |

</details>
