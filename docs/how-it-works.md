# How a language model writes text

## In one minute

A language {term}`model` does one thing: given some text, it scores every possible next {term}`token`. Generating text is that step in a loop: pick a token from the scores, add it to the text, score again. Training is the same step run on real text, nudging the model's weights so that the token that really came next gets a higher score.

This page follows one prompt, `ROMEO:`, through the `llama` model in `daedalus_slm/archs/llama.py`, from characters to scores to generated text.

```{uml} diagrams/generate.puml
:alt: The generation loop. The text ROMEO: is encoded into the ids 30, 27, 25, 17, 27, 10. While another character is wanted: the ids are embedded as 128 numbers per position, pass through 4 blocks of RMSNorm, attention and feed-forward with residual adds, go through a final RMSNorm and the output layer to 65 scores per position; the last position's scores are divided by the temperature, cut to the top k and turned into probabilities; one id is drawn and appended, and the loop repeats. At the end the ids are decoded back to text.
```

**Watch it:** to try this on a model before reading on, run `pixi run ui` and open [What is a language model?](http://127.0.0.1:8000/#model). It gives one text to the same model before and after training.

Each box is a section below. The loop is the whole of generation: the model never writes more than one character per pass, and each new character is fed back in as input for the next.

What you'll see:

- how text becomes numbers: [What numbers does `ROMEO:` become?](#what-numbers-does-romeo-become)
- what the model outputs: [What shape comes out of the model?](#what-shape-comes-out-of-the-model)
- what each layer does: [What happens inside a layer?](#what-happens-inside-a-layer)
- how training works: [How wrong is an untrained model?](#how-wrong-is-an-untrained-model)
- how generation picks tokens: [How does the model pick the next character?](#how-does-the-model-pick-the-next-character)
- questions to test yourself: [Check yourself](#check-yourself)

## What numbers does `ROMEO:` become?

A model only does arithmetic, so text has to become numbers first. Guess: how many different tokens does the Shakespeare text need, if each distinct character is one token?

Run this from the project root after `pixi run data`:

```python
from daedalus_slm.tokenizer import CharTokenizer

tok = CharTokenizer.from_text(open("data/input.txt", encoding="utf-8").read())
print(len(tok.tokens), repr("".join(tok.tokens)))
print(tok.encode("ROMEO:"))
```

```text
65 "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
[30, 27, 25, 17, 27, 10]
```

The first line is the {term}`vocabulary`: 65 characters, sorted, so the newline is token 0, space is token 1, and `z` is token 64. The second line is `ROMEO:` as token ids: `R` is 30, `O` is 27 (twice), `M` is 25, `E` is 17 and `:` is 10. `tok.decode` maps the ids back to the same text.

Real models use {term}`BPE`, which merges frequent character sequences into one token, so a vocabulary has about 100,000 entries and a word is often one token. One token per character keeps the vocabulary tiny and makes every step easy to follow, at the cost of the model needing more steps per word.

```{literalinclude} ../daedalus_slm/tokenizer.py
:language: python
:pyobject: CharTokenizer
```

`from_text` sorts the characters so the same text always gives the same ids, and `encode` refuses a character it has never seen rather than guessing.

**Watch it:** with `pixi run ui` running, type your own text on [Letters to numbers](http://127.0.0.1:8000/#tokens).

## What shape comes out of the model?

Guess: the model gets 6 token ids. How many numbers does it return?

```python
import math

import torch
from daedalus_slm.archs import llama

torch.manual_seed(0)
model = llama.Model(llama.Config(vocab_size=65)).eval()
idx = torch.tensor([[30, 27, 25, 17, 27, 10]])
print(tuple(model.embed(idx).shape))
logits, _ = model(idx)
print(tuple(logits.shape))
```

```text
(1, 6, 128)
(1, 6, 65)
```

The first shape is after the {term}`embedding`: 1 sequence, 6 positions, 128 numbers per position. Each token id picks one row of a 65 × 128 table, and that row is the model's starting description of the character.

The second shape is the output: 65 scores at each of the 6 positions. These are {term}`logits`, one per vocabulary entry, and the score at position *t* is the model's guess for the token at *t* + 1. So the last position's scores predict what comes after `ROMEO:`, and every earlier position gives a training signal for free.

```{literalinclude} ../daedalus_slm/archs/llama.py
:language: python
:pyobject: Model
```

`logits` is the whole model: embed, run each layer, normalize, then `output`, a 128 × 65 matrix that turns each position's vector into scores.

## What happens inside a layer?

Each of the 4 layers does two things in order, and adds each result back to its input. That addition is the {term}`residual` connection: a layer only has to learn a correction, and the original signal always gets through.

```{literalinclude} ../daedalus_slm/archs/llama.py
:language: python
:pyobject: Block
```

1. **{term}`Attention` mixes information between positions.** Each position makes a query ("what am I looking for?"), a key ("what do I contain?") and a value ("what do I pass on?"). A position's output is an average of earlier positions' values, weighted by how well its query matches their keys. This is the only step where positions see each other.
2. **The {term}`feed-forward` network works on each position alone.** It expands the 128 numbers to 384, applies a non-linear gate, and shrinks back to 128. Most of a model's facts and patterns end up in these weights.

Before each half, {term}`RMSNorm` rescales the vector to a steady size, so values neither blow up nor vanish as they pass through many layers.

<details>
<summary>How attention works, step by step</summary>

```{literalinclude} ../daedalus_slm/layers.py
:language: python
:pyobject: causal_attention
```

- `q @ k.transpose(-2, -1)` scores every query against every key: a T × T table per {term}`head`.
- Multiplying by `1 / sqrt(head_dim)` keeps the scores in a range where softmax still has a gradient.
- The `hidden` mask sets future positions to −∞, so after `softmax` their weight is exactly 0. This is the {term}`causal mask`; without it the model could read the answer it's asked to predict. `tests/test_model.py` checks it: changing token 10 must not change the scores at positions 0 to 9.
- `softmax` turns each row into weights that sum to 1, and `@ v` takes the weighted average of the values.

The model has 4 heads, each with its own 32-number queries, keys and values, so each head can attend to something different: one to the previous character, another to the start of the word.

Attention alone doesn't know where tokens are: shuffling the earlier tokens would give the same averages. {term}`RoPE` fixes that by rotating each query and key by an angle that grows with position, so the match between two tokens depends on how far apart they are.

</details>

**Watch it:** with `pixi run ui` running, [Inside the model](http://127.0.0.1:8000/#inside) shows these numbers for your own text: each head's attention weights, and what each layer would guess if it were the last.

## How wrong is an untrained model?

Training needs a number that says how wrong the model is. That number is the {term}`cross-entropy loss`: the negative log of the probability the model gave to the right next token, averaged over positions.

Guess: an untrained model knows nothing, so it spreads probability evenly over 65 characters. What loss would that give?

Continuing in the same session:

```python
targets = torch.tensor([[27, 25, 17, 27, 10, 0]])  # "OMEO:\n", the text shifted by one
_, loss = model(idx, targets)
print(round(loss.item(), 3), round(math.log(65), 3))
```

```text
4.351 4.174
```

Even guessing gives probability 1/65 to each character, and −ln(1/65) = ln 65 = 4.174. The untrained model scores 4.351, close to that, because its random weights give nearly equal scores. `tests/test_model.py` checks this for every architecture: a loss far from ln(vocabulary size) means the initial weights are off.

Training (`scripts/train.py`) repeats one step 1,500 or 3,000 times: take 32 random 128-character chunks of the text, compute the loss, work out how each weight affects it (backpropagation), and move every weight a little in the direction that lowers it (the AdamW optimizer).

```{literalinclude} ../scripts/train.py
:language: python
:pyobject: train
```

The log prints two losses every 250 steps. Train loss is on the text the model learns from; validation loss is on the last 10% of the text, which it never trains on. When validation loss stops falling while train loss keeps going, the model has started memorizing instead of learning patterns. The [architectures page](architectures.md#which-architecture-learns-fastest) compares where each model ends up.

**Watch it:** with `pixi run ui` running, [Training](http://127.0.0.1:8000/#train) takes one step slowly, or runs the whole loop while you watch the loss fall.

## How does the model pick the next character?

```{literalinclude} ../daedalus_slm/layers.py
:language: python
:pyobject: LanguageModel.generate
```

Each step:

1. Run the model on the last 128 tokens (the context) and keep only the last position's scores.
2. Divide by the {term}`temperature`. Below 1 it sharpens the scores, so likely characters win more often; above 1 it flattens them, so the text gets more surprising.
3. With {term}`top-k`, keep only the k highest scores and drop the rest, so a rare bad character can't sneak in.
4. Turn the scores into probabilities with softmax, draw one token, append it, and repeat.

With `top_k=1` this becomes {term}`greedy decoding`: always the single best character, the same text every run. The llama.cpp check uses that, because it makes two programs' outputs comparable character by character.

`generate` recomputes the whole context for every new token. Real inference engines keep each position's keys and values in a {term}`KV cache` and compute only the new token, which turns the cost of each step from the whole context into one position.

Try it:

```bash
pixi run generate "ROMEO:"        # temperature 0.8
pixi run generate "ROMEO:" 0.3    # safer, more repetitive
pixi run generate "ROMEO:" 1.5    # wilder
```

**Watch it:** with `pixi run ui` running, open [Writing](http://127.0.0.1:8000/#write). Guess first: what happens to the best letter's probability when you move the temperature from 0.8 to 0.3? Then move the slider and press Next letter.

## Check yourself

Close this page before you start, and answer each question from memory, on paper if you can. Then open the answer and check. A question you can't answer points to the section to reread.

1. Draw the loop in the diagram at the top: from the text `ROMEO:` to one new character, and back.

   <details><summary>Answer</summary>

   Compare with the diagram. The parts people most often drop are the return arrow (the new id is appended and the whole sequence goes through again) and the step that keeps only the last position's scores.

   </details>

2. Generation uses only the last position's scores. Why does the model produce 65 scores at every position?

   <details><summary>Answer</summary>

   For training. The scores at position *t* predict the token at *t* + 1, so one 128-character chunk gives 128 predictions to check against the real text, all from one pass. See [What shape comes out of the model?](#what-shape-comes-out-of-the-model)

   </details>

3. What does `generate` do with a temperature of 0.001? And with exactly 0?

   <details><summary>Answer</summary>

   At 0.001 it writes the same text as greedy decoding (`top_k=1`): dividing by a tiny number makes the gap between the best score and the rest so large that softmax gives the best character a probability of almost exactly 1. At exactly 0 the division gives infinities, softmax turns them into `nan`, and `torch.multinomial` stops with "probability tensor contains either `inf`, `nan` or element < 0". That's why the code asks for greedy decoding with `top_k=1` rather than a temperature of 0.

   </details>

4. Remove the causal mask from `causal_attention` and train. What happens to the training loss, and to the generated text?

   <details><summary>Answer</summary>

   The training loss drops close to 0, because every position can now read the very character it's asked to predict, one position ahead. In a short run (300 steps, 64-character chunks) the loss reached 0.04, against 1.98 with the mask. Generation then fails: when writing, the next character doesn't exist yet, so there is nothing to copy. In that run, greedy decoding after `ROMEO:` wrote nothing but newlines.

   </details>

5. Without RoPE, shuffle the tokens before the last one. Does attention's output at the last position change?

   <details><summary>Answer</summary>

   No. The last position's output is a weighted average of the earlier values, and both the weights and the values move with their tokens, so shuffling only reorders the terms of the sum. Attention alone sees a bag of tokens, not a sequence. RoPE rotates each query and key by its position, so after a shuffle the scores change.

   </details>

6. An untrained model with a 1,000-character vocabulary: roughly what loss? With a 1-character vocabulary?

   <details><summary>Answer</summary>

   About ln 1000 = 6.91, since a model that knows nothing spreads its probability over all 1,000 characters. With one character the loss is exactly 0: the only choice is always right, so there is nothing to learn. See [How wrong is an untrained model?](#how-wrong-is-an-untrained-model)

   </details>
