# Glossary

```{glossary}
attention
  The step where a position gathers information from earlier positions. Each position makes a query, and each earlier position offers a key and a value; the output is the average of the values, weighted by how well the query matches each key (a softmax over query · key scores).

balance loss
  An extra training loss for a mixture of experts that is smallest when tokens are spread evenly across experts. Without it the router tends to send nearly every token to a few experts, and the others never learn.

BPE
  Byte-pair encoding: a tokenizer that starts from single bytes and repeatedly merges the most frequent adjacent pair into a new token, until the vocabulary reaches a set size (about 100,000 in current models). Common words become one token.

causal mask
  The rule that a position may attend only to itself and earlier positions. It's applied by setting the scores for later positions to minus infinity before the softmax, so their weights are exactly zero.

cross-entropy loss
  How wrong the model's scores are: minus the log of the probability it gave to the token that really came next, averaged over positions. Guessing uniformly over V tokens gives ln V.

delta rule
  A way to update a state used as a key-value memory: read what the state returns for key k, compare it with the wanted value v, and move the state by the difference times a learning rate. It overwrites old associations instead of only adding to them.

embedding
  The table that turns a token id into a vector: row i is the starting description of token i. It's learned like any other weight.

feed-forward
  The part of a layer that processes each position on its own: expand the vector to a wider size, apply a non-linear function, shrink it back.

Gated DeltaNet
  A linear-attention layer whose state decays each step by a learned, token-dependent gate and is updated by the delta rule. Used in Qwen3-Next and Qwen3.5.

GGUF
  llama.cpp's file format: metadata keys, the tokenizer and every tensor in one file, named so llama.cpp's loader for an architecture can find them.

greedy decoding
  Generating by always taking the single highest-scoring token. The output is the same on every run.

grouped-query attention
  Attention with fewer key/value heads than query heads; each key/value head is shared by a group of query heads. It shrinks the KV cache by the group size.

head
  One independent attention computation inside a layer, with its own queries, keys and values on a slice of the vector. Several heads let a layer attend to several things at once.

inference engine
  A program that runs a trained model to generate text, optimized for speed and memory rather than training. llama.cpp, vLLM and Ollama are examples.

KV cache
  The keys and values of every earlier position, kept while generating so each new token computes only its own. It grows by one entry per layer per token.

LayerNorm
  Normalization that subtracts each vector's mean, divides by its standard deviation, then applies a learned scale and bias. Used by GPT-2 and RWKV.

linear attention
  Attention rewritten so a fixed-size state summarizes all earlier keys and values, instead of keeping each one. Memory stays constant, but the model can no longer look up an exact earlier token.

logits
  The model's raw scores, one per vocabulary entry. Softmax turns them into probabilities; higher means more likely.

mixture of experts
  A feed-forward layer split into several experts, with a router that sends each token to only a few of them. Parameters grow with the number of experts; compute per token grows only with the number chosen.

model
  A calculation with many adjustable numbers, its weights (also called parameters). A language model takes text and gives a score to every possible next token. Training sets the weights; generating text leaves them unchanged.

QK-norm
  Normalizing each head's query and key vectors before computing attention scores, which keeps the scores from growing during training.

recurrent
  Processing a sequence one step at a time while carrying a state forward, as an RNN does. A recurrent model's memory while generating doesn't grow with the text.

residual
  Adding a sublayer's output back to its input, x + f(x), so the sublayer learns a correction and the original signal passes through unchanged.

RMSNorm
  Normalization that divides each vector by its root mean square, then applies a learned scale. Cheaper than LayerNorm and used by most current models.

RoPE
  Rotary position embedding: rotate pairs of numbers in each query and key by an angle proportional to the position. The match between two positions then depends on their distance.

router
  The small linear layer in a mixture of experts that scores the experts for each token; the top-scoring few process the token.

state
  What a recurrent layer carries from one token to the next: a fixed-size matrix per head that summarizes everything seen so far.

state-space model
  A recurrent layer, from control theory, whose state is decayed and written to at each step by input-dependent amounts. Mamba is the best-known example.

SwiGLU
  A feed-forward variant with two input projections: one goes through SiLU and gates the other by multiplying. GeGLU is the same with GELU.

temperature
  A number the scores are divided by before sampling. Below 1 makes the likeliest tokens likelier; above 1 flattens the choice.

tied embeddings
  Using the embedding table again as the output layer, so a token is scored by the same vector that describes it on input. Saves vocabulary × width parameters.

token
  The unit a model reads and predicts. Here each character is one token; most models use BPE tokens, often whole words.

token shift
  RWKV's way of mixing each position's input with the previous position's, by a learned per-channel amount, before computing anything else.

top-k
  Sampling only among the k highest-scoring tokens, so unlikely tokens can never be drawn.

validation loss
  The loss on text held out from training. It shows how well the model handles text it hasn't seen.

vocabulary
  The fixed list of tokens a model knows. A token id is a position in this list.
```
