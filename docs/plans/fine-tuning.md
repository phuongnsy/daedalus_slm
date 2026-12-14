# Fine-tuning

## Goal

Show how a trained model is adapted to new text or a new task, and what it costs. Today every model here is trained once, from random weights, on one text.

## Open question: which kind

The three kinds lead to different code. The choice is still open.

| Kind | What it shows | How we'd know it worked |
|---|---|---|
| Continue training on new text: start from the Shakespeare checkpoint, train on another author at a lower learning rate | Adapting to new text, and forgetting the old: loss on Shakespeare goes up | Validation loss on both texts, before and after |
| LoRA: freeze the model, train small low-rank matrices added to some weights | Why fine-tuning can be cheap: a few percent of the parameters train | The same two losses, plus the count of trained parameters. llama.cpp loads LoRA adapters (`--lora`), so `test-export` can cover them |
| Instruction tuning: train on prompt and response pairs, with the loss only on the response | How a base model becomes an assistant | The model answers in the trained format. The front page currently lists this as out of scope, so that list would change |

## Constraint: the vocabulary

The tokenizer has one token per character, built from the training text. A fine-tuning text may only use characters already in the vocabulary, or `CharTokenizer.encode` refuses it. Either pick fine-tuning text that fits, or build the vocabulary from both texts before the first training run.

## Steps

- [ ] Choose the kind, and the fine-tuning text.
- [ ] Add a script that starts from `out/<arch>.pt` instead of random weights.
- [ ] Measure validation loss on both texts, before and after.
- [ ] Export the result and check it against llama.cpp.
- [ ] A docs page that walks through it, with check-yourself questions.
