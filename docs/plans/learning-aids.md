# Learning aids for the docs

## Goal

A reader who closes a page can explain its mechanism and predict its outputs. Feeling that a page was clear doesn't count: a lucid explanation makes a hard idea feel simple whether or not the reader could rebuild it (*Make It Stick*, "Avoid Illusions of Knowing"). So each aid has to make the reader do something: predict, recall, or step through state.

## Steps

In order of expected value:

- [x] A diagram of the generation loop on [How a language model writes text](../how-it-works.md). A figure earns its place when the reader would otherwise hold many details in mind at once (*How to Solve It*, "Figures"), and the whole pipeline is that case.
- [x] Check-yourself questions with folded answers at the end of that page, each answer checked against the code.
- [ ] Temperature and top-k sliders over the trained `llama`'s real scores for the character after `ROMEO:`. The reader guesses first ("the top character's probability at temperature 0.3?"), then moves the slider. `tests/test_docs.py` regenerates the scores.
- [ ] A delta-rule step-through with Next and Back: write key-value pairs into a small state, then rewrite a key and watch the old value go. The reader predicts the next state before each step. Include the case with the delta term off, where the state only adds up and an old value is never removed.
- [ ] A diagram comparing the architectures' layer stacks, with what each layer keeps in memory while generating, next to the memory table on [The eight architectures](../architectures.md).
- [ ] One analogy per recurrent model, with where it breaks. For example, the delta-rule state works like a dictionary that overwrites a key, except that its lookups are approximate and keys overlap.
- [ ] A page listing every widget built and every idea rejected, with the rule it failed.
- [ ] Check-yourself questions on the other pages.

Rejected so far: an attention heatmap (a static figure teaches as much), a tokenizer playground (each step is a one-character lookup), and a RoPE animation (it needs a simulator bigger than the idea).

## How we'll know it's done

- **A reader, closed book.** Someone reads a page once, closes it, answers its check-yourself questions on paper, then checks. Repeated after about a week and three weeks. Each place they stall points to a sentence or figure to fix.
- **Deletion test, per aid.** Remove it and ask whether the page's questions are still as answerable. It's decoration if it answers no question on the page, restates the text without adding structure, plays without asking for a prediction, or shows numbers the code didn't produce.
- **The build stays honest.** `tests/test_docs.py` regenerates every number a widget shows, each widget reads with JavaScript off and works in light and dark themes, and every diagram is rendered and looked at.
- **A fresh-reader subagent** catches unclear or contradictory text. It can't measure learning (it doesn't forget between reading and answering) or see images (it gets their alt text), so it checks the text only.
