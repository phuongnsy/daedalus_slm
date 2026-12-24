// The tokenizer, one id per character.

import { api } from "../api.js";
import { code, h, lede, show, tiles } from "../viz.js";

export default {
  async render(main, app) {
    main.append(h("h1", {}, "Letters to numbers"));
    main.append(lede(
      "A computer can only do sums, so every character gets a number, like a locker number. The model only ever sees the numbers.",
      ["CharTokenizer (daedalus_slm/tokenizer.py) sorts the dataset's distinct characters and numbers them from 0. ", code("encode"), " turns text into ids, ", code("decode"), " turns ids back into text, and a character the dataset never contains is refused rather than guessed."],
    ));

    const example = app.status.dataset === "input.txt" ? "ROMEO: What, ho!" : app.status.prompt;
    const input = h("input", { type: "text", value: example, "aria-label": "Text to turn into numbers", maxlength: 200 });
    const out = h("div");
    let asked = 0;
    const update = async () => {
      const me = ++asked; // typing fast sends several; only the answer to the latest may draw
      const r = await api("/api/tokenize", { text: input.value });
      if (me !== asked) return;
      out.replaceChildren(
        tiles(r.tokens, { tip: (i) => `"${show(r.tokens[i].ch)}" is token ${r.tokens[i].id ?? "— not in the dataset"}` }),
        h("p", { class: "mono", style: { marginTop: "12px" } }, `[${r.tokens.map((t) => t.id ?? "?").join(", ")}]`),
        r.unknown.length ? h("p", { class: "error" }, `Not in the dataset, so the model can't read: ${r.unknown.map((c) => JSON.stringify(c)).join(" ")}`) : h("p", { class: "muted small" }, "That list of numbers is all the model gets."),
      );
    };
    input.addEventListener("input", update);
    main.append(h("div", { class: "card" }, h("h2", {}, "Type something"), h("div", { class: "row", style: { margin: "8px 0 14px" } }, input), out));
    await update();

    const d = await api("/api/data");
    main.append(h("div", { class: "card" },
      h("h2", {}, `The whole vocabulary: ${d.vocab.length} tokens`),
      h("p", { class: "muted" }, "Sorted, so the same dataset always gives the same numbers: newline is 0, space is 1. Big models use about 100,000 tokens that are often whole words; one per character keeps every step here easy to follow."),
      tiles(d.vocab, { tip: (i) => `id ${d.vocab[i].id}: "${show(d.vocab[i].ch)}", ${d.vocab[i].count.toLocaleString()} times in the dataset` }),
    ));
  },
};
