// What a model is: text in, a guess for the next letter out, before and after training.

import { api, arr } from "../api.js";
import { fmt, h, hbars, lede, pct, series, show, strip, tiles } from "../viz.js";

export default {
  async render(main, app) {
    const { info, status } = app;
    const weights = info.params.toLocaleString(), V = info.config.vocab_size;
    main.append(h("h1", {}, "What is a language model?"));
    main.append(lede(
      "A language model is a guessing machine. You give it some text, and it guesses the next letter. That is the only thing it can do.",
      [`Inside is one long calculation with ${weights} adjustable numbers, called weights. Your text goes in as numbers, gets multiplied and added with the weights, and out comes a score for each of the ${V} characters it knows. Nobody writes rules into it: training finds the weights.`],
    ));

    const demo = h("div", { class: "card" }, h("h2", {}, "Try the machine"));
    main.append(demo);

    const part = (title, text) => h("div", { class: "card" }, h("h3", {}, title), h("p", { class: "small" }, text));
    main.append(h("div", { class: "card" },
      h("h2", {}, "What it's made of"),
      h("div", { class: "pipe", style: { marginTop: "10px" } },
        part("The plan", `How the calculation is arranged, called the architecture. People design it. The ${status.archs.length} names at the top of this page are ${status.archs.length} different plans; you picked ${info.name}.`),
        part("The weights", `${weights} numbers, like knobs on a machine. They start out random. Training turns each one a tiny bit, thousands of times, until the guesses get good.`),
        part("The alphabet", `The ${V} characters it can read and write, called the vocabulary. They come from the dataset, so it can't write a character that isn't in there.`),
      ),
    ));
    main.append(h("div", { class: "card" },
      h("h2", {}, "What it isn't"),
      h("ul", { class: "steps" },
        h("li", {}, h("b", {}, "Not a search engine. "), "It doesn't look anything up. All it has is its weights."),
        h("li", {}, h("b", {}, "Not learning while you use it. "), "The weights change only during training. What you type here teaches it nothing."),
        h("li", {}, h("b", {}, "Not a different kind of thing from the big ones. "), "Large language models do the same job, guessing what comes next. They have billions of weights and read far more text."),
      ),
      h("a", { class: "btn", href: "#text" }, "Next: the dataset it learns from"),
    ));

    if (!status.data) {
      demo.append(h("p", {}, "The machine needs a dataset first, because its alphabet comes from there. Get one on the next page, then come back."));
      return;
    }

    const box = h("textarea", { rows: 2, maxlength: 1000, "aria-label": "Text to give the model" });
    const another = h("button", { class: "btn ghost", type: "button" }, "Try another piece of the dataset");
    const out = h("div");
    const step = h("div", { class: "card" });
    demo.after(step);
    demo.append(
      h("p", { class: "muted" }, "Type anything, or take a piece of the dataset. Both machines below get the same text and have the same plan. Only their weights differ."),
      h("label", { class: "field" }, "What goes in", box),
      h("div", { class: "row", style: { margin: "10px 0 14px" } }, another),
      out,
    );

    let real = null, latest = 0; // real: the letter that really came next, when the text is from the dataset
    async function guess() {
      const mine = ++latest, text = box.value;
      if (!text) { out.replaceChildren(h("p", { class: "muted" }, "Type at least one letter.")); return; }
      const ask = (source) => api("/api/generate/step", { arch: app.arch, source, text, temperature: 1, top_k: V });
      const last = api("/api/last-step", { arch: app.arch, source: info.trained ? "trained" : "untrained", text: [...text].slice(-info.config.context).join("") });
      try {
        const [before, after, inside] = await Promise.all([ask("untrained"), info.trained ? ask("trained") : null, last]);
        if (mine !== latest) return; // a newer text is on its way
        lastStep(step, inside, info, text);
        out.replaceChildren(
          h("div", { class: "machines" },
            machine("Before training", "Random weights.", text, before, real),
            after ? machine("After training", `Weights from out/${info.name}.pt.`, text, after, real)
              : h("div", { class: "machine" }, h("h3", {}, "After training"), h("p", { class: "small" }, `${info.name} isn't trained on this dataset yet, so there's nothing to compare.`), h("a", { class: "btn", href: "#train" }, "Go to Training")),
          ),
          h("p", { class: "small", style: { marginTop: "12px" } }, real === null ? "" : `In the dataset, the next letter really is "${show(real)}" (orange). `,
            "Before training, every letter gets a similar small chance. Training is what turns the same machine into a good guesser."),
        );
      } catch (e) { if (mine === latest) out.replaceChildren(h("p", { class: "error" }, e.message)); }
    }
    async function take(start, length) {
      const r = await api(`/api/dataset/text?start=${start}&length=${length + 1}`);
      const chars = [...r.text]; // letters, as the server counts them, not UTF-16 units
      const text = chars.slice(0, length).join("");
      real = chars[length] ?? null;
      box.defaultValue = text; // not typed by the reader, so a page update may replace it
      box.value = text;
      await guess();
    }
    let wait;
    box.addEventListener("input", () => { real = null; clearTimeout(wait); wait = setTimeout(guess, 250); });
    const { total } = await api("/api/dataset/text?start=0&length=1");
    another.onclick = () => take(Math.floor(Math.random() * (total - 60)), 30);
    await take(0, 12);
  },
};

// The output layer's multiply-and-add for one character, with the model's real numbers. Every
// model ends this way: score c = sum over i of vector[i] * weight[c, i] (checked in tests/test_ui.py).
function lastStep(card, d, info, text, chosen) {
  const vec = arr(d.vector).v, W = arr(d.weights).v, D = vec.length, V = d.vocab.length;
  const best = d.scores.map((x, i) => [x, i]).sort((a, b) => b[0] - a[0]).slice(0, 5).map(([, i]) => i);
  const c = chosen ?? best[0], ch = `"${show(d.vocab[c])}"`;
  const row = W.subarray(c * D, (c + 1) * D), prod = vec.map((x, i) => x * row[i]);
  const total = prod.reduce((a, b) => a + b, 0);
  // Write out the pairs that move the score most, in column order; the rest go in one subtotal.
  const shown = [...prod.keys()].sort((a, b) => Math.abs(prod[b]) - Math.abs(prod[a])).slice(0, 5).sort((a, b) => a - b);
  const others = total - shown.reduce((a, i) => a + prod[i], 0);
  const rows = [
    [`The ${D} numbers it worked out from your text`, vec, (i) => `number ${i + 1} of ${D}: ${fmt(vec[i], 3)}`],
    [`× the ${D} weights for ${ch}`, row, (i) => `weight ${i + 1} for ${ch}: ${fmt(row[i], 3)}`],
    ["= each pair multiplied", prod, (i) => `${fmt(vec[i], 3)} × ${fmt(row[i], 3)} = ${fmt(prod[i], 3)}`],
  ];
  const pairs = shown.map((i) => h("tr", {}, h("td", { class: "muted" }, `#${i + 1}`), h("td", {}, fmt(vec[i], 2)), h("td", {}, "×"), h("td", {}, fmt(row[i], 2)), h("td", {}, "="), h("td", {}, fmt(prod[i], 2))));
  const params = info.params.toLocaleString(), here = V * D, rest = info.params - here;
  card.replaceChildren(
    h("h2", {}, "Multiplied and added, with the real numbers"),
    h("p", {}, "Every step inside the model is the same move: multiply each number by its own weight, then add up the results. Here is the last step, for the end of your text. It makes the score for one character."),
    h("div", { class: "row", style: { margin: "10px 0 14px" } }, h("span", { class: "muted small" }, "The score for:"),
      best.map((i) => h("button", { class: "chip", type: "button", "aria-pressed": String(i === c), onclick: () => lastStep(card, d, info, text, i) }, show(d.vocab[i])))),
    h("div", { class: "mult" }, rows.flatMap(([label, v, tipText]) => [h("span", { class: "small" }, label), strip(v, tipText, shown)])),
    h("p", { class: "muted small" }, "Red is above zero and blue below; the deeper, the bigger. In the bottom row, red pairs push the score up and blue pairs pull it down. Point at a column to see its numbers. The outlined columns move the score most; here they are written out:"),
    h("table", { class: "nums sum", "aria-label": `The sum for ${ch}` },
      pairs,
      h("tr", {}, h("td", { colspan: 5, class: "muted" }, `the other ${D - shown.length} pairs`), h("td", {}, fmt(others, 2))),
      h("tr", { class: "total" }, h("td", { colspan: 5 }, "added up"), h("td", {}, fmt(total, 2))),
    ),
    h("p", {}, `${fmt(total, 2)} is the score for ${ch}. ${d.vocab.length} characters each have their own ${D} weights, so the same ${D} numbers give ${V} scores, and the highest is the best guess. That is ${V} × ${D} = ${here.toLocaleString()} weights in this step${d.tied ? ", the same ones that turn each letter into numbers at the start" : ""}. The other ${rest.toLocaleString()} of the ${params} weights do the same multiply-and-add, over and over, in the steps before it: they turn your text into these ${D} numbers.`),
    h("p", { class: "muted small" }, info.trained ? `Weights from out/${info.name}.pt.` : `${info.name} isn't trained yet, so these are its random starting weights.`),
  );
}

// One machine: the end of the text, and the five letters it finds most likely to come next.
function machine(title, weights, text, d, real) {
  const top = d.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  const tail = [...text].slice(-12);
  return h("div", { class: "machine" },
    h("h3", {}, title), h("p", { class: "muted small" }, weights),
    h("div", { class: "row", style: { gap: "8px", margin: "8px 0" } },
      tiles(tail.map((ch) => ({ ch, id: null })), { small: true, noId: true }),
      h("span", { "aria-hidden": "true" }, "→"), h("span", { class: "guess" }, show(d.vocab[top[0][1]])),
    ),
    h("p", { class: "small" }, "Its five best guesses for the next letter:"),
    hbars(top.map(([p, i]) => ({ label: show(d.vocab[i]), value: p, text: pct(p), color: d.vocab[i] === real ? series(1) : series(0) })), { width: 320, labelW: 26, max: 1, label: `${title}: the five most likely next letters` }),
  );
}
