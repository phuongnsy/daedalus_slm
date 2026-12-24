// Generation, one letter at a time, with every number the sampling step uses.

import { api } from "../api.js";
import { code, fmt, h, hbars, inkOn, lede, pct, seq, series, show, tiles } from "../viz.js";

export default {
  async render(main, app, signal) {
    const source = app.effectiveSource;
    main.append(h("h1", {}, "Writing"));
    main.append(lede(
      "The model only ever guesses one next letter. To write, pick a letter from its guesses, stick it on the end, and ask again.",
      ["LanguageModel.generate in daedalus_slm/layers.py: run the model on the last ", app.info.config.context, " letters, take the last position's scores, divide by the temperature, keep the top k, turn them into probabilities with softmax, and draw one. Here with the ", source, " ", app.arch, "."],
    ));

    const prompt = h("textarea", { rows: 2, "aria-label": "Starting text" }, localStorage.getItem("wprompt") || app.status.prompt);
    const temp = h("input", { type: "range", min: 0.05, max: 2, step: 0.05, value: localStorage.getItem("temp") || 0.8 });
    const topk = h("input", { type: "range", min: 1, max: app.info.config.vocab_size, step: 1, value: localStorage.getItem("topk") || 20 });
    const tOut = h("output", {}, temp.value), kOut = h("output", {}, topk.value);
    const nextBtn = h("button", { class: "btn", type: "button" }, "Next letter");
    const playBtn = h("button", { class: "btn ghost", type: "button" }, "Play");
    const fastBtn = h("button", { class: "btn ghost", type: "button" }, "Write 300 at once");
    const resetBtn = h("button", { class: "btn ghost", type: "button" }, "Start over");
    const stick = h("div"), pipe = h("div"), err = h("p");
    main.append(h("div", { class: "card" },
      h("label", { class: "field" }, "Starting text (the prompt)", prompt),
      h("div", { class: "row", style: { marginTop: "12px", gap: "24px" } },
        h("label", { class: "field" }, h("span", {}, "Temperature ", tOut, " — low: safe and repetitive, high: wild"), temp),
        h("label", { class: "field" }, h("span", {}, "Top-k ", kOut, " — only the k best letters may be picked"), topk),
      ),
      h("div", { class: "row", style: { marginTop: "12px" } }, nextBtn, playBtn, fastBtn, resetBtn),
      err,
    ));
    main.append(h("div", { class: "card" }, h("h2", {}, "The text so far"), h("p", { class: "muted small" }, "Blue-edged tiles are the ones the model wrote. Faded tiles have slid out of the model's view (it sees the last " + app.info.config.context + " letters)."), stick));
    main.append(pipe);

    // Letters, not JavaScript string units: an emoji is one letter to the model but two units here.
    const C = app.info.config.context;
    let text = [...prompt.value], promptLen = text.length;
    const drawStick = (fresh) => {
      const windowStart = Math.max(0, text.length - C);
      stick.replaceChildren(tiles(text.map((ch) => ({ ch, id: null })), {
        small: true, noId: true,
        dim: (k) => k < windowStart,
        fresh: (k) => fresh && k === text.length - 1,
      }));
      stick.querySelectorAll(".tile").forEach((t, k) => { if (k >= promptLen) t.style.borderColor = "var(--accent)"; });
    };
    const reset = () => { stop(); text = [...prompt.value]; promptLen = text.length; pipe.replaceChildren(); err.textContent = ""; drawStick(false); };
    // The model reads only the last C letters, so only those are sent: the text can grow past what one request may carry.
    const params = () => ({ arch: app.arch, source, temperature: +temp.value, top_k: +topk.value, text: text.slice(-C).join("") });

    let playing = false, busy = false, timer = null;
    async function step() {
      if (busy) return false; // one letter at a time: two answers at once would both add a letter
      busy = true;
      try {
        const d = await api("/api/generate/step", params());
        err.textContent = "";
        text.push(d.char);
        drawStick(true);
        pipe.replaceChildren(pipeline(d, +temp.value, +topk.value));
        return true;
      } catch (e) {
        if (!signal.aborted) { err.textContent = e.message; err.className = "error"; }
        stop();
        return false;
      } finally { busy = false; }
    }
    function stop() { playing = false; clearTimeout(timer); playBtn.textContent = "Play"; }
    signal.addEventListener("abort", stop);
    // Pause can come while a step waits for the server, so check again once it answers.
    const loop = async () => { if (playing && await step() && playing) timer = setTimeout(loop, 650); };

    nextBtn.onclick = () => { stop(); step(); };
    playBtn.onclick = () => { if (playing) { stop(); return; } playBtn.textContent = "Pause"; playing = true; loop(); };
    fastBtn.onclick = async () => {
      stop(); fastBtn.disabled = true;
      try {
        const sent = params();
        const r = await api("/api/generate", { ...sent, n: 300 });
        text.push(...[...r.text].slice([...sent.text].length));
        drawStick(false); pipe.replaceChildren(h("p", { class: "card muted" }, "Wrote 300 letters in one go, the same loop without the pictures. Press Next letter to see the next step."));
      } catch (e) { if (!signal.aborted) { err.textContent = e.message; err.className = "error"; } }
      fastBtn.disabled = false;
    };
    resetBtn.onclick = reset;
    prompt.addEventListener("change", () => { localStorage.setItem("wprompt", prompt.value); reset(); });
    for (const [el, out, key] of [[temp, tOut, "temp"], [topk, kOut, "topk"]]) {
      el.addEventListener("input", () => { out.textContent = el.value; localStorage.setItem(key, el.value); });
    }
    reset();
  },
};

function pipeline(d, temperature, k) {
  const V = d.vocab.length, N = 12;
  const order = [...Array(V).keys()].sort((a, b) => d.logits[b] - d.logits[a]);
  const top = order.slice(0, N);
  const lab = (i) => show(d.vocab[i]);
  const rest = V - N;
  const maxL = Math.max(...top.map((i) => Math.abs(d.logits[i])));
  const maxS = Math.max(...top.map((i) => Math.abs(d.scaled[i])));
  const cell = (title, eli5, real, chart) => h("div", { class: "card" }, h("h3", {}, title), h("p", { class: "small" }, eli5), h("p", { class: "muted small" }, real), chart);
  const pickColor = (i) => (i === d.pick ? series(1) : series(0));
  const kept = order.filter((i) => d.kept[i]);
  const keptMass = kept.map((i) => d.probs[i]);

  // The dice: the kept letters' probabilities laid end to end on a ruler from 0 to 1.
  const ruler = h("div", { class: "dice", role: "img", "aria-label": `random number ${d.u.toFixed(3)} lands on "${lab(d.pick)}"` });
  kept.forEach((i, n) => {
    const w = keptMass[n] * 100;
    const seg = h("div", { style: { width: `${w}%`, background: i === d.pick ? series(1) : seq(0.25 + 0.5 * (n % 2)), color: i === d.pick ? "#0b0b0b" : inkOn(0.25 + 0.5 * (n % 2)) } }, w > 4 ? lab(i) : "");
    seg.title = `"${lab(i)}": ${pct(d.probs[i])}`;
    ruler.append(seg);
  });
  ruler.append(h("span", { class: "pin", style: { left: `${d.u * 100}%` } }));

  return h("div", {},
    h("p", { class: "legend", style: { marginBottom: "8px" } }, h("span", {}, h("span", { class: "sw", style: { background: series(1), height: "10px" } }), `the letter picked: "${lab(d.pick)}"`), h("span", {}, h("span", { class: "sw", style: { background: series(0), height: "10px" } }), "the others")),
    h("div", { class: "pipe" },
      cell("1. Scores", "The model scores every letter. These are its top 12.", ["raw ", code("logits"), ` for the last position; ${rest} more not shown.`],
        hbars(top.map((i) => ({ label: lab(i), value: d.logits[i], color: pickColor(i) })), { width: 230, labelW: 26, max: maxL })),
      cell(`2. ÷ ${temperature}`, temperature < 1 ? "Dividing by less than 1 stretches the gaps: the favourite pulls further ahead." : temperature > 1 ? "Dividing by more than 1 squashes the gaps: long shots get a better chance." : "Temperature 1 leaves the scores as they are.", "scores / temperature",
        hbars(top.map((i) => ({ label: lab(i), value: d.scaled[i], color: pickColor(i) })), { width: 230, labelW: 26, max: maxS })),
      cell(`3. Keep the top ${k}`, `Only the ${k} best may be picked; the rest are crossed out, so one silly letter can't sneak in.`, `${V - kept.length} letters set to −∞`,
        hbars(top.map((i) => ({ label: lab(i), value: d.scaled[i], color: pickColor(i), faded: !d.kept[i], text: d.kept[i] ? fmt(d.scaled[i]) : "cut" })), { width: 230, labelW: 26, max: maxS })),
      cell("4. Probabilities", "Softmax turns the kept scores into chances that add up to 100%.", "exp(score) / sum of exp(scores)",
        hbars(top.map((i) => ({ label: lab(i), value: d.probs[i], text: pct(d.probs[i]), color: pickColor(i), faded: !d.kept[i] })), { width: 230, labelW: 26, max: 1 })),
    ),
    h("div", { class: "card", style: { marginTop: "14px" } },
      h("h3", {}, "5. Roll the dice"),
      h("p", {}, `Lay the chances end to end on a ruler from 0 to 1 and throw a dart: it landed at ${d.u.toFixed(3)}, on "${lab(d.pick)}" (${pct(d.probs[d.pick])}). Bigger chance, wider slice, more likely to be hit.`),
      ruler,
      h("p", { class: "muted small", style: { marginTop: "14px" } }, ["So the same prompt can continue differently every time. With top-k 1 there is one slice and the model always writes the same thing (greedy decoding, what the llama.cpp check uses). Then ", code(`"${lab(d.pick)}"`), " goes on the end and the whole loop runs again."]),
    ),
  );
}
