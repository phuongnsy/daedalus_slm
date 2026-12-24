// One guess, followed from the letters to the answer, with the numbers each stage really made.
// Each step shows one plain picture; the rest is folded under "Show all the numbers".

import { api, arr, slice2 } from "../api.js";
import { block, code, fmt, h, hbars, heatmap, inkOn, lede, pct, seq, series, show, stepper, tiles } from "../viz.js";

// What each kind of layer does, for a five-year-old and for real.
const KINDS = {
  attention: [
    "Each letter looks back at the letters before it, copies a little from the ones that help, and writes it in its own notes. Then it thinks about its notes for a moment.",
    "Each position makes a query, a key and a value per head. The weights are softmax(query · key / √head_size), with later positions masked out, so each row sums to 1 and never looks ahead. The layer adds the weighted values to its input, then adds a feed-forward network's output.",
  ],
  local: [
    "Like attention, but each letter may only look back at the last few letters, so memory stays small however long the text gets.",
    "A sliding window: positions further back than the window are masked out like the future. Every other layer is global and sees everything.",
  ],
  gated: [
    "Attention, with a dimmer switch on each output number that the layer learns to turn up or down.",
    "Qwen3.5's full-attention layer: the query projection also makes a gate, and the output is multiplied by sigmoid(gate). RoPE rotates only the first 8 of each head's 32 numbers.",
  ],
  experts: [
    "Attention first. Then, instead of one helper network, there are 8 specialists, and a receptionist picks each letter's best 2. Only their answers count.",
    "The router scores the 8 experts with a softmax; the top 2 outputs are mixed by their renormalized scores and the rest get weight 0, so each letter's answer comes from a quarter of the feed-forward weights. (This code runs every expert and multiplies the others by 0, which is simpler at this size and gives the same result.) A balance loss in training keeps the router from sending everything to a favourite.",
  ],
  mamba: [
    "No looking back at all. The layer carries a notebook of fixed size; each letter writes into it, and older writing slowly fades. The notebook never grows, however long the text.",
    "Per head, a state S (64 × 128) is updated at each token: S = exp(dt·A)·S + dt·x·Bᵀ, and read with y = S·C + D·x. dt (how hard this token writes) and B, C depend on the token. Unrolled, it equals attention with a fading mask instead of a softmax: the mixing matrix below.",
  ],
  delta: [
    "A notebook that files values under keys. Before writing something new under a key, it rubs out what was already filed there, so the notebook stays tidy instead of piling up. Old writing also fades.",
    "The delta rule. Per head, a state S is updated at each token: S = S·(diag(w) + a·bᵀ) + v·kᵀ. w decays the old state, the a·bᵀ term reads what S holds along the key and removes it, and v·kᵀ writes the new value. The output reads the state with r (or q).",
  ],
};
function kindOf(kind) {
  if (kind.startsWith("local")) return "local";
  if (kind === "gated attention") return "gated";
  if (kind === "attention + experts") return "experts";
  if (kind.startsWith("Mamba")) return "mamba";
  if (kind.startsWith("RWKV") || kind === "Gated DeltaNet") return "delta";
  return "attention";
}

// Words cut short, so the right next letter is easy to see. On the first, all eight models trained
// on Tiny Shakespeare start with a wrong guess and end on the right one.
const SHAKESPEARE = ["I will not spea", "Give me thy han", "God save the k"];
// For another dataset: its own first line, cut short by one letter.
const examples = (status) => status.dataset === "input.txt" ? SHAKESPEARE : [[...status.prompt].slice(0, -1).join("") || status.prompt];

// Measured: llama with dim changed and ffn_dim = 3 × dim, 1,500 steps on Tiny Shakespeare.
const WIDTHS = [[8, 4_440, 2.49], [16, 15_536, 2.11], [32, 57_696, 1.9], [64, 221_888, 1.68], [128, 869_760, 1.58], [256, 3_443_456, 1.54]];

// The parts a layer is built from, by module class (probe.layer_steps): a name, a few words, what it
// does for a five-year-old and for real. c is the model's config.
const NORM = ["Norm", "evens out the sizes", "Turns the numbers to a steady volume, so none gets so loud it drowns out the rest, or so quiet it's lost. What they say stays the same."];
const FFN = ["Feed-forward", "works on this letter alone", "Each letter thinks on its own, without looking at the others. Its numbers are spread out wider, squashed, and folded back. Most of what the model knows about spelling and words is kept in these weights."];
const NOTEBOOK = ["Notebook", "writes, fades, reads", "Instead of looking back at every letter, the layer keeps a notebook of fixed size. Each letter writes into it, older writing slowly fades, and each letter reads back what it needs. Its rows fill in one at a time, because each letter writes after the one before. (The code works out all the rows at once, in chunks, with the same result.)"];
const SEQUENTIAL = new Set(["Mixer", "TimeMix", "GatedDeltaNet"]); // written letter by letter
const LOOKS_BACK = new Set(["Attention", "GatedAttention"]);
const PARTS = {
  RMSNorm: [...NORM, () => "RMSNorm: divide by the numbers' root mean square, then multiply each by a learned weight."],
  LayerNorm: [...NORM, () => "LayerNorm: subtract the mean, divide by the spread, then a learned scale and shift."],
  Attention: ["Attention", "looks back at earlier letters", "The only part where letters see each other. Each letter asks the letters before it \"who has something for me?\" and copies a mix of their numbers, mostly from the ones that answer best. The triangle shows who reads whom: each row is a letter reading, each column a letter read. It's empty above the diagonal because no letter reads ahead.",
    (c) => `Per head: query · key scores, a softmax over the letters so far, then the weighted average of their values. ${c.n_heads ?? ""} heads look for different things at once.`],
  GatedAttention: ["Attention", "looks back, with a dimmer", "Attention, and then a dimmer switch on each number it hands on, which the layer learns to turn up or down.", () => "Attention whose output is multiplied by sigmoid(gate)."],
  SwiGLU: [...FFN, (c) => `Widen ${c.dim} numbers to ${c.ffn_dim}, let one half gate the other, then narrow back to ${c.dim}.`],
  ChannelMix: [...FFN, (c) => `Widen ${c.dim} numbers to ${c.ffn_dim}, square the positive ones, then narrow back to ${c.dim}.`],
  MoE: ["Experts", "asks its best specialists", "Like feed-forward, but split among specialists. A receptionist picks the best ones for this letter, and only their answers count.",
    (c) => `A router scores ${c.n_experts} small feed-forwards; the top ${c.n_active} outputs are mixed by the router's scores and the rest get weight 0.`],
  Mixer: [...NOTEBOOK, () => "Mamba-2: the state is decayed by exp(dt·A) and written with dt·x·Bᵀ at each letter, then read with C."],
  TimeMix: [...NOTEBOOK, () => "RWKV-7: the state is decayed and corrected with the delta rule at each letter, then read with r."],
  GatedDeltaNet: [NOTEBOOK[0], "rubs out, then writes", `${NOTEBOOK[2]} Before writing, it rubs out what was filed under the same key.`, () => "Gated DeltaNet: the state decays by a learned gate and is updated by the delta rule."],
  Linear: ["Weight grid", "multiply-and-add", "The move from page 1: each number it makes is every number going in times its own weight, added up.", () => "A linear layer: y = W·x + b."],
  math: ["Math", "no weights", "Plain math with no weights. In gpt2 it's GELU: negative numbers are squashed toward zero, positive ones pass.", () => "GELU(x) ≈ x · Φ(x)."],
  add: ["+ Add back", "to the total", "Adds what the part just worked out to the running total, instead of replacing it. So each part only adds a correction, and what earlier parts found is kept.", () => "The residual connection: x + f(x)."],
};

// The same kinds in two or three words, for the path at the top.
const SHORT = { attention: "looks back", local: "looks back a little", gated: "looks back", experts: "looks back, asks specialists", mamba: "keeps a notebook", delta: "keeps a notebook" };

const posLabel = (tokens, i) => `"${show(tokens[i].ch)}" (letter ${i + 1})`;

export default {
  async render(main, app) {
    const info = app.info, source = app.effectiveSource, EXAMPLES = examples(app.status);
    main.append(h("h1", {}, `Inside ${info.name}`));
    main.append(lede(
      "Let's watch the model make one guess, in slow motion. Your letters go in, pass through a row of helpers called layers, and a guess for the next letter comes out. Each helper works on the guess a little more.",
      [`These are the real numbers from one run of the ${source} ${info.name}, not a drawing. Press Next to go one step at a time.`],
    ));

    // A textarea, since a line break is a letter too. Enter runs the model; Shift+Enter starts a new line.
    const input = h("textarea", { rows: 1, class: "oneline", "aria-label": "Text to run through the model (Enter runs it, Shift+Enter adds a line break)", maxlength: info.config.context });
    input.value = localStorage.getItem("inside") || EXAMPLES[0];
    const go = h("button", { class: "btn", type: "button" }, "Run the model");
    const body = h("div");
    const doc = h("details", { class: "more" }, h("summary", {}, `For later: what makes ${info.name} different from the others`), h("pre", { class: "textout", style: { marginTop: "8px" } }, info.doc));
    main.append(h("div", { class: "card" }, h("div", { class: "row" }, input, go, h("span", { class: "muted small" }, `Type your own (up to ${info.config.context} letters; Shift+Enter for a new line), or try:`),
      EXAMPLES.map((text) => h("button", { class: "chip", type: "button", onclick: () => { input.value = text; run(); } }, text))), h("div", { style: { marginTop: "10px" } }, doc)));
    main.append(body);

    const code = api(`/api/source/${info.name}`); // the same for every run on this page
    let latest = 0;
    const run = async () => {
      if (input.value !== EXAMPLES[0]) localStorage.setItem("inside", input.value);
      else localStorage.removeItem("inside");
      const me = ++latest; // a slower answer to an earlier run must not replace a newer one
      go.disabled = true;
      try {
        const [t, src] = await Promise.all([api("/api/trace", { arch: info.name, source, text: input.value }), code]);
        if (me === latest) body.replaceChildren(view(t, info, source, src));
      } catch (e) {
        if (me === latest) body.replaceChildren(h("p", { class: "error" }, e.message));
      } finally { if (me === latest) go.disabled = false; }
    };
    go.onclick = run;
    input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); run(); } });
    await run();
  },
};

function view(t, info, source, src) {
  const T = t.tokens.length, emb = arr(t.embedding), dim = emb.shape[1], V = t.vocab.length;
  const ch = show(t.tokens[T - 1].ch);
  // Every letter's numbers as they leave a part: one row per letter, all at once.
  const H = Math.min(48, Math.max(18, T * 3));
  const letter = (r) => `"${show(t.tokens[r].ch)}" (letter ${r + 1})`;
  const numbers = (v, what = "number") => block(v, T, (r, k, x) => `${letter(r)}, ${what} ${k + 1}: ${fmt(x)}`, H);
  const logits = arr(t.logits);
  const parts = [
    { name: "Letters", sub: T > 16 ? `${T} going in, last 16 shown` : `${T} going in`, show: () => tiles(t.tokens.slice(-16), { small: true, noId: true }), render: () => lettersStep(t) },
    { name: "Numbers", sub: `${dim} per letter`, show: () => numbers(emb.v), render: () => vectorStep(t, emb, info) },
    ...t.layers.map((layer, i) => ({ name: `Layer ${i + 1}`, sub: SHORT[kindOf(layer.kind)], steps: layer.steps, attention: layer.attention && arr(layer.attention), guess: layer.lens[T - 1][0], render: () => layerStep(t, layer, i, info, source) })),
    { name: "Answer", sub: `${V} scores, the biggest wins`, show: () => block(logits.v, T, (r, k, x) => `after ${letter(r)}: score for "${show(t.vocab[k])}" ${fmt(x)}`, H), guess: t.top[T - 1][0], render: () => scoresStep(t) },
  ];
  let sp;
  const guessOf = (g) => h("div", { class: "fguess" }, g ? [h("b", {}, show(g[0])), ` ${pct(g[1])}`, h("span", { class: "pbar", style: { width: `${g[1] * 100}%` } })] : null);
  // What the part under the pointer, or the part running now, does.
  // Not a live region: during play it changes every few hundred milliseconds. The parts key below says the same once.
  const caption = h("p", { class: "caption" });
  const panel = codePanel(src, t.layers.map((l) => l.steps));
  const explain = (st) => {
    if (!st) { caption.replaceChildren(h("span", { class: "muted" }, "Point at a row to see what that part does.")); return; }
    const [label, , eli5] = PARTS[st.kind] || [st.kind, "", ""];
    caption.replaceChildren(h("span", {}, h("b", {}, label), st.kind === "add" || st.kind === "math" ? "" : [" ", h("code", {}, st.name)], `: ${eli5}`));
  };
  explain(null);
  // A layer floor shows one row, what leaves the layer, until it opens: while it runs, or when its
  // name is clicked. With every part of every layer open, the tower is several screens tall.
  const setOpen = (f, open) => {
    if (!f.classList.contains("group")) return;
    f.classList.toggle("open", open);
    f.querySelector(".fname").setAttribute("aria-expanded", String(open));
  };
  const floors = parts.map((part, i) => {
    const name = h("button", { type: "button", class: "fname", "aria-expanded": part.steps ? "false" : undefined, onclick: part.steps ? (e) => setOpen(e.currentTarget.closest(".floor"), e.currentTarget.getAttribute("aria-expanded") !== "true") : undefined },
      h("b", {}, part.name), h("span", { class: "muted" }, part.sub), part.steps ? h("span", { class: "fparts" }, `${part.steps.length} parts`) : null);
    if (!part.steps) return h("div", { class: "floor", onclick: () => sp.go(i), onmouseenter: () => panel.point(i) }, name, h("div", { class: "fshow" }, part.show()), guessOf(part.guess));
    // A layer: each of its parts as it ran, ending on the running total that leaves the layer.
    return h("div", { class: "floor group", onclick: () => sp.go(i) }, name, h("div", { class: "subs" }, part.steps.map((st, k) => {
      const [label, what] = PARTS[st.kind] || [st.kind, ""];
      const last = k === part.steps.length - 1, seqn = SEQUENTIAL.has(st.kind);
      const shown = h("div", { class: `fshow${seqn ? " seq" : ""}` }, numbers(arr(st.out).v));
      const weights = st.weights ? `${st.weights.toLocaleString()} weights` : "";
      const side = last ? guessOf(part.guess)
        : LOOKS_BACK.has(st.kind) && part.attention ? h("div", { class: "reads" }, readsWhom(part.attention, T, letter, H), h("span", { class: "muted" }, weights))
        : h("span", { class: "muted" }, weights);
      return Object.assign(h("div", { class: "sub", onmouseenter: () => { explain(st); panel.point(i, k); }, onmouseleave: () => explain(null) },
        h("span", { class: "sname", title: what }, h("b", {}, label), " ", st.kind === "add" || st.kind === "math" ? h("span", { class: "muted" }, what) : h("code", {}, st.name)),
        shown, side), { step: st, seqn, k });
    })));
  });
  const pipes = floors.slice(1).map(() => h("div", { class: "pipe-down", "aria-hidden": "true" }));
  const tower = h("div", { class: "tower", "aria-label": "The whole model, first part to last" }, floors.flatMap((f, i) => (i ? [pipes[i - 1], f] : [f])));
  sp = stepper(parts, 0, (at) => floors.forEach((f, k) => f.querySelector(".fname").setAttribute("aria-current", k === at ? "step" : "false")), { names: false });

  // Light the parts one after another, top to bottom, the way one pass runs; inside a layer,
  // each of its parts in the order it ran.
  const beats = floors.flatMap((f, fi) => (f.classList.contains("group") ? [...f.querySelectorAll(".sub")] : [f]).map((el) => [el, fi]));
  const all = [...floors, ...pipes, ...beats.map(([el]) => el)];
  let timer;
  const play = () => {
    clearTimeout(timer);
    all.forEach((el) => el.classList.remove("lit", "live"));
    floors.forEach((f) => setOpen(f, false));
    tower.querySelectorAll(".fshow.seq").forEach((el) => { el.style.clipPath = ""; });
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { all.forEach((el) => el.classList.add("lit")); return; }
    let k = 0;
    // A tower no longer on the page (another run, or another page) stops its animation.
    const tick = () => {
      if (!tower.isConnected) return;
      if (k === beats.length) { floors.at(-1).classList.remove("live"); explain(null); return; }
      const [el, fi] = beats[k++], f = floors[fi];
      explain(el.step);
      panel.point(fi, el.k);
      if (!f.classList.contains("lit")) {
        floors[fi - 1]?.classList.remove("live");
        floors.forEach((x) => setOpen(x, x === f)); // only the running layer is open
        pipes[fi - 1]?.classList.add("lit");
        f.classList.add("lit", "live");
      }
      el.classList.add("lit");
      if (el.seqn) { write(el, 0); return; }
      timer = setTimeout(tick, el === f ? 650 : 320);
    };
    // A notebook: show its rows one letter at a time, the order the notebook is written in.
    const write = (el, r) => {
      if (!tower.isConnected) return;
      const box = el.querySelector(".fshow");
      if (r === T) { box.style.clipPath = ""; timer = setTimeout(tick, 250); return; }
      box.style.clipPath = `inset(0 0 ${100 - ((r + 1) / T) * 100}% 0)`;
      caption.replaceChildren(h("span", {}, h("b", {}, PARTS[el.step.kind][0]), " ", h("code", {}, el.step.name), `: letter ${r + 1} of ${T}, ${letter(r).split(" ")[0]}, writes into the notebook and reads it back.`));
      timer = setTimeout(() => write(el, r + 1), Math.min(160, 2400 / T));
    };
    tick();
  };
  requestAnimationFrame(play); // once the tower is on the page
  return h("div", {}, h("div", { class: "card" },
    h("h2", {}, "The whole trip"),
    h("div", { class: "row" },
      h("p", { style: { margin: 0, flex: "1 1 420px" } }, "What comes after ", h("b", {}, `"${t.tokens.map((x) => show(x.ch)).join("")}"`), `? All ${T} letters go through together, top to bottom. Each block has a row per letter and a column per number; the outlined bottom row is the last letter, "${ch}", which the guess is made from. Each layer opens while it runs, with its parts in the order they run, the best guess so far on the right, and the code beside the tower. Click a layer's name to open it, or any floor to study it below.`),
      h("button", { class: "btn ghost", type: "button", onclick: play }, "▶ Play again")),
    h("div", { class: "trip" }, h("div", {}, tower, caption), panel.el), partsKey(t, info)), sp);
}

// The code one pass runs, beside the tower: Model.logits, and the forward() of the layer showing.
// point(floor, k) marks the line that runs for a floor of the tower, or for part k of a layer
// floor. A part's line is the one calling self.<name>(; its add back is the first line from
// there with a "+" (tests/test_ui.py checks every part has such a line).
function codePanel(src, layerSteps) {
  const L = layerSteps.length;
  const fn = (s) => {
    const lines = s.code.replace(/\n$/, "").split("\n");
    const rows = lines.map((text, j) => h("span", { class: "ln", "data-n": s.line + j }, text || " "));
    const pre = h("pre", { "aria-label": `${s.name} in ${s.file}` }, rows);
    const head = h("div", { class: "codehead" }, h("code", {}, s.name), h("span", { class: "muted" }, ` ${s.file}:${s.line}`));
    let on = -1;
    // Mark line j, and in it the first match of token: the call or the + that runs now.
    const mark = (j, token) => {
      if (on >= 0) rows[on].replaceChildren(lines[on] || " "), rows[on].classList.remove("on");
      on = j;
      if (j < 0) return;
      const text = lines[j], m = token ? text.match(token) : null;
      rows[j].replaceChildren(...(m ? [text.slice(0, m.index), h("mark", {}, m[0]), text.slice(m.index + m[0].length)] : [text]));
      rows[j].classList.add("on");
    };
    return { lines, mark, el: h("div", {}, head, pre) };
  };
  const find = (lines, test, from = 0) => { const j = lines.findIndex((l, n) => n >= from && test(l)); return j; };

  const top = fn(src.logits);
  const blocks = src.blocks.map(fn);
  // Each layer's parts, as [line, token] in its forward().
  const partLines = layerSteps.map((steps, i) => {
    const { lines } = blocks[src.layers[i]];
    let prev = 0;
    return steps.map((st) => {
      if (st.kind === "add") return [Math.max(prev, find(lines, (l) => l.includes(" + "), prev)), /\w+ \+/];
      if (st.kind === "math") return [prev, /F\.\w+/]; // gpt2's F.gelu: a function with no weights, on the line of the parts around it
      const j = find(lines, (l) => l.includes(`self.${st.name}(`));
      if (j >= 0) prev = j;
      return [prev, new RegExp(`self\\.${st.name}\\b`)];
    });
  });
  // The floors of the tower in Model.logits: letters, numbers, each layer, the answer.
  const ret = top.lines.findLastIndex((l) => l.includes("return"));
  const floorLine = (f) => f === 0 ? [0, /idx/] : f === 1 ? [find(top.lines, (l) => l.includes("self.embed(")), /self\.embed/]
    : f <= L + 1 ? [find(top.lines, (l) => /\blayer\(/.test(l)), /layer\(/] : [ret, null];

  const blockBox = h("div");
  let shown = -1;
  const showBlock = (i) => {
    const b = src.layers[i];
    if (b !== shown) { shown = b; blockBox.replaceChildren(blocks[b].el); }
    blockBox.firstChild.querySelector(".codehead .muted").textContent = ` ${src.blocks[b].file}:${src.blocks[b].line}, layer ${i + 1} of ${L}`;
  };
  showBlock(0);
  const point = (f, k) => {
    top.mark(...floorLine(f));
    const layer = f - 2;
    if (layer < 0 || layer >= L) { blocks[shown].mark(-1); return; }
    showBlock(layer);
    blocks[shown].mark(...(k === undefined ? [-1] : partLines[layer][k]));
  };
  const el = h("aside", { class: "code", "aria-label": "The code that runs" },
    h("p", { class: "muted small" }, "The model's own Python. The marked line is the one running now."), top.el, blockBox);
  return { el, point };
}

// Who reads whom in an attention part, averaged over its heads: row = the letter reading,
// column = the letter read. Above the diagonal is empty, since no letter reads ahead.
function readsWhom(att, T, letter, H) {
  const [heads] = att.shape, avg = new Float32Array(T * T);
  for (let hd = 0; hd < heads; hd++) for (let i = 0; i < T * T; i++) avg[i] += att.v[hd * T * T + i] / heads;
  const tri = block(avg, T, (r, k, x) => `${letter(r)} reads ${letter(k)}: ${pct(x)}`, H, "seq");
  tri.style.width = `${H}px`;
  return tri;
}

// Each kind of part this model uses, once, in the order they first run.
function partsKey(t, info) {
  const kinds = [...new Set(t.layers.flatMap((l) => l.steps.map((st) => st.kind)))].filter((k) => PARTS[k]);
  return h("details", { class: "more", open: true }, h("summary", {}, "What do the parts do?"),
    h("dl", { class: "partskey" }, kinds.flatMap((k) => {
      const [label, , eli5, real] = PARTS[k];
      return [h("dt", {}, label), h("dd", {}, eli5, h("span", { class: "muted small" }, real(info.config)))];
    })));
}

// Everything past the one main picture. Stays open from step to step once opened.
let unfolded = false;
function more(...nodes) {
  const box = h("details", { class: "more unfold", open: unfolded }, h("summary", {}, "Show all the numbers"), ...nodes);
  box.addEventListener("toggle", () => { unfolded = box.open; });
  return box;
}
const stepTitle = (n, t, text) => h("h2", {}, h("span", { class: "muted" }, `Step ${n} of ${t.layers.length + 3}: `), text);

function lettersStep(t) {
  const T = t.tokens.length, last = show(t.tokens[T - 1].ch);
  return h("div", { class: "card" },
    stepTitle(1, t, "your letters go in"),
    h("p", { class: "eli5" }, "The model can't read letters, so each one is swapped for its number from the alphabet list."),
    tiles(t.tokens, { sel: T - 1 }),
    h("p", { style: { marginTop: "14px" } }, "Keep your eye on the last letter, ", h("b", {}, `"${last}"`), ". The guess for what comes next is made from it. The letters before it matter only because it can look back at them."),
    more(h("p", { class: "small" }, `What the model receives: [${t.tokens.map((x) => x.id).join(", ")}]. The Letters to numbers page shows the whole list.`)),
  );
}

function vectorStep(t, emb, info) {
  const tokens = t.tokens, T = tokens.length, dim = emb.shape[1];
  const extra = { gpt2: " GPT-2 also adds a learned vector for each position, since its attention can't otherwise tell where a letter is.", gemma3: " Gemma 3 multiplies them by √dim.", rwkv7: " RWKV-7 normalizes them first." }[info.name] || "";
  const first = Array.from({ length: 6 }, (_, c) => fmt(emb.at(T - 1, c))).join(", ");
  return h("div", { class: "card" },
    stepTitle(2, t, `each letter becomes ${dim} numbers`),
    h("p", { class: "eli5" }, `A letter's number is only a name tag: it says who the letter is, and there's no room on it for anything else. So each letter swaps it for a page of ${dim} numbers. The layers need that room to write notes on, such as which letters came before.`),
    h("p", {}, "The notes for ", h("b", {}, `"${show(tokens[T - 1].ch)}"`), " start like this: ", code(`${first}, …`)),
    h("p", { class: "muted small" }, `Below are all the notes as a picture. Each row is one letter and each little square is one number: red is above zero, blue is below. You can't read its meaning by eye. What matters is that the rows change as they pass through the layers.`),
    heatmap({ rows: T, cols: dim, v: emb.v, scale: "div", cell: [5, Math.min(22, Math.max(6, Math.floor(300 / T)))], label: "each letter's numbers", rowLabels: tokens.map((x) => x.ch), what: "value of each number", tip: (r, c, v) => `${posLabel(tokens, r)}\nnumber ${c}: ${fmt(v)}` }),
    h("details", { class: "more", style: { marginTop: "14px" } },
      h("summary", {}, "Why 128? Why not 8, or 1,000?"),
      h("p", {}, "Nobody calculates it. People try sizes and pick one that guesses well without getting too big. We tried six sizes of llama, 1,500 training steps each:"),
      h("table", { class: "nums" },
        h("tr", {}, ["numbers per letter", "weights in the model", "loss on the test part"].map((x) => h("th", {}, x))),
        WIDTHS.map(([d, n, loss]) => h("tr", {}, h("td", {}, d), h("td", {}, n.toLocaleString()), h("td", {}, loss.toFixed(2))))),
      h("p", { class: "small" }, "Lower loss is better. With 8 the page is too small and the guesses are poor. Going from 128 to 256 makes the model four times bigger and only slightly better, so 128 is a good place to stop. Llama 3 8B uses 4,096."),
    ),
    more(h("p", { class: "small" }, ["This is the embedding: a table with one row per character. Id 30 picks row 30. The result has shape ", code(`(${T} letters, ${dim} numbers)`), ".", extra, " The table starts out random, and training changes it to whatever makes the guesses better."])),
  );
}

function layerStep(t, layer, i, info, source) {
  const tokens = t.tokens, T = tokens.length, last = show(tokens[T - 1].ch);
  const kind = kindOf(layer.kind);
  const [eli5, real] = KINDS[kind];
  const out = arr(layer.output);
  const root = h("div"), extra = [];
  root.append(h("div", { class: "card" },
    stepTitle(i + 3, t, `layer ${i + 1}${t.layers.length > 1 ? ` of ${t.layers.length}` : ""}`),
    h("p", { class: "eli5", style: { marginBottom: "6px" } }, eli5),
  ));

  // The one picture that shows what this kind of layer does, and what it did to the guess.
  if (layer.attention) {
    const { main, table } = attentionCards(t, arr(layer.attention), kind, info);
    root.append(main); extra.push(table);
  }
  if (layer.experts) root.append(expertsCard(t, arr(layer.experts), layer.chosen));
  if (layer.dt) root.append(mambaCard(t, arr(layer.dt), arr(layer.mix)));
  if (layer.decay) root.append(deltaCard(t, arr(layer.decay), arr(layer.write), info));

  const bars = (g) => hbars(g.map(([c, p]) => ({ label: show(c), value: p, text: pct(p), color: series(0) })), { max: 1, width: 300, labelW: 26 });
  const before = i ? t.layers[i - 1].lens[T - 1] : null;
  root.append(h("div", { class: "card" },
    h("h3", {}, "What it did to the guess"),
    h("p", { class: "muted small" }, `If we stopped the model here and asked what comes after "${last}", this is what it would say.`),
    h("div", { class: "split" },
      h("div", {}, h("p", {}, h("b", {}, "Before this layer")), before ? bars(before) : h("p", { class: "muted" }, `Nothing yet: "${last}" has only its own notes and hasn't looked at any other letter.`)),
      h("div", {}, h("p", {}, h("b", {}, "After this layer")), bars(layer.lens[T - 1])),
    ),
  ));

  const maxChange = Math.max(...layer.change);
  const state = layer.has_state ? stateCard(t, i, info, kind) : null;
  const fold = more(
    h("div", { class: "card" }, h("h3", {}, `The maths: ${layer.kind}`), h("p", { class: "small" }, real)),
    ...extra,
    state && state.card,
    h("div", { class: "split" },
      h("div", { class: "card" },
        h("h3", {}, "How much this layer changed each letter"),
        h("p", { class: "muted small" }, "The layer's output is added to what came in (the residual), so it only has to learn a correction. Longer bar, bigger correction."),
        hbars(layer.change.map((c, k) => ({ label: show(tokens[k].ch), value: c, color: series(0), tip: `${posLabel(tokens, k)}: changed by ${fmt(c)} (length of the added vector)` })), { max: maxChange, width: 340, labelW: 30, rowH: Math.max(14, Math.min(20, 360 / T)), label: "size of each letter's change" }),
      ),
      h("div", { class: "card" },
        h("h3", {}, "Every letter's numbers after this layer"),
        h("p", { class: "muted small" }, "The same picture as in step 2, after this layer wrote on it."),
        heatmap({ rows: T, cols: out.shape[1], v: out.v, scale: "div", cell: [3, Math.min(18, Math.max(5, Math.floor(260 / T)))], label: "vectors after the layer", rowLabels: tokens.map((x) => x.ch), tip: (r, c, v) => `${posLabel(tokens, r)}\nnumber ${c}: ${fmt(v)}` }),
      ),
    ),
    lensCard(t, layer, `If the model stopped after layer ${i + 1}, every letter would guess…`),
  );
  root.append(fold);
  // The notebook is megabytes of numbers: fetched only once someone opens the fold it sits in.
  if (state) { if (fold.open) state.load(); else fold.addEventListener("toggle", () => fold.open && state.load()); }
  return root;
}

function headButtons(n, onPick, label = "Head") {
  const row = h("div", { class: "row", role: "group", "aria-label": label });
  const btns = Array.from({ length: n }, (_, k) => h("button", { class: "chip", type: "button", "aria-pressed": String(k === 0), onclick: () => { btns.forEach((b, j) => b.setAttribute("aria-pressed", String(j === k))); onPick(k); } }, `${label.toLowerCase()} ${k + 1}`));
  row.append(...btns);
  return row;
}

// main: where one letter looks, through one head. table: the same for every letter. They share the picks.
function attentionCards(t, att, kind, info) {
  const tokens = t.tokens, T = tokens.length, H = att.shape[0];
  let head = 0, query = T - 1;
  const look = h("div"), grid = h("div");
  const draw = () => {
    const m = slice2(att, head);
    const w = Array.from({ length: T }, (_, k) => m.v[query * T + k]);
    let top = 0; w.forEach((x, k) => { if (k <= query && x > w[top]) top = k; });
    look.replaceChildren(
      tiles(tokens.map((tk, k) => ({ ch: tk.ch, id: k <= query ? pct(w[k]) : "—" })), { sel: query, onClick: (k) => { query = k; draw(); }, color: (k) => (k <= query ? [seq(w[k]), inkOn(w[k])] : [null]), dim: (k) => k > query, tip: (k) => (k > query ? "it comes later, so it's hidden" : `${pct(w[k])} of the attention`) }),
      h("p", { style: { marginTop: "12px" } }, `Here ${posLabel(tokens, query)} looks most at `, h("b", {}, top === query ? "itself" : posLabel(tokens, top)), ` (${pct(w[top])}).`, query === T - 1 ? "" : " Letters after it are hidden: it may not peek at the future."),
    );
    const cell = Math.max(6, Math.min(26, Math.floor(360 / T)));
    grid.replaceChildren(heatmap({ rows: T, cols: T, v: m.v, scale: "seq", max: 1, cell: [cell, cell], label: "attention weights", what: "share of attention", rowLabels: T <= 64 ? tokens.map((x) => x.ch) : null, colLabels: T <= 64 ? tokens.map((x) => x.ch) : null,
      tip: (r, c, v) => c > r ? `${posLabel(tokens, r)} can't see ${posLabel(tokens, c)}: it comes later` : `${posLabel(tokens, r)} takes ${pct(v)} from ${posLabel(tokens, c)}`,
      onClick: (r) => { query = r; draw(); } }));
  };
  draw();
  return {
    main: h("div", { class: "card" },
      h("h3", {}, "Which letters does it look back at?"),
      h("p", {}, `Darker means it looks harder. The outlined letter is the one doing the looking; click another to switch.`),
      look,
      h("p", { class: "small muted", style: { margin: "10px 0 6px" } }, `This layer has ${H} pairs of eyes, called heads. Each looks in its own way:`),
      headButtons(H, (k) => { head = k; draw(); }),
      kind === "local" ? h("p", { class: "muted small", style: { marginTop: "8px" } }, `This layer sees only the last ${info.config.window} letters.`) : null,
    ),
    table: h("div", { class: "card" },
      h("h3", {}, "Where every letter looks, for the head picked"),
      h("p", { class: "muted small" }, "Row = the letter that is looking, column = the letter it looks at. Each row adds up to 100%. The empty top-right triangle is the causal mask: no letter can see the future. Click a row to follow it."),
      grid,
    ),
  };
}

function expertsCard(t, ex, chosen) {
  const tokens = t.tokens, T = tokens.length, E = ex.shape[1];
  const isChosen = (r, c) => chosen[r].includes(c);
  const use = Array.from({ length: E }, (_, e) => chosen.filter((c) => c.includes(e)).length);
  return h("div", { class: "card" },
    h("h3", {}, "Which specialists each letter goes to"),
    h("p", { class: "muted small" }, `Row = letter, column = expert. Color is the router's score; the outlined cells are the ${chosen[0].length} experts whose answers count for that letter. The others get weight 0.`),
    h("div", { class: "split" },
      heatmap({ rows: T, cols: E, v: ex.v, scale: "seq", max: 1, cell: [34, Math.max(10, Math.min(24, Math.floor(360 / T)))], label: "router scores", what: "router score", rowLabels: tokens.map((x) => x.ch), colLabels: Array.from({ length: E }, (_, e) => String(e + 1)), mark: isChosen, tip: (r, c, v) => `${posLabel(tokens, r)} → expert ${c + 1}: score ${pct(v)}${isChosen(r, c) ? " (counts)" : " (weight 0)"}` }),
      h("div", {}, h("p", { class: "small" }, "Letters sent to each expert in this text:"), hbars(use.map((u, e) => ({ label: `#${e + 1}`, value: u, text: String(u), color: series(0) })), { width: 300, labelW: 36 })),
    ),
  );
}

function mambaCard(t, dt, mix) {
  const tokens = t.tokens, T = tokens.length, H = dt.shape[1];
  let head = 0;
  const area = h("div");
  const draw = () => {
    const m = slice2(mix, head);
    let max = 0; for (const x of m.v) max = Math.max(max, Math.abs(x));
    area.replaceChildren(h("div", { class: "split" },
      h("div", {}, h("p", { class: "small" }, h("b", {}, "dt: how hard each letter writes into the notebook")),
        hbars(tokens.map((tk, k) => ({ label: show(tk.ch), value: dt.at(k, head), color: series(0), tip: `${posLabel(tokens, k)}: dt = ${fmt(dt.at(k, head))}` })), { width: 320, labelW: 30, rowH: Math.max(14, Math.min(20, 360 / T)) })),
      h("div", {}, h("p", { class: "small" }, h("b", {}, "How much each earlier letter still counts")),
        h("p", { class: "muted small" }, "The same layer written as one table: row = letter reading, column = letter written earlier. Writing fades with time; a strong color far from the diagonal is an old letter that still counts."),
        heatmap({ rows: T, cols: T, v: m.v, scale: "div", max, cell: [Math.max(6, Math.min(24, Math.floor(340 / T))), Math.max(6, Math.min(24, Math.floor(340 / T)))], label: "mixing matrix", what: "weight", rowLabels: T <= 64 ? tokens.map((x) => x.ch) : null, colLabels: T <= 64 ? tokens.map((x) => x.ch) : null, tip: (r, c, v) => (c > r ? "the future: always 0" : `${posLabel(tokens, r)} gets ${fmt(v)} × ${posLabel(tokens, c)}`) })),
    ));
  };
  draw();
  return h("div", { class: "card" }, h("h3", {}, `Writing and fading: ${H} heads`), headButtons(H, (k) => { head = k; draw(); }), h("div", { style: { marginTop: "10px" } }, area));
}

function deltaCard(t, decay, write, info) {
  const tokens = t.tokens, T = tokens.length, H = decay.shape[1];
  let head = 0;
  const area = h("div");
  const rowH = Math.max(14, Math.min(20, 360 / T));
  const draw = () => area.replaceChildren(h("div", { class: "split" },
    h("div", {}, h("p", { class: "small" }, h("b", {}, "How much of the notebook survives each letter")), h("p", { class: "muted small" }, "1 keeps everything, 0.5 keeps half. The mean over the key channels."),
      hbars(tokens.map((tk, k) => ({ label: show(tk.ch), value: decay.at(k, head), color: series(0), tip: `${posLabel(tokens, k)}: keeps ${pct(decay.at(k, head))}` })), { max: 1, width: 320, labelW: 30, rowH })),
    h("div", {}, h("p", { class: "small" }, h("b", {}, "How hard each letter overwrites")), h("p", { class: "muted small" }, info.name === "qwen35" ? "β, the learning rate: 1 replaces the old value under this key outright." : "The size of b = kk·a, the in-context learning rate: how much of the old value under this key is rubbed out."),
      hbars(tokens.map((tk, k) => ({ label: show(tk.ch), value: write.at(k, head), color: series(1), tip: `${posLabel(tokens, k)}: ${fmt(write.at(k, head))}` })), { width: 320, labelW: 30, rowH })),
  ));
  draw();
  return h("div", { class: "card" }, h("h3", {}, `Forgetting and overwriting: ${H} heads`), headButtons(H, (k) => { head = k; draw(); }), h("div", { style: { marginTop: "10px" } }, area));
}

function stateCard(t, i, info, kind) {
  const tokens = t.tokens, T = tokens.length;
  const H = kind === "mamba" ? info.config.inner_dim / info.config.head_dim : (info.name === "qwen35" ? info.config.v_heads : info.config.dim / info.config.head_size);
  let head = 0, pos = T - 1, states = null;
  const area = h("div", {}, h("p", { class: "muted" }, "Loading the notebook…"));
  let loaded = -1;
  const slider = h("input", { type: "range", min: 0, max: T - 1, value: pos, "aria-label": "Position in the text", style: { width: "100%" } });
  const draw = () => {
    if (!states) return;
    const m = slice2(states, pos);
    let max = 0; for (const x of states.v) max = Math.max(max, Math.abs(x));
    const cell = Math.max(2, Math.min(8, Math.floor(480 / m.cols)));
    area.replaceChildren(
      tiles(tokens, { small: true, sel: pos, dim: (k) => k > pos, onClick: (k) => { pos = k; slider.value = k; draw(); } }),
      h("p", { class: "small" }, h("b", {}, `The notebook after ${posLabel(tokens, pos)}`), h("span", { class: "muted" }, ` — ${m.rows} × ${m.cols} = ${(m.rows * m.cols).toLocaleString()} numbers, the same size after 1 letter or 1,000,000. Drag the slider to watch it fill and fade.`)),
      heatmap({ rows: m.rows, cols: m.cols, v: m.v, scale: "div", max, cell: [cell, cell], label: "state", what: "value stored", tip: (r, c, v) => `row ${r}, column ${c}: ${fmt(v)}` }),
    );
  };
  slider.addEventListener("input", () => { pos = +slider.value; draw(); });
  const load = async () => {
    if (loaded === head) return; // opening the fold again needs nothing new
    loaded = head;
    states = null;
    area.replaceChildren(h("p", { class: "muted" }, "Loading the notebook…"));
    const want = head;
    try {
      const got = arr((await api(`/api/trace/${t.id}/state?layer=${i}&head=${want}`)).states);
      if (want === head) { states = got; draw(); } // a head picked while this loaded wins
    } catch (e) { loaded = -1; area.replaceChildren(h("p", { class: "error" }, e.message)); }
  };
  const card = h("div", { class: "card" }, h("h3", {}, "The notebook (the state)"), h("p", { class: "muted small" }, "Attention keeps every earlier letter and its memory grows with the text. This layer keeps only this fixed-size table instead."), headButtons(H, (k) => { head = k; load(); }), h("div", { style: { margin: "10px 0" } }, slider), area);
  return { card, load };
}

function lensCard(t, layer, title) {
  const tokens = t.tokens;
  return h("div", { class: "card" },
    h("h3", {}, title),
    h("p", { class: "muted small" }, "Run the final norm and output layer early, on this layer's numbers. Each tile is the top guess for the letter after the one above it; darker is surer, ✓ when it matches the text."),
    tiles(tokens, { small: true, noId: true }),
    tiles(layer.lens.map((g) => ({ ch: g[0][0], id: null })), {
      small: true, noId: true,
      color: (k) => [seq(layer.lens[k][0][1]), inkOn(layer.lens[k][0][1])],
      mark: (k) => (k < tokens.length - 1 ? (layer.lens[k][0][0] === tokens[k + 1].ch ? "good" : "bad") : null),
      tip: (k) => `after ${posLabel(tokens, k)}:\n${layer.lens[k].map(([c, p]) => `"${show(c)}" ${pct(p)}`).join("\n")}`,
    }),
  );
}

function scoresStep(t) {
  const V = t.vocab.length, tokens = t.tokens, T = tokens.length, all = arr(t.logits);
  const logits = { v: all.v.subarray((T - 1) * V, T * V) }; // the last letter's scores: the answer
  const order = [...Array(V).keys()].sort((a, b) => logits.v[b] - logits.v[a]);
  const probs = t.top[T - 1], last = show(tokens[T - 1].ch);
  return h("div", {},
    h("div", { class: "card" },
      stepTitle(t.layers.length + 3, t, "the answer"),
      h("p", { class: "eli5" }, `The finished notes of "${last}" are turned into a chance for each of the ${V} characters. The biggest chance is the model's guess.`),
      h("p", {}, "After ", h("b", {}, `"${tokens.map((x) => show(x.ch)).join("")}"`), " the model expects ", h("b", {}, `"${show(probs[0][0])}"`), ` (${pct(probs[0][1])}).`, probs[0][0] === "\n" ? " That sign means: start a new line." : ""),
      hbars(probs.map(([c, p]) => ({ label: show(c), value: p, text: pct(p), color: series(0) })), { max: 1, width: 420, labelW: 26 }),
      h("p", { style: { marginTop: "14px" } }, "That's the whole model: one guess. To write a sentence, it adds the letter to the end and makes this trip again. ", h("a", { href: "#write" }, "See it write")),
    ),
    more(
      lensStep(t),
      h("div", { class: "card" },
        h("h3", {}, "The raw scores: top 15"),
        h("p", { class: "small" }, ["A final norm, then a matrix with one row per character: score = row · vector. These scores are the ", code("logits"), "; softmax turns them into the chances above, which add up to 100%."]),
        hbars(order.slice(0, 15).map((k) => ({ label: show(t.vocab[k]), value: logits.v[k], color: series(0), tip: `"${show(t.vocab[k])}" (id ${k}): score ${fmt(logits.v[k])}` })), { width: 340 }),
      ),
      h("div", { class: "card" },
        h("h3", {}, "Every letter guesses, not just the last"),
        h("p", { class: "muted small" }, "Each letter guesses the one after it, so one trip checks a guess at every letter at once. Training uses them all. Each tile below shows how much chance the model gave the letter that really came next: darker is more."),
        tiles(tokens.slice(1), {
          color: (k) => [seq(t.p_next[k]), inkOn(t.p_next[k])],
          tip: (k) => `after ${posLabel(tokens, k)}, it gave "${show(tokens[k + 1].ch)}" ${pct(t.p_next[k])}`,
        }),
        T < 2 ? h("p", { class: "muted small" }, "Type at least two letters to see this.") : null,
      ),
    ),
  );
}

function lensStep(t) {
  const tokens = t.tokens;
  const grid = h("div", { style: { display: "grid", gap: "12px" } });
  grid.append(h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "70px" } }, "text"), tiles(tokens, { small: true, noId: true })));
  t.layers.forEach((layer, i) => grid.append(h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "70px" } }, `layer ${i + 1}`), tiles(layer.lens.map((g) => ({ ch: g[0][0], id: null })), {
    small: true, noId: true,
    color: (k) => [seq(layer.lens[k][0][1]), inkOn(layer.lens[k][0][1])],
    mark: (k) => (k < tokens.length - 1 ? (layer.lens[k][0][0] === tokens[k + 1].ch ? "good" : "bad") : null),
    tip: (k) => `layer ${i + 1}, after ${posLabel(tokens, k)}:\n${layer.lens[k].map(([c, p]) => `"${show(c)}" ${pct(p)}`).join("\n")}`,
  }))));
  return h("div", { class: "card" },
    h("h3", {}, "How every letter's guess forms, layer by layer"),
    h("p", { class: "small" }, "Each row runs the final norm and output layer on that layer's numbers (a 'logit lens'). The last row is the model's real answer. Darker tiles are surer; ✓ marks a guess that matches the next letter of the text."),
    grid,
  );
}
