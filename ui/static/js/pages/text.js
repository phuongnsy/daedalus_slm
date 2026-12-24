// The dataset the model learns from. How to prepare one, choose it, read it, pick passages from it.

import { api } from "../api.js";
import { datasetMap, partName } from "../dataset.js";
import { code, fmt, h, hbars, inkOn, lede, lineChart, pct, seq, series, show, tiles, vbars } from "../viz.js";

const PAGE = 3000;

export default {
  async render(main, app) {
    main.append(h("h1", {}, "The dataset"));
    main.append(lede(
      "A new model knows nothing: no words, no spelling, not even the alphabet. The dataset is one text file, and it is the model's only teacher. Train it on Shakespeare and it can write like a play, but it has never heard of pizza.",
      ["That's why it comes before everything else: the alphabet, the training and the test score all come from this one text file. ", code("scripts/train.py"), " reads it, the first 90% trains and the last 10% is held back for testing."],
    ));
    const picker = await chooser(app);
    main.append(guide(), picker.card);
    if (!app.status.data) {
      // The dataset in use can't be read (not UTF-8, or too short): say why, so another can be picked above.
      if (app.status.data_error) picker.card.append(h("p", { class: "error" }, `data/${app.status.dataset}: ${app.status.data_error}`));
      return;
    }

    const d = await api("/api/data");
    const reader = h("div"), passage = h("div"), lossCard = h("div");
    const total = d.chars, split = d.train;
    const health = h("div", {}, h("p", { class: "muted" }, "Checking…"));
    api("/api/datasets/check", {}).then((r) => {
      health.replaceChildren(checks(r));
      if (r.some((c) => c.level !== "good")) health.append(h("div", { class: "row", style: { marginTop: "12px" } },
        h("button", { class: "btn ghost", type: "button", onclick: () => picker.cleanActive(d.name) }, "Clean it for me"),
        h("span", { class: "muted small" }, `Makes a cleaned copy for you to look at. data/${d.name} stays as it is.`)));
    }, (e) => health.replaceChildren(h("p", { class: "error" }, e.message)));
    main.append(h("div", { class: "card" }, h("h2", {}, `Is ${d.name} a good dataset?`), health));
    main.append(h("div", { class: "card" },
      h("h2", {}, `${d.name}: the whole dataset`),
      h("div", { class: "stats" },
        h("div", { class: "stat" }, h("b", {}, total.toLocaleString()), h("span", {}, "characters")),
        h("div", { class: "stat" }, h("b", {}, d.vocab.length), h("span", {}, "different characters (the vocabulary)")),
        h("div", { class: "stat" }, h("b", {}, split.toLocaleString()), h("span", {}, "in the train part (90%)")),
        h("div", { class: "stat" }, h("b", {}, d.val.toLocaleString()), h("span", {}, "in the test part (10%)")),
      ),
      h("p", { class: "muted" }, `The cut is one place, not scattered pieces. Training reads random overlapping ${app.info.config.context}-letter windows from the train part, so test text mixed in among them would share letters with what the model trained on, and the test score would reward memorizing.`),
    ));
    main.append(reader, passage, lossCard);

    // ---- the reader ----
    const ctx = app.info.config.context;
    let at = Math.max(0, +(app.params.get("at") || 0));
    let sel = app.params.has("at") ? [at, at + Math.min(+(app.params.get("len") || ctx), ctx)] : null;
    let pageStart = Math.floor(at / PAGE) * PAGE;

    // Positions count letters, as the server does; JavaScript strings count UTF-16 units, which
    // differ for letters such as emoji. So the text is split into letters before slicing or counting.
    const letters = (s) => [...s];
    let readerAsked = 0, passageAsked = 0; // only the latest request draws: pages can be clicked faster than they load
    async function drawReader() {
      const me = ++readerAsked;
      const r = await api(`/api/dataset/text?start=${pageStart}&length=${PAGE}`);
      if (me !== readerAsked) return;
      const chars = letters(r.text);
      const end = pageStart + chars.length;
      const pre = h("pre", { class: "reader", "aria-label": `Characters ${pageStart} to ${end} of the dataset` });
      // Pieces of the page: train or test, picked or not. The cut is drawn by CSS and adds no text.
      const cuts = [...new Set([pageStart, end, split, ...(sel || [])].filter((x) => x >= pageStart && x <= end))].sort((a, b) => a - b);
      for (let k = 0; k + 1 < cuts.length; k++) {
        const [a, b] = [cuts[k], cuts[k + 1]];
        if (a === split) pre.append(h("span", { class: "cut" }));
        const picked = sel && a >= sel[0] && b <= sel[1];
        pre.append(h("span", { class: `${a >= split ? "te" : "tr"}${picked ? " pick" : ""}` }, chars.slice(a - pageStart, b - pageStart).join("")));
      }
      pre.addEventListener("mouseup", () => {
        const s = getSelection();
        if (!s.rangeCount || !pre.contains(s.anchorNode)) return;
        const off = (node, o) => { const rg = document.createRange(); rg.setStart(pre, 0); rg.setEnd(node, o); return letters(rg.toString()).length; };
        const rg = s.getRangeAt(0);
        const a = pageStart + off(rg.startContainer, rg.startOffset);
        const b = s.isCollapsed ? a + ctx : Math.min(pageStart + off(rg.endContainer, rg.endOffset), a + ctx);
        pick(a, Math.min(b, total - 1));
      });
      const goto = h("input", { type: "number", min: 0, max: total - 1, value: pageStart, style: { width: "130px" }, "aria-label": "Go to character" });
      goto.addEventListener("change", () => { pageStart = Math.floor(Math.max(0, Math.min(total - 1, +goto.value)) / PAGE) * PAGE; drawReader(); });
      const btn = (label, fn, dis) => h("button", { class: "btn ghost", type: "button", onclick: fn, disabled: dis }, label);
      reader.replaceChildren(h("div", { class: "card" },
        h("h2", {}, "Read it"),
        h("p", { class: "muted" }, `Text on an orange background is the test part; the rest is the train part. Click a letter to pick the ${ctx} letters starting there (as much as the model reads at once), or drag over a shorter passage.`),
        datasetMap({ total, split, view: [pageStart, end], sel, onJump: (pos) => { pageStart = Math.floor(pos / PAGE) * PAGE; drawReader(); } }),
        h("div", { class: "row", style: { margin: "12px 0" } },
          btn("← Page", () => { pageStart = Math.max(0, pageStart - PAGE); drawReader(); }, pageStart === 0),
          btn("Page →", () => { pageStart += PAGE; drawReader(); }, end >= total),
          btn("Start of the dataset", () => { pageStart = 0; drawReader(); }),
          btn("Start of the test part", () => { pageStart = Math.floor(split / PAGE) * PAGE; drawReader(); }),
          h("label", { class: "field" }, "Go to character", goto),
          h("span", { class: "muted small" }, `characters ${pageStart.toLocaleString()} – ${end.toLocaleString()} of ${total.toLocaleString()}`),
        ),
        pre,
      ));
      const picked = pre.querySelector(".pick");
      if (picked) pre.scrollTop = picked.offsetTop - pre.offsetTop - 80;
    }

    // ---- the picked passage ----
    function pick(a, b) {
      sel = [a, b];
      history.replaceState(null, "", `#text?at=${a}&len=${b - a}`);
      drawReader();
      drawPassage();
    }
    async function drawPassage() {
      if (!sel) { passage.replaceChildren(); return; }
      const me = ++passageAsked;
      const r = await api(`/api/dataset/text?start=${sel[0]}&length=${sel[1] - sel[0]}`);
      if (me !== passageAsked) return;
      const where = sel[1] + 1 <= split ? "train" : sel[0] >= split ? "test" : "both";
      const result = h("div");
      const measure = h("button", { class: "btn", type: "button" }, `How surprised is ${app.arch} here?`);
      measure.onclick = async () => {
        measure.disabled = true;
        try { result.replaceChildren(surprise(await api("/api/dataset/loss", { arch: app.arch, source: app.effectiveSource, start: sel[0], length: sel[1] - sel[0] }), app)); } catch (e) { result.replaceChildren(h("p", { class: "error" }, e.message)); }
        measure.disabled = false;
      };
      const canTrain = sel[0] + ctx + 1 <= split;
      passage.replaceChildren(h("div", { class: "card" },
        h("h2", {}, `Your passage: characters ${sel[0].toLocaleString()} – ${sel[1].toLocaleString()}`),
        h("p", {}, h("span", { class: `badge ${where}` }, where === "train" ? "train part" : where === "test" ? "test part" : "crosses the cut"), " It's in ", partName(where), "."),
        tiles([...r.text].map((ch) => ({ ch, id: null })), { small: true, noId: true }),
        h("div", { class: "row", style: { marginTop: "14px" } },
          measure,
          h("button", { class: "btn ghost", type: "button", onclick: () => { localStorage.setItem("inside", r.text); location.hash = "#inside"; } }, "Look inside the model with it"),
          h("button", { class: "btn ghost", type: "button", onclick: () => { localStorage.setItem("wprompt", r.text); location.hash = "#write"; } }, "Write what comes after it"),
          h("button", { class: "btn ghost", type: "button", disabled: !canTrain, title: canTrain ? "" : "Training never reads the test part", onclick: () => { location.hash = `#train?start=${sel[0]}`; } }, "Take a training step on it"),
        ),
        canTrain ? null : h("p", { class: "muted small" }, `A training step needs ${ctx + 1} letters inside the train part, so it can't use this one: training never reads the test part.`),
        result,
      ));
    }

    // ---- loss along the dataset ----
    function drawLossCard() {
      const go = h("button", { class: "btn", type: "button" }, "Measure 300 places");
      const out = h("div");
      go.onclick = async () => {
        go.disabled = true; out.replaceChildren(h("p", { class: "muted" }, "Measuring…"));
        try { out.replaceChildren(lossMap(await api("/api/dataset/loss-map", { arch: app.arch, source: app.effectiveSource, n: 300 }), (pos) => { pageStart = Math.floor(pos / PAGE) * PAGE; pick(pos, pos + ctx); reader.scrollIntoView({ behavior: "smooth" }); })); } catch (e) { out.replaceChildren(h("p", { class: "error" }, e.message)); }
        go.disabled = false;
      };
      lossCard.replaceChildren(h("div", { class: "card" },
        h("h2", {}, "Where is the model surprised?"),
        h("p", { class: "muted" }, `Run ${app.arch} (${app.effectiveSource} weights) on ${ctx}-letter windows spread evenly over the whole dataset, and average its surprise in each. If it only memorized, the test part (never trained on) would score much worse than the train part.`),
        go, out,
      ));
    }

    await drawReader();
    drawPassage();
    drawLossCard();

    const byCount = [...d.vocab].sort((a, b) => b.count - a.count);
    main.append(h("div", { class: "card" },
      h("h2", {}, "How often each character appears"),
      h("p", { class: "muted" }, `A model that knows nothing could still guess "${show(byCount[0].ch)}" every time and be right ${pct(byCount[0].count / d.chars)} of the time. Hover a column for its count.`),
      h("div", { style: { overflowX: "auto" } }, vbars(byCount.map((v) => v.count), byCount.map((v) => v.ch), {
        colW: 13, height: 160, label: "character counts, most common first",
        tip: (i) => `${show(byCount[i].ch)} (id ${byCount[i].id}): ${byCount[i].count.toLocaleString()} times, ${pct(byCount[i].count / d.chars)}`,
      })),
    ));
  },
};

// What to put in the file. The numbers are measured: llama, 1,500 steps, the first N characters of Tiny Shakespeare.
const SIZES = [[10_000, 0.07, 5.01], [100_000, 0.22, 3.42], [300_000, 1.05, 1.63], [600_000, 1.26, 1.52], [1_003_854, 1.32, 1.54]];
function guide() {
  const good = "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die than to famish?";
  const bad = "<p>id,speaker,line</p>\n1,First Citizen,“Before we proceed…”\nPage 1 of 212   https://example.com\n1,First Citizen,“Before we proceed…”";
  const step = (title, text) => h("li", {}, h("b", {}, `${title} `), text);
  return h("div", { class: "card" },
    h("h2", {}, "What a good dataset looks like"),
    h("p", { class: "eli5" }, "One long plain text file, full of the kind of writing you want back. Plays in, plays out. Recipes in, recipes out."),
    h("p", { class: "real" }, "There are no labels, columns or questions to prepare: the right answer for every letter is simply the next letter. There is no perfect structure either. Whatever layout you use, the model copies, so pick one and keep it the same all the way through."),
    h("div", { class: "split", style: { margin: "16px 0" } },
      h("figure", { class: "sample good" }, h("figcaption", {}, "✓ Good: only the writing, one layout, a blank line between pieces"), h("pre", {}, good)),
      h("figure", { class: "sample bad" }, h("figcaption", {}, "✗ Bad: web tags, table columns, page numbers, fancy quotes, a repeated line"), h("pre", {}, bad)),
    ),
    h("h3", {}, "How to prepare one"),
    h("ol", { class: "steps" },
      step("Collect", "one kind of writing in one language: one author, or all song lyrics, or all recipes. Aim for 500,000 characters or more (about 90,000 English words)."),
      step("Clean", "out everything you don't want it to write: web tags, links, page numbers, copyright notices, repeated pieces."),
      step("Lay out", "every piece the same way, with a blank line between pieces. For a chat, start each line with who speaks, such as Q: and A:."),
      step("Mix the order", "of whole pieces, never single lines. The last 10% becomes the test, so it should be the same kind of writing as the rest."),
      step("Save", "as plain text (.txt, UTF-8), add it below, and the page checks these rules for you. The 90/10 split is done for you too."),
    ),
    h("details", { class: "more" },
      h("summary", {}, "Why so much text? See what happens with less"),
      h("p", { class: "muted small" }, "llama trained for 1,500 steps on the start of Tiny Shakespeare. Loss is surprise: lower is better, and 4.17 is pure guessing."),
      h("table", { class: "nums" },
        h("tr", {}, ["characters", "loss on the train part", "loss on the test part"].map((t) => h("th", {}, t))),
        SIZES.map(([n, a, b]) => h("tr", {}, h("td", {}, n.toLocaleString()), h("td", {}, a.toFixed(2)), h("td", {}, b.toFixed(2))))),
      h("p", { class: "small" }, "With 10,000 characters it learned the text by heart (0.07) and did worse than guessing on anything new (5.01). With more text it can't memorize, so it has to learn how the writing works."),
    ),
  );
}

// The result of /api/datasets/check: what was found, and the fix where one is needed.
function checks(list) {
  const icon = { good: "✓", warn: "!", bad: "✗" }, word = { good: "good", warn: "could be better", bad: "fix this" };
  return h("ul", { class: "checks" }, list.map((c) => h("li", { class: c.level },
    h("span", { class: "ic", "aria-hidden": "true" }, icon[c.level]),
    h("div", {}, h("b", {}, c.title), h("span", { class: "muted small" }, ` ${word[c.level]}`), h("div", { class: "small" }, c.found), c.fix ? h("div", { class: "small" }, h("b", {}, "Fix: "), c.fix) : null),
  )));
}

// Which dataset the models learn from: the files in data/, and adding one.
async function chooser(app) {
  const list = await api("/api/datasets");
  const card = h("div", { class: "card" }, h("h2", {}, "Which dataset"));
  const msg = h("p");
  const fail = (e) => { msg.className = "error"; msg.textContent = e.message; };
  if (!list.datasets.length) card.append(h("p", {}, "There's no dataset yet. Download Tiny Shakespeare (about 1 MB of plays, the text the docs use) or add your own."));
  const rows = h("div", { class: "datasets" });
  for (const b of list.datasets) {
    const use = h("button", { class: "btn ghost", type: "button", disabled: b.active }, b.active ? "In use" : "Use this dataset");
    use.onclick = async () => {
      if (!confirm(`Train on ${b.name} from now on? Its letters make a new vocabulary, so models trained on ${list.active} won't fit it until you train them again. Their files stay in out/ until then.`)) return;
      try { await api("/api/datasets/select", { name: b.name }); await app.refresh(); app.rerender(); } catch (e) { fail(e); }
    };
    rows.append(h("div", { class: `datasetrow${b.active ? " active" : ""}` }, h("span", { class: "mono" }, b.active ? "✓ " : "", `data/${b.name}`), h("span", { class: "muted small" }, `${(b.bytes / 1e6).toFixed(2)} MB`), use));
  }
  card.append(rows);
  if (!list.datasets.some((b) => b.name === "input.txt")) {
    const dl = h("button", { class: "btn", type: "button" }, "Download Tiny Shakespeare (1 MB)");
    dl.onclick = async () => { dl.disabled = true; msg.className = "muted"; msg.textContent = "Downloading…"; try { await api("/api/data/download", {}); await app.refresh(); app.rerender(); } catch (e) { fail(e); dl.disabled = false; } };
    card.append(h("div", { class: "row", style: { marginTop: "10px" } }, dl));
  }

  const name = h("input", { type: "text", placeholder: "name, e.g. sonnets", maxlength: 40, style: { minWidth: "180px" }, "aria-label": "Name for the new dataset" });
  const file = h("input", { type: "file", accept: ".txt,text/plain", "aria-label": "A .txt file" });
  const paste = h("textarea", { rows: 4, placeholder: "…or paste the text here (at least 2,000 characters)", "aria-label": "Text of the new dataset" });
  const add = h("button", { class: "btn", type: "button" }, "Add the dataset");
  const test = h("button", { class: "btn ghost", type: "button" }, "Check it first");
  const tidy = h("button", { class: "btn ghost", type: "button" }, "Clean it for me");
  const report = h("div");
  const input = async () => (file.files[0] ? await file.files[0].text() : paste.value);
  test.onclick = async () => {
    test.disabled = true;
    try { report.replaceChildren(checks(await api("/api/datasets/check", { text: await input() }))); } catch (e) { report.replaceChildren(h("p", { class: "error" }, e.message)); }
    test.disabled = false;
  };
  const safeName = (s, end = "") => s.replace(/\.txt$/i, "").replace(/[^A-Za-z0-9_-]/g, "-").slice(0, 40 - end.length) + end;
  // text null: the dataset in use. The result goes in the box, where it can be read and edited before adding it.
  async function clean(text) {
    tidy.disabled = true;
    try {
      const r = await api("/api/datasets/clean", { text });
      const before = text ?? paste.value;
      paste.value = r.text;
      file.value = "";
      await test.onclick();
      const undo = h("button", { class: "btn ghost", type: "button" }, "Undo");
      undo.onclick = () => { paste.value = before; report.replaceChildren(); };
      report.prepend(h("div", { class: "cleaned" },
        h("b", {}, r.changes.length ? "Cleaned. The result is in the box above:" : "Nothing to clean. Anything still marked below needs your own eyes."),
        r.changes.length ? h("ul", {}, r.changes.map((c) => h("li", {}, c))) : null,
        r.changes.length ? h("p", { class: "muted small" }, "Read it through, then click Add the dataset to save it. The original file isn't changed. Repeated pieces, copyright notices and page numbers are left for you to delete.") : null,
        r.changes.length ? undo : null));
    } catch (e) { report.replaceChildren(h("p", { class: "error" }, e.message)); }
    tidy.disabled = false;
  }
  tidy.onclick = async () => clean(await input());
  file.addEventListener("change", () => { if (file.files[0] && !name.value) name.value = safeName(file.files[0].name); if (file.files[0]) test.onclick(); });
  add.onclick = async () => {
    add.disabled = true;
    try { await api("/api/datasets", { name: name.value, text: await input() }); app.rerender(); } catch (e) { fail(e); add.disabled = false; }
  };
  const form = h("details", { class: "more", style: { marginTop: "12px" } },
    h("summary", {}, "Add your own dataset"),
    h("p", { class: "muted small" }, "Choose a .txt file or paste the text. Adding saves a copy in data/ and lists it above; then click Use this dataset. On the command line, the same choice is DATA=data/<name>.txt pixi run train."),
    h("div", { class: "row" }, name, file), paste, h("div", { class: "row", style: { marginTop: "8px" } }, test, tidy, add), report,
  );
  card.append(form, msg);
  return {
    card,
    cleanActive(active) {
      name.value = safeName(active, "-clean");
      form.open = true;
      form.scrollIntoView({ behavior: "smooth" });
      clean(null);
    },
  };
}

// The model's surprise at each next letter of the passage.
function surprise(r) {
  const tg = [...r.next].map((ch) => ({ ch, id: null }));
  return h("div", { style: { marginTop: "14px" } },
    h("p", {}, h("b", {}, `Average surprise (loss): ${fmt(r.loss)}`), ` — pure guessing would be ${fmt(r.guessing)}. Each tile is the next letter; darker means the model gave it more probability.`),
    tiles(tg, { small: true, noId: true, color: (k) => [seq(r.p_target[k]), inkOn(r.p_target[k])], mark: (k) => (r.top[k][0][0] === r.next[k] ? "good" : "bad"), tip: (k) => `after "${show(r.text[k])}", "${show(r.next[k])}" got ${pct(r.p_target[k])}\nits guesses: ${r.top[k].map(([c, p]) => `"${show(c)}" ${pct(p)}`).join(", ")}` }),
  );
}

// Loss at each measured place, train part and test part, with their averages.
function lossMap(m, onPick) {
  const train = m.windows.filter((w) => w.part === "train"), test = m.windows.filter((w) => w.part === "test");
  const gap = m.test - m.train;
  return h("div", { style: { marginTop: "14px" } },
    hbars([
      { label: "train", value: m.train, color: series(0), tip: `${train.length} windows from the train part` },
      { label: "test", value: m.test, color: series(1), tip: `${test.length} windows from the test part` },
      { label: "guess", value: m.guessing, color: "var(--rule)", tip: "a model that knows nothing" },
    ], { width: 520, labelW: 50 }),
    h("p", {}, gap > 0.15 ? `The test part is ${fmt(gap, 2)} worse: the model has learned some things that only hold for the text it trained on.` : gap < -0.05 ? "The test part happens to be easier text here." : "Train and test are close: what it learned carries over to text it never saw."),
    h("div", { class: "legend", style: { marginTop: "10px" } },
      h("span", {}, h("span", { class: "sw", style: { background: series(0), height: "8px", width: "8px", borderRadius: "50%" } }), `train part (${train.length} windows)`),
      h("span", {}, h("span", { class: "sw", style: { background: series(1), height: "8px", width: "8px", borderRadius: "50%" } }), `test part (${test.length} windows)`)),
    h("div", { style: { overflowX: "auto" } }, lineChart({
      series: [
        { name: "train part", points: train.map((w) => [w.start, w.loss]), dots: true, noLabel: true },
        { name: "test part", points: test.map((w) => [w.start, w.loss]), dots: true, noLabel: true },
      ],
      refs: [{ y: m.guessing, label: "guessing" }],
      xMax: m.total, width: 820, height: 260, xLabel: "character", yLabel: "loss",
      onClick: (x) => { let best = m.windows[0]; for (const w of m.windows) if (Math.abs(w.start - x) < Math.abs(best.start - x)) best = w; onPick(best.start); },
    })),
    h("p", { class: "muted small" }, "Each dot is one window. Click a dot to read it and pick it as your passage."),
  );
}
