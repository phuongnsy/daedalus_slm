// Training, as one slow step and as a real run with live numbers.

import { api } from "../api.js";
import { datasetMap } from "../dataset.js";
import { code, fmt, h, hbars, inkOn, lede, lineChart, pct, seq, series, show, stepper, tiles } from "../viz.js";

const asTiles = (text) => [...text].map((ch) => ({ ch, id: null }));
const RUNNING = ["starting", "running", "saving"];

export default {
  async render(main, app) {
    main.append(h("h1", {}, "Training"));
    main.append(lede(
      "Show the model a bit of the dataset, let it guess each next letter, measure how surprised it was by the right answers, and turn all its knobs a tiny bit so it would be less surprised. Then do it again, thousands of times.",
      ["The loop in scripts/train.py: a batch of 32 random chunks of 128 letters, the cross-entropy loss, backpropagation, then one AdamW step. A run here is the same loop: with the same steps and learning rate it saves the same weights as ", code("pixi run train"), "."],
    ));
    const tabs = h("div", { class: "row", role: "group", "aria-label": "Show", style: { marginBottom: "14px" } });
    const body = h("div");
    const show_ = (which) => {
      tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tab === which)));
      body.replaceChildren();
      (which === "one" ? oneStep : realRun)(body, app);
    };
    tabs.append(
      h("button", { class: "chip", type: "button", "data-tab": "one", onclick: () => show_("one") }, "One step, slowly"),
      h("button", { class: "chip", type: "button", "data-tab": "run", onclick: () => show_("run") }, "Train for real"),
    );
    main.append(tabs, body);
    show_(app.status.training && RUNNING.includes(app.status.training.state) ? "run" : "one");
  },
};

// ---- one step ------------------------------------------------------------------------------
function oneStep(body, app) {
  const source = app.effectiveSource;
  const start = app.params.has("start") ? +app.params.get("start") : null;
  const go = h("button", { class: "btn", type: "button" }, "Take one training step");
  const area = h("div");
  body.append(h("div", { class: "card" },
    h("div", { class: "row" }, go, h("span", { class: "muted" }, `on a copy of the ${source} ${app.arch}, so nothing is saved. Switch Trained/Untrained at the top to compare.`)),
    h("p", { class: "muted small" }, start === null
      ? ["All 32 chunks come from random places. To pick the first one yourself, choose a passage on ", h("a", { href: "#text" }, "the Dataset page"), "."]
      : [`Chunk 1 is the passage you picked at character ${start.toLocaleString()}; the other 31 are random. `, h("a", { href: "#train" }, "Make all 32 random")]),
  ), area);
  go.onclick = async () => {
    go.disabled = true;
    try { area.replaceChildren(stepView(await api("/api/train/explain", { arch: app.arch, source, start }))); } catch (e) { area.replaceChildren(h("p", { class: "error" }, e.message)); }
    go.disabled = false;
  };
  go.onclick();
}

function stepView(d) {
  const inp = asTiles(d.input), tgt = asTiles(d.target), n = inp.length;
  const guess = d.top.map((g) => ({ ch: g[0][0], id: null }));
  const right = (k) => d.top[k][0][0] === d.target[k];
  const surprise = d.p_target.map((p) => -Math.log(Math.max(p, 1e-9)));
  const guessing = Math.log(d.vocab);
  const steps = [
    { name: "Grab a batch", render: () => h("div", { class: "card" },
      h("h2", {}, d.picked ? `Your passage, plus the dataset opened at ${d.batch - 1} random places` : `Open the dataset at ${d.batch} random places`),
      h("p", { class: "eli5" }, `Copy ${d.context} letters from each of ${d.batch} random places. That pile is one batch.`),
      h("p", { class: "real" }, ["get_batch picks ", d.batch, " random start positions in the train part and stacks the chunks into a ", code(`(${d.batch}, ${d.context})`), " table of ids. The black ticks are where the ", d.batch, " chunks start: never in the test part."]),
      datasetMap({ total: d.total, split: d.train_chars, marks: d.starts, onJump: (pos) => { location.hash = `#text?at=${pos}`; } }),
      h("p", { class: "muted small", style: { margin: "14px 0 6px" } }, `The first rows, first ${n} letters${d.picked ? " (row 1 is your passage)" : ""}. Click a position to read it in the dataset:`),
      h("div", { style: { display: "grid", gap: "6px" } }, d.rows.map((r, k) => h("div", { class: "row" }, h("a", { class: "mono small", style: { width: "90px" }, href: `#text?at=${d.starts[k]}&len=${d.context}` }, `@${d.starts[k].toLocaleString()}`), tiles(asTiles(r), { small: true, noId: true })))),
      h("p", { class: "muted small" }, `…and ${d.batch - d.rows.length} more rows. Random places mean the model can't just memorize the order of the dataset.`),
    ) },
    { name: "The answers", render: () => h("div", { class: "card" },
      h("h2", {}, "The right answer is just the next letter"),
      h("p", { class: "eli5" }, "Nobody has to write the answers down: for every letter, the answer is the letter right after it in the dataset."),
      h("p", { class: "real" }, "The targets are the same chunk shifted one place to the right. Row 1:"),
      h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "reads"), tiles(inp, { small: true, noId: true })),
      h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "answer"), tiles(tgt, { small: true, noId: true })),
      h("p", { class: "muted small" }, `So one chunk of ${d.context} letters is ${d.context} little quizzes, and a batch is ${(d.context * d.batch).toLocaleString()}.`),
    ) },
    { name: "The model guesses", render: () => h("div", { class: "card" },
      h("h2", {}, "The model guesses every next letter at once"),
      h("p", { class: "eli5" }, "For each letter it reads, the model says what it thinks comes next. Green tick: its top guess was right."),
      h("p", { class: "real" }, `One forward pass gives scores for all ${d.vocab} characters at every position. The middle row is the top guess; its color is how much probability the model gave the right answer.`),
      h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "reads"), tiles(inp, { small: true, noId: true })),
      h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "guess"), tiles(guess, { small: true, noId: true, mark: (k) => (right(k) ? "good" : "bad"), color: (k) => [seq(d.p_target[k]), inkOn(d.p_target[k])], tip: (k) => `after "${show(d.input[k])}":\n${d.top[k].map(([c, p]) => `"${show(c)}" ${pct(p)}`).join("\n")}\nright answer "${show(d.target[k])}" got ${pct(d.p_target[k])}` })),
      h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "answer"), tiles(tgt, { small: true, noId: true })),
      h("p", {}, `${d.top.filter((_, k) => right(k)).length} of ${n} right in this row.`),
    ) },
    { name: "How surprised?", render: () => h("div", { class: "card" },
      h("h2", {}, `The loss: ${fmt(d.loss)}`),
      h("p", { class: "eli5" }, "The loss is how surprised the model was by each right answer. Sure and right: almost 0. Gave the right answer a tiny chance: a big number."),
      h("p", { class: "real" }, ["For each position, −ln(probability of the right answer); the loss is the average over all ", (d.batch * d.context).toLocaleString(), ` positions. Pure guessing among ${d.vocab} characters gives ln ${d.vocab} = ${fmt(guessing)}.`]),
      hbars(surprise.slice(0, 24).map((v, k) => ({ label: show(d.target[k]), value: v, color: series(1), tip: `answer "${show(d.target[k])}" got ${pct(d.p_target[k])}, so surprise = −ln(${fmt(d.p_target[k], 4)}) = ${fmt(v)}` })), { width: 460, labelW: 34, max: Math.max(guessing, ...surprise) }),
      h("p", { class: "muted small" }, "The first 24 answers of row 1. Hover for the sum."),
    ) },
    { name: "Who's to blame?", render: () => h("div", { class: "card" },
      h("h2", {}, "Work backwards: which knobs caused the surprise?"),
      h("p", { class: "eli5" }, `The model has ${d.params.toLocaleString()} knobs (weights). Going backwards from the loss, work out for every knob which way to turn it, and how much the loss cares.`),
      h("p", { class: "real" }, ["", code("loss.backward()"), " (backpropagation) fills a gradient for every weight: how the loss changes if that weight grows a little. The bars are the size of each part's gradient."]),
      hbars(Object.entries(d.grad).map(([k, v]) => ({ label: k, value: v, color: series(0) })), { width: 520, labelW: 80 }),
    ) },
    { name: "Nudge", render: () => {
      const r = d.row;
      return h("div", { class: "card" },
        h("h2", {}, "Turn every knob a tiny bit"),
        h("p", { class: "eli5" }, "Each knob moves a tiny step in the direction that makes the right answers less surprising. Tiny, because one batch is only a sliver of the dataset."),
        h("p", { class: "real" }, ["", code("optimizer.step()"), `: AdamW moves each weight by about the learning rate (${d.lr}) against its gradient, scaled by its recent history. Here are the first 16 of the ${"\""}${show(r.char)}${"\""} embedding row's numbers (the most common letter in this batch):`]),
        h("table", { class: "nums" },
          h("tr", {}, h("th", {}, ""), ...r.before.map((_, k) => h("th", {}, k))),
          h("tr", {}, h("th", {}, "before"), ...r.before.map((v) => h("td", {}, v.toFixed(4)))),
          h("tr", {}, h("th", {}, "gradient"), ...r.grad.map((v) => h("td", {}, (v > 0 ? "↓" : v < 0 ? "↑" : "·") + Math.abs(v).toExponential(1)))),
          h("tr", {}, h("th", {}, "after"), ...r.after.map((v) => h("td", {}, v.toFixed(4)))),
        ),
        h("p", { class: "muted small" }, "A positive gradient means growing this number raises the loss, so it goes down (↓), and the other way round."),
        h("h3", { style: { marginTop: "14px" } }, "Did it help? The same batch, before and after the nudge"),
        hbars([
          { label: "before", value: d.loss_before, color: series(1) },
          { label: "after", value: d.loss_after, color: series(0) },
        ], { width: 420, labelW: 56, max: Math.max(guessing, d.loss_before) }),
        h("p", { class: "muted small" }, "One step barely moves the loss. Training repeats this thousands of times, each time on a new batch."),
        h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "before"), tiles(tgt.slice(0, 32), { small: true, noId: true, color: (k) => [seq(d.p_target[k]), inkOn(d.p_target[k])], tip: (k) => pct(d.p_target[k]) })),
        h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "after"), tiles(tgt.slice(0, 32), { small: true, noId: true, color: (k) => [seq(d.p_after[k]), inkOn(d.p_after[k])], tip: (k) => `${pct(d.p_target[k])} → ${pct(d.p_after[k])}` })),
      );
    } },
  ];
  return stepper(steps);
}

// At most about 600 points: a 100,000-step run would otherwise redraw 100,000 points every poll.
const thin = (xs, most = 600) => {
  const k = Math.ceil(xs.length / most);
  return k <= 1 ? xs : xs.filter((_, i) => i % k === 0 || i === xs.length - 1);
};

// ---- a real run ----------------------------------------------------------------------------
function realRun(body, app) {
  const info = app.info;
  const steps = h("input", { type: "number", min: 1, max: 100000, value: localStorage.getItem("steps") || 1500, style: { width: "110px" } });
  const lr = h("select", {}, ...[["0.0003", "0.0003 (small steps)"], ["0.001", "0.001 (pixi run train)"], ["0.003", "0.003 (big steps)"]].map(([v, t]) => h("option", { value: v, selected: v === "0.001" }, t)));
  const start = h("button", { class: "btn", type: "button" }, `Train ${info.name}`);
  const stop = h("button", { class: "btn ghost", type: "button" }, "Stop and throw away");
  const stopSave = h("button", { class: "btn ghost", type: "button" }, "Stop and save");
  const warn = h("p", { class: "muted small" }, info.trained_at ? `Replaces out/${info.name}.pt when it finishes. The current one was saved ${new Date(info.trained_at * 1000).toLocaleString()}.` : `Saves out/${info.name}.pt when it finishes.`);
  const live = h("div");
  body.append(h("div", { class: "card" },
    h("div", { class: "row" },
      h("label", { class: "field" }, "Steps", steps),
      h("label", { class: "field" }, "Learning rate (knob step size)", lr),
      start, stop, stopSave),
    warn,
  ), live);

  let losses = [], samples = [], run = null, timer = null, loop = 0;
  // One polling loop at a time: poll() starts a new one and ends any other, even one waiting for
  // the server. A loop also ends when its tab or page is gone (live is no longer on the page).
  const poll = async (me = ++loop) => {
    clearTimeout(timer);
    try {
      run = await api(`/api/train/status?since=${losses.length}&samples_since=${samples.length}`);
    } catch (e) {
      if (live.isConnected) live.prepend(h("p", { class: "error" }, e.message));
      return;
    }
    if (me !== loop || !live.isConnected) return;
    // A run started in another tab: it has fewer steps than this tab has seen, so start over with it.
    if (run && run.count < losses.length) { losses = []; samples = []; poll(); return; }
    if (run) { losses = losses.concat(run.losses); samples = samples.concat(run.samples); }
    draw();
    if (run && RUNNING.includes(run.state)) timer = setTimeout(() => poll(me), 700);
    else if (run && run.saved) app.refresh();
  };
  start.onclick = async () => {
    const now = app.info; // read now: a run may have saved a checkpoint since this tab was drawn
    if ((now.trained || now.stale) && !confirm(`Replace out/${info.name}.pt with the new run when it finishes?`)) return;
    localStorage.setItem("steps", steps.value);
    try {
      await api("/api/train/start", { arch: info.name, steps: +steps.value, lr: +lr.value });
      losses = []; samples = [];
      poll();
    } catch (e) { live.prepend(h("p", { class: "error" }, e.message)); }
  };
  const stopWith = (save) => async () => {
    try { await api(`/api/train/stop?save=${save}`, {}); } catch (e) { live.prepend(h("p", { class: "error" }, e.message)); }
    poll();
  };
  stop.onclick = stopWith(false);
  stopSave.onclick = stopWith(true);

  let samplesCard = null, samplesShown = -1;
  function draw() {
    const running = run && RUNNING.includes(run.state);
    start.disabled = running; stop.disabled = !running; stopSave.disabled = !running;
    if (!run) { live.replaceChildren(h("div", { class: "card empty" }, h("p", {}, "Nothing has trained yet in this session. Press Train; on a GPU, 1,500 steps take a minute or two."))); return; }
    const last = losses[losses.length - 1];
    const done = last ? last.step : 0;
    const rate = done / Math.max(run.elapsed, 0.1);
    const eta = running && rate > 0 ? ` · about ${Math.ceil((run.steps - done) / rate)} s left` : "";
    const V = info.config.vocab_size;
    const status = {
      starting: "Starting…", saving: `Saving out/${run.arch}.pt…`, running: `Training ${run.arch}: step ${done.toLocaleString()} of ${run.steps.toLocaleString()}${eta}`,
      done: `Done: ${run.arch} trained for ${run.steps.toLocaleString()} steps in ${Math.round(run.elapsed)} s${run.saved ? `, saved to ${run.saved}` : ""}.`,
      stopped: `Stopped at step ${done.toLocaleString()}${run.saved ? `, saved to ${run.saved}` : ", not saved"}.`,
      failed: `Failed: ${run.error}`,
    }[run.state];
    const d = run.detail;
    const vals = losses.filter((x) => x.val !== undefined);
    const kids = [
      h("div", { class: "card" },
        h("p", { class: run.state === "failed" ? "error" : "" }, status),
        h("div", { class: "progress", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": run.steps, "aria-valuenow": done }, h("div", { style: { width: `${(100 * done) / run.steps}%` } })),
      ),
      h("div", { class: "card" },
        h("h2", {}, "Surprise going down"),
        h("p", { class: "muted" }, `Train loss is measured on each batch as it trains; test loss on the 10% it never trains on, every 250 steps. When test loss stops falling but train loss keeps going, the model has started memorizing. The dashed line is pure guessing (ln ${V} = ${Math.log(V).toFixed(2)}).`),
        h("div", { style: { overflowX: "auto" } }, lineChart({
          series: [
            { name: "train", points: thin(losses).map((x) => [x.step, x.loss]), faint: true },
            { name: "test", points: vals.map((x) => [x.step, x.val]), dots: true },
          ],
          refs: [{ y: Math.log(V), label: "guessing" }],
          xMax: Math.max(250, done), width: 760, height: 280, xLabel: "step", yLabel: "loss",
        })),
      ),
    ];
    if (d) {
      const p = d.peek, inp = asTiles(p.input.slice(0, 48));
      kids.push(h("div", { class: "card" },
        h("h2", {}, `What it guesses at step ${d.step.toLocaleString()}`),
        h("p", { class: "muted" }, "The first row of that step's batch. Tick: top guess right. Darker: more probability on the right answer. Watch the ticks spread as it learns."),
        h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "reads"), tiles(inp, { small: true, noId: true })),
        h("div", { class: "row" }, h("span", { class: "small muted", style: { width: "60px" } }, "guess"), tiles(asTiles(p.guess.slice(0, 48)), { small: true, noId: true, mark: (k) => (p.guess[k] === p.target[k] ? "good" : "bad"), color: (k) => [seq(p.p_target[k]), inkOn(p.p_target[k])], tip: (k) => `right answer "${show(p.target[k])}" got ${pct(p.p_target[k])}` })),
        h("div", { class: "split", style: { marginTop: "14px" } },
          h("div", {}, h("h3", {}, "Gradient size per part"), h("p", { class: "muted small" }, "How hard the loss pulls on each part's knobs."), hbars(Object.entries(d.grad).map(([k, v]) => ({ label: k, value: v, color: series(0) })), { width: 360, labelW: 76 })),
          h("div", {}, h("h3", {}, "How far each part moved"), h("p", { class: "muted small" }, "This step's change as a share of the weights' size."), hbars(Object.entries(d.moved).map(([k, v]) => ({ label: k, value: v, text: pct(v), color: series(1) })), { width: 360, labelW: 76 })),
        ),
      ));
    }
    if (samples.length) {
      if (samplesShown !== samples.length) { // rebuilt only when a new sample arrives, not on every poll
        samplesShown = samples.length;
        samplesCard = h("div", { class: "card" },
          h("h2", {}, "What it writes, as it learns"),
          h("p", { class: "muted" }, ["Every 250 steps the model writes 200 characters after ", code(run.prompt), ", the start of the dataset. Newest first: gibberish, then words, then something like the dataset."]),
          h("div", { class: "samples" }, [...samples].reverse().map((sm) => h("article", {}, h("b", { class: "small" }, `step ${sm.step.toLocaleString()}`), h("pre", {}, sm.text)))),
        );
      }
      kids.push(samplesCard);
    }
    live.replaceChildren(...kids);
  }
  poll();
}
