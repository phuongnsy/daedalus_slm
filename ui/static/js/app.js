// The shell: which architecture and weights are picked, and which page is showing.

import { api } from "./api.js";
import { h } from "./viz.js";
import model from "./pages/model.js";
import text from "./pages/text.js";
import tokens from "./pages/tokens.js";
import inside from "./pages/inside.js";
import train from "./pages/train.js";
import write from "./pages/write.js";
import ship from "./pages/ship.js";

const PAGES = { model, text, tokens, inside, train, write, ship };

export const app = {
  status: null,
  arch: localStorage.getItem("arch") || "llama",
  source: localStorage.getItem("source") || "trained",
  get info() { return this.status.archs.find((a) => a.name === this.arch); },
  // Trained weights when a checkpoint exists, else the untrained model, and say so.
  get effectiveSource() { return this.source === "trained" && !this.info.trained ? "untrained" : this.source; },
  async refresh() {
    this.status = await api("/api/status");
    drawTop();
  },
  params: new URLSearchParams(),
  rerender: () => route(),
};
// The page the address names, or page 1 for an empty or unknown one.
const pageOf = () => { const p = location.hash.slice(1).split("?")[0]; return PAGES[p] ? p : "model"; };
// Pages that ignore a top-bar control; every other page uses both. Page 1 always shows the
// untrained and trained model side by side, and the tokenizer has no architecture or weights.
const USES = { model: ["arch"], tokens: [] };

function drawTop() {
  const box = document.getElementById("archs");
  box.replaceChildren(...app.status.archs.map((a) => h("button", {
    class: "chip", type: "button", "aria-pressed": String(a.name === app.arch), title: a.summary,
    onclick: () => { app.arch = a.name; localStorage.setItem("arch", a.name); drawTop(); route(); },
  }, h("span", { class: `dot${a.trained ? " on" : a.stale ? " stale" : ""}`, title: a.trained ? "trained on this dataset" : a.stale ? "trained on another dataset" : "not trained yet" }), a.name)));
  for (const r of document.querySelectorAll('input[name="source"]')) r.checked = r.value === app.source;
  // Hide a control on a page it doesn't change, so it doesn't look like it does something there.
  const uses = USES[pageOf()] ?? ["arch", "source"];
  box.hidden = !uses.includes("arch");
  document.querySelector(".source").hidden = !uses.includes("source");
  document.querySelector(".topbar").hidden = !uses.length;
  document.getElementById("device").textContent = `Running on ${app.status.device}. Dataset: data/${app.status.dataset}. Filled dot: trained on this dataset; dashed: trained on another dataset.`;
  const note = document.getElementById("notice");
  const page = pageOf();
  const needsModel = ["inside", "write"].includes(page);
  note.hidden = !(needsModel && app.status.data && app.source === "trained" && !app.info.trained);
  note.textContent = app.info && app.info.stale
    ? `out/${app.arch}.pt was trained on another dataset, so this shows the untrained ${app.arch}: random weights that know nothing. Train it on this dataset on the Training page.`
    : `There's no trained ${app.arch} yet (out/${app.arch}.pt), so this shows the untrained one: random weights that know nothing. Train it on the Training page.`;
}

for (const r of document.querySelectorAll('input[name="source"]')) {
  r.addEventListener("change", () => { app.source = r.value; localStorage.setItem("source", r.value); drawTop(); route(); });
}

// The sections of the docs that explain this page (ui/links.py).
function readMore(page) {
  const found = [app.status.docs[page], page === "inside" && app.info.docs].filter(Boolean);
  if (!found.length) return [];
  return [h("p", { class: "readmore" }, "Read more in the docs: ", found.flatMap((d, i) => [i ? " · " : "", h("a", { href: d.url, target: "_blank", rel: "noopener" }, d.title)]))];
}

let current = null;
async function route() {
  const page = pageOf();
  app.params = new URLSearchParams(location.hash.split("?")[1] || "");
  for (const a of document.querySelectorAll(".stages a")) a.setAttribute("aria-current", a.dataset.stage === page ? "page" : "false");
  if (current && current.leave) current.leave();
  const main = document.getElementById("main");
  main.replaceChildren();
  drawTop();
  if (!app.status.data && !["model", "text"].includes(page)) {
    main.append(h("div", { class: "card empty" }, h("h2", {}, "First, the model needs a dataset to read"), h("p", {}, "There's no training text yet."), h("a", { class: "btn", href: "#text" }, "Get the text")));
    return;
  }
  current = PAGES[page];
  try {
    const done = current.render(main, app); // every page adds its introduction before it waits for anything
    main.querySelector(".lede")?.append(...readMore(page));
    await done;
  } catch (e) {
    main.append(h("p", { class: "error" }, e.message));
  }
}

// Reload when the page's files change or the server restarts (see ui/reload.py). Text that a reload
// would lose stops it: then the page says so and waits.
let version = null;
async function watchVersion() {
  let now = null;
  try { now = await api("/api/version"); } catch { /* the server is restarting */ }
  version ??= now;
  if (now && now !== version) {
    const unsaved = [...document.querySelectorAll('textarea, input[type="file"]')].some((el) => el.value !== el.defaultValue);
    if (!unsaved) { location.reload(); return; }
    const bar = document.getElementById("updated");
    if (bar.hidden) {
      bar.replaceChildren("This page was updated. Reloading now would clear the text you entered.", h("button", { class: "btn", type: "button", onclick: () => location.reload() }, "Reload"));
      bar.hidden = false;
    }
  }
  setTimeout(watchVersion, 1000);
}
watchVersion();

addEventListener("hashchange", () => { route(); document.getElementById("main").focus(); });
app.refresh().then(route).catch((e) => {
  document.getElementById("main").append(h("p", { class: "error" }, `The server didn't answer: ${e.message}`));
});
