// Export to GGUF and check llama.cpp writes the same text.

import { api } from "../api.js";
import { code, h, lede } from "../viz.js";

export default {
  async render(main, app) {
    const info = app.info;
    main.append(h("h1", {}, "Into llama.cpp"));
    main.append(lede(
      "Pack the model's numbers into one file that a different program, llama.cpp, can run. If both programs write exactly the same letters, the packing was right.",
      ["daedalus_slm/export.py writes ", code(`out/${info.name}.gguf`), `: the settings, the ${info.config.vocab_size}-letter vocabulary and every weight under llama.cpp's names. Then both write greedily (always the top letter, top-k 1), so the two texts must match letter for letter. `, code("pixi run test-export"), " runs the same check for every trained model."],
    ));
    if (!info.trained) {
      main.append(h("div", { class: "card empty" }, h("h2", {}, `There's no trained ${info.name} yet`), h("p", {}, "An untrained model's scores are almost tied, so tiny rounding differences between the two programs would flip its choices and the check would mean nothing. Train it first."), h("a", { class: "btn", href: "#train" }, "Go to Training")));
      return;
    }
    const go = h("button", { class: "btn", type: "button" }, `Export ${info.name} and compare`);
    const out = h("div");
    main.append(h("div", { class: "card" }, h("div", { class: "row" }, go, app.status.llama_cpp ? null : h("span", { class: "error" }, "llama-simple isn't on the PATH: start this page with pixi run ui.")), out));
    go.onclick = async () => {
      go.disabled = true;
      out.replaceChildren(h("p", { class: "muted" }, "Exporting and running llama.cpp…"));
      try { out.replaceChildren(result(await api("/api/export", { arch: info.name }))); } catch (e) { out.replaceChildren(h("p", { class: "error" }, e.message)); }
      go.disabled = false;
    };
  },
};

function result(r) {
  const kids = [h("p", {}, `Wrote ${r.path}, ${(r.bytes / 1e6).toFixed(1)} MB.`)];
  if (r.error) return h("div", {}, ...kids, h("p", { class: "error" }, "llama.cpp failed:"), h("pre", { class: "textout" }, r.error));
  const a = r.pytorch, b = r.llama_cpp;
  let first = -1;
  for (let i = 0; i < Math.max(a.length, b.length); i++) if (a[i] !== b[i]) { first = i; break; }
  const mark = (text) => {
    if (first < 0) return h("pre", { class: "textout diff" }, h("span", { class: "same" }, text));
    return h("pre", { class: "textout diff" }, h("span", { class: "same" }, text.slice(0, first)), h("span", { class: "differ" }, text.slice(first) || "(ends here)"));
  };
  kids.push(first < 0
    ? h("p", {}, h("b", { style: { color: "var(--good-ink)" } }, "✓ Same text, letter for letter."), ` All ${a.length} characters match.`)
    : h("p", { class: "error" }, `The texts differ from character ${first} on (highlighted).`));
  kids.push(h("div", { class: "split" }, h("div", {}, h("h3", {}, "PyTorch"), mark(a)), h("div", {}, h("h3", {}, "llama.cpp"), mark(b))));
  return h("div", {}, ...kids);
}
