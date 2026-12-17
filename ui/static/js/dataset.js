// The whole dataset as one bar: the train part, the test part, where you are, and any marked places.

import { h, series, tip } from "./viz.js";

// {total, split, view: [start, end], sel: [start, end], marks: [pos], onJump(pos)}
export function datasetMap(o) {
  const pc = (x) => `${(100 * x) / o.total}%`;
  const bar = h("div", { class: "datasetmap", role: "group", "aria-label": "The whole dataset: click to jump" });
  bar.append(
    h("div", { class: "part", style: { left: 0, width: pc(o.split), background: series(0) } }),
    h("div", { class: "part", style: { left: pc(o.split), width: pc(o.total - o.split), background: series(1) } }),
    h("span", { class: "plabel", style: { left: "6px" } }, `train: characters 0 – ${o.split.toLocaleString()}`),
    h("span", { class: "plabel", style: { right: "6px" } }, `test: ${(o.total - o.split).toLocaleString()}`),
  );
  for (const m of o.marks || []) bar.append(h("span", { class: "mark", style: { left: pc(m) } }));
  if (o.view) bar.append(h("span", { class: "view", style: { left: pc(o.view[0]), width: `max(3px, ${pc(o.view[1] - o.view[0])})` } }));
  if (o.sel) bar.append(h("span", { class: "selmark", style: { left: pc(o.sel[0]) } }));
  if (o.onJump) {
    bar.style.cursor = "pointer";
    bar.addEventListener("click", (e) => {
      const b = bar.getBoundingClientRect();
      o.onJump(Math.round(((e.clientX - b.left) / b.width) * o.total));
    });
    tip(bar, (e) => (e ? `character ${Math.round(((e.clientX - bar.getBoundingClientRect().left) / bar.getBoundingClientRect().width) * o.total).toLocaleString()}: click to read it` : "Click to jump"));
  }
  return bar;
}

export const partName = (p) => ({ train: "the train part: the model learns from it", test: "the test part: the model never trains on it", both: "both parts: it crosses the cut" })[p];
