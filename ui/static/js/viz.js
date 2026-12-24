// Small drawing helpers: type tiles, heatmaps, bar charts, a line chart and a shared tooltip.

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid instanceof Node ? kid : String(kid));
  return el;
}

const SVG = "http://www.w3.org/2000/svg";
export function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid) el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return el;
}

// How a character is drawn: newline and space get visible stand-ins.
export const show = (ch) => (ch === "\n" ? "↵" : ch === " " ? "␣" : ch);
export const fmt = (x, d = 3) => (Math.abs(x) >= 1000 ? Math.round(x).toLocaleString() : Number(x).toFixed(d));
export const pct = (p) => (p >= 0.995 ? "100%" : p < 0.001 ? "<0.1%" : `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`);

// ---- tooltip -------------------------------------------------------------------------------
const tipEl = () => document.getElementById("tip");
function showTip(text, x, y) {
  const t = tipEl();
  t.textContent = text;
  t.hidden = false;
  const w = t.offsetWidth, hgt = t.offsetHeight;
  t.style.left = `${Math.min(x + 14, innerWidth - w - 8)}px`;
  t.style.top = `${Math.min(y + 14, innerHeight - hgt - 8)}px`;
}
const hideTip = () => { tipEl().hidden = true; };
// Read aloud by screen readers. Only keyboard moves write here: the pointer's tooltip changes on
// every mouse move, which would be read out without end.
const say = (text) => { document.getElementById("say").textContent = text; };
export function tip(el, text) {
  el.addEventListener("mousemove", (e) => showTip(typeof text === "function" ? text(e) : text, e.clientX, e.clientY));
  el.addEventListener("mouseleave", hideTip);
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(), t = typeof text === "function" ? text() : text; showTip(t, r.left, r.bottom); say(t); });
  el.addEventListener("blur", hideTip);
  return el;
}

// The keyboard's way to what the pointer shows: Tab to a picture, then the arrow keys move a cursor
// over its rows and columns, and each value is shown and read aloud. at(r, k) is where the cursor
// is on screen. Starts on the last row, the one the pictures point at.
function cursor(el, rows, cols, text, at) {
  let r = rows - 1, k = 0;
  el.tabIndex = 0;
  const showAt = () => { const t = text(r, k), [x, y] = at(r, k); showTip(t, x, y); say(t); };
  el.addEventListener("focus", showAt);
  el.addEventListener("blur", hideTip);
  el.addEventListener("keydown", (e) => {
    const move = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1], Home: [0, -cols], End: [0, cols] }[e.key];
    if (!move) return;
    r = Math.max(0, Math.min(rows - 1, r + move[0]));
    k = Math.max(0, Math.min(cols - 1, k + move[1]));
    showAt();
    e.preventDefault();
    e.stopPropagation(); // the arrows move the cursor here, not the page's steps
  });
  return () => [r, k];
}
// Where cell (r, k) of a rows × cols picture is, as a screen point.
const cellAt = (el, rows, cols) => (r, k) => {
  const b = el.getBoundingClientRect();
  return [b.left + ((k + 0.5) / cols) * b.width, b.top + ((r + 0.5) / rows) * b.height];
};
const rectOf = (el) => { const b = el.getBoundingClientRect(); return [b.left, b.bottom]; };

// ---- colors --------------------------------------------------------------------------------
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches;
const hex = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16));
const mix = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
const css = (c) => `rgb(${c.join(",")})`;
function ramp(stops, t) {
  t = Math.max(0, Math.min(1, t));
  const x = t * (stops.length - 1), i = Math.min(Math.floor(x), stops.length - 2);
  return mix(stops[i], stops[i + 1], x - i);
}
const SEQ_LIGHT = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"].map(hex);
const SEQ_DARK = ["#171c24", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"].map(hex);
// An amount from 0 to 1: one blue, from the surface (nothing) to deep (all).
const seqRGB = (t) => ramp(dark() ? SEQ_DARK : SEQ_LIGHT, t);
export const seq = (t) => css(seqRGB(t));
// A signed value from -1 to 1: blue below zero, gray at zero, red above.
function divRGB(t) {
  const [neg, mid, pos] = dark() ? ["#338ced", "#383838", "#eb6263"] : ["#2370cd", "#efefef", "#ec4647"];
  return t < 0 ? mix(hex(mid), hex(neg), Math.min(1, -t)) : mix(hex(mid), hex(pos), Math.min(1, t));
}
export const div = (t) => css(divRGB(t));
export const series = (i) => (dark() ? ["#338ced", "#e76624", "#00a888"] : ["#257de0", "#f47230", "#00b894"])[i];
// Text on a seq() fill: dark ink on the light half, white on the deep half (reversed in dark mode).
export const inkOn = (t) => ((t > 0.55) !== dark() ? "#ffffff" : "#16202e");

function legendSeq(lo, hi, what) {
  const g = Array.from({ length: 8 }, (_, i) => seq(i / 7)).join(",");
  return h("div", { class: "legend" }, h("span", {}, lo), h("span", { class: "ramp", style: { background: `linear-gradient(90deg,${g})` } }), h("span", {}, hi), what && h("span", {}, what));
}
function legendDiv(max, what) {
  const g = Array.from({ length: 9 }, (_, i) => div(i / 4 - 1)).join(",");
  return h("div", { class: "legend" }, h("span", {}, `−${fmt(max, 2)}`), h("span", { class: "ramp", style: { background: `linear-gradient(90deg,${g})` } }), h("span", {}, `+${fmt(max, 2)}`), what && h("span", {}, what));
}

// ---- type tiles ----------------------------------------------------------------------------
// items: [{ch, id}]. opts: small, color(i) -> [bg, ink], mark(i) -> "good"|"bad", tip(i), onClick(i), sel, dim(i), fresh(i)
export function tiles(items, opts = {}) {
  const wrap = h("div", { class: `tiles${opts.small ? " small" : ""}` });
  items.forEach((it, i) => {
    const ws = it.ch === " " || it.ch === "\n";
    const t = h(opts.onClick ? "button" : "span", {
      class: ["tile", ws && "ws", opts.dim && opts.dim(i) && "dim", opts.fresh && opts.fresh(i) && "new", opts.sel === i && "sel", it.id === null && !opts.noId && "bad-ch"].filter(Boolean).join(" "),
      type: opts.onClick ? "button" : undefined,
      onclick: opts.onClick && (() => opts.onClick(i)),
      "aria-label": opts.onClick ? `${ws ? (it.ch === " " ? "space" : "newline") : it.ch}, position ${i}` : undefined,
    }, h("span", { class: "ch" }, show(it.ch)), opts.noId ? null : h("span", { class: "id" }, it.id ?? "?"));
    if (opts.color) {
      const [bg, ink] = opts.color(i);
      t.style.background = bg;
      if (ink) { t.style.color = ink; t.querySelectorAll(".id").forEach((el) => { el.style.color = ink; }); }
    }
    if (opts.mark) {
      const m = opts.mark(i);
      if (m) t.append(h("span", { class: `mark ${m}`, "aria-label": m === "good" ? "right" : "wrong" }, m === "good" ? "✓" : "✗"));
    }
    if (opts.tip && opts.onClick) tip(t, () => opts.tip(i));
    else if (opts.tip) t.addEventListener("mousemove", (e) => showTip(opts.tip(i), e.clientX, e.clientY)), t.addEventListener("mouseleave", hideTip);
    wrap.append(t);
  });
  // Tiles that only show a tip are one stop for the keyboard, not one per letter.
  if (opts.tip && !opts.onClick && items.length) cursor(wrap, 1, items.length, (_, i) => opts.tip(i), (_, i) => rectOf(wrap.children[i]));
  return wrap;
}

// One row of numbers as colored columns, with the written-out ones outlined.
export function strip(v, tipText, outlined = []) {
  const n = v.length, w = 6, max = Math.max(1e-9, ...v.map(Math.abs));
  const svg = s("svg", { viewBox: `0 0 ${n * w} 20`, preserveAspectRatio: "none", class: "strip", role: "img", "aria-label": `${n} numbers` },
    [...v].map((x, i) => s("rect", { x: i * w, y: 0, width: w, height: 20, fill: div(x / max) })),
    outlined.map((i) => s("rect", { x: i * w, y: 0.5, width: w, height: 19, fill: "none", class: "outline" })));
  svg.addEventListener("mousemove", (e) => {
    const b = svg.getBoundingClientRect(), i = Math.min(n - 1, Math.floor(((e.clientX - b.left) / b.width) * n));
    showTip(tipText(i), e.clientX, e.clientY);
  });
  svg.addEventListener("mouseleave", hideTip);
  cursor(svg, 1, n, (_, i) => tipText(i), cellAt(svg, 1, n));
  return svg;
}

// Many rows of numbers at once, one pixel per number, each row scaled to its own largest; the
// last row is outlined. scale "div" is signed (red above zero, blue below), "seq" is 0 to 1.
export function block(v, rows, tipText, height, scale = "div") {
  const cols = v.length / rows, color = scale === "div" ? divRGB : seqRGB;
  const c = h("canvas", { width: cols, height: rows, role: "img", "aria-label": `${rows} rows of ${cols} numbers` });
  const g = c.getContext("2d"), img = g.createImageData(cols, rows);
  for (let r = 0; r < rows; r++) {
    let max = 1e-9;
    for (let k = 0; k < cols; k++) max = Math.max(max, Math.abs(v[r * cols + k]));
    for (let k = 0; k < cols; k++) img.data.set([...color(v[r * cols + k] / max), 255], 4 * (r * cols + k));
  }
  g.putImageData(img, 0, 0);
  c.addEventListener("mousemove", (e) => {
    const b = c.getBoundingClientRect();
    const r = Math.min(rows - 1, Math.floor(((e.clientY - b.top) / b.height) * rows)), k = Math.min(cols - 1, Math.floor(((e.clientX - b.left) / b.width) * cols));
    showTip(tipText(r, k, v[r * cols + k]), e.clientX, e.clientY);
  });
  c.addEventListener("mouseleave", hideTip);
  cursor(c, rows, cols, (r, k) => tipText(r, k, v[r * cols + k]), cellAt(c, rows, cols));
  return h("div", { class: "block", style: { height: `${height}px` } }, c,
    h("span", { class: "last", style: { top: `${((rows - 1) / rows) * 100}%`, height: `${100 / rows}%` } }));
}

// ---- heatmap -------------------------------------------------------------------------------
// {rows, cols, v (flat), scale: "seq"|"div", max, cell: [w, h], tip(r, c, value), onClick(r, c), mark(r, c),
//  rowLabels, colLabels: one character per row / column, drawn in a gutter}
export function heatmap(o) {
  const [cw, ch] = o.cell || [Math.max(2, Math.min(18, Math.floor(720 / o.cols))), Math.max(2, Math.min(18, Math.floor(420 / o.rows)))];
  const L = o.rowLabels ? 16 : 0, Tp = o.colLabels ? 16 : 0;
  const c = h("canvas", { width: L + o.cols * cw, height: Tp + o.rows * ch, role: "img", "aria-label": o.label || "heatmap" });
  const g = c.getContext("2d");
  let max = o.max;
  if (!max) { max = 1e-9; for (const x of o.v) max = Math.max(max, Math.abs(x)); }
  g.fillStyle = getComputedStyle(document.body).color;
  g.font = "11px Consolas, monospace"; g.textAlign = "center"; g.textBaseline = "middle";
  if (o.rowLabels) o.rowLabels.forEach((t, r) => g.fillText(show(t), L / 2, Tp + r * ch + ch / 2));
  if (o.colLabels) o.colLabels.forEach((t, k) => g.fillText(show(t), L + k * cw + cw / 2, Tp / 2));
  for (let r = 0; r < o.rows; r++) for (let k = 0; k < o.cols; k++) {
    const x = o.v[r * o.cols + k];
    g.fillStyle = o.scale === "div" ? div(x / max) : seq(x / max);
    g.fillRect(L + k * cw, Tp + r * ch, cw, ch);
    if (o.mark && o.mark(r, k)) { g.strokeStyle = dark() ? "#e7ebf1" : "#16202e"; g.lineWidth = 2; g.strokeRect(L + k * cw + 1, Tp + r * ch + 1, cw - 2, ch - 2); }
  }
  const at = (e) => {
    const b = c.getBoundingClientRect();
    const x = ((e.clientX - b.left) / b.width) * c.width - L, y = ((e.clientY - b.top) / b.height) * c.height - Tp;
    const k = Math.floor(x / cw), r = Math.floor(y / ch);
    return [Math.max(0, Math.min(o.rows - 1, r)), Math.max(0, Math.min(o.cols - 1, k))];
  };
  if (o.tip) c.addEventListener("mousemove", (e) => { const [r, k] = at(e); showTip(o.tip(r, k, o.v[r * o.cols + k]), e.clientX, e.clientY); });
  c.addEventListener("mouseleave", hideTip);
  if (o.onClick) c.addEventListener("click", (e) => o.onClick(...at(e)));
  if (o.tip) {
    const where = cursor(c, o.rows, o.cols, (r, k) => o.tip(r, k, o.v[r * o.cols + k]), (r, k) => {
      const b = c.getBoundingClientRect(), sx = b.width / c.width, sy = b.height / c.height;
      return [b.left + (L + (k + 0.5) * cw) * sx, b.top + (Tp + (r + 0.5) * ch) * sy];
    });
    if (o.onClick) c.addEventListener("keydown", (e) => { if (e.key === "Enter") o.onClick(...where()); });
  }
  const legend = o.scale === "div" ? legendDiv(max, o.what) : legendSeq("0", fmt(max, 2), o.what);
  return h("div", { class: "heat" }, c, o.legend === false ? null : legend);
}

// ---- bars ----------------------------------------------------------------------------------
// Horizontal bars: items [{label, value, color, tip, faded}]. Labels are text in the text ink.
export function hbars(items, o = {}) {
  const rowH = o.rowH || 20, labelW = o.labelW || 44, width = o.width || 360, valueW = 58;
  const max = o.max ?? Math.max(1e-9, ...items.map((d) => Math.abs(d.value)));
  const min = Math.min(0, ...items.map((d) => d.value));
  const span = max - min || 1, plotW = width - labelW - valueW;
  const x0 = labelW + ((0 - min) / span) * plotW;
  const svg = s("svg", { class: "chart", width, height: items.length * rowH + 4, role: "img", "aria-label": o.label || "bar chart" });
  items.forEach((d, i) => {
    const y = i * rowH + 2;
    const x1 = labelW + ((d.value - min) / span) * plotW;
    const g = s("g", { opacity: d.faded ? 0.3 : 1 });
    g.append(s("text", { x: labelW - 6, y: y + rowH * 0.68, "text-anchor": "end", class: "lbl tick" }, d.label));
    g.append(s("rect", { x: Math.min(x0, x1), y: y + 3, width: Math.max(1, Math.abs(x1 - x0)), height: rowH - 6, rx: 3, fill: d.color || series(0) }));
    g.append(s("text", { x: width - valueW + 6, y: y + rowH * 0.68, class: "tick" }, d.text ?? fmt(d.value, o.digits ?? 3)));
    g.append(s("rect", { x: 0, y, width, height: rowH, fill: "transparent" }));
    if (d.tip) g.addEventListener("mousemove", (e) => showTip(d.tip, e.clientX, e.clientY)), g.addEventListener("mouseleave", hideTip);
    svg.append(g);
  });
  // Without a tip, the label and value are already text in the picture.
  if (items.some((d) => d.tip)) cursor(svg, items.length, 1, (i) => items[i].tip ?? `${items[i].label}: ${items[i].text ?? fmt(items[i].value)}`, (i) => rectOf(svg.children[i]));
  if (min < 0) svg.append(s("line", { x1: x0, x2: x0, y1: 0, y2: items.length * rowH + 4, class: "axis" }));
  return svg;
}

// Vertical columns with a character under each: values[i] for labels[i].
export function vbars(values, labels, o = {}) {
  const colW = o.colW || 12, height = o.height || 140, lab = 18;
  const max = o.max || Math.max(1e-9, ...values);
  const svg = s("svg", { class: "chart", width: values.length * colW + 2, height: height + lab, role: "img", "aria-label": o.label || "column chart" });
  values.forEach((v, i) => {
    const bh = Math.max(v > 0 ? 1 : 0, (v / max) * (height - 4));
    const g = s("g");
    g.append(s("rect", { x: i * colW + 1, y: height - bh, width: colW - 2, height: bh, rx: Math.min(3, (colW - 2) / 2), fill: o.color ? o.color(i) : series(0) }));
    g.append(s("text", { x: i * colW + colW / 2 + 1, y: height + 13, "text-anchor": "middle", class: "lbl tick" }, show(labels[i])));
    g.append(s("rect", { x: i * colW, y: 0, width: colW, height: height + lab, fill: "transparent" }));
    if (o.tip) g.addEventListener("mousemove", (e) => showTip(o.tip(i), e.clientX, e.clientY)), g.addEventListener("mouseleave", hideTip);
    svg.append(g);
  });
  if (o.tip) cursor(svg, 1, values.length, (_, i) => o.tip(i), cellAt(svg, 1, values.length));
  svg.append(s("line", { x1: 0, x2: values.length * colW + 2, y1: height, y2: height, class: "axis" }));
  return svg;
}

// ---- line chart ----------------------------------------------------------------------------
// series: [{name, points: [[x, y]], dots}], refs: [{y, label}]. One y axis.
export function lineChart({ series: lines, refs = [], width = 640, height = 260, xLabel = "", yLabel = "", xMax, onClick }) {
  const m = { l: 44, r: 90, t: 10, b: 30 };
  const pts = lines.flatMap((l) => l.points);
  const X = xMax ?? Math.max(1, ...pts.map((p) => p[0]));
  const ys = [...pts.map((p) => p[1]), ...refs.map((r) => r.y)];
  const Y1 = Math.max(1, ...ys) * 1.05, Y0 = 0;
  const sx = (x) => m.l + (x / X) * (width - m.l - m.r), sy = (y) => m.t + (1 - (y - Y0) / (Y1 - Y0)) * (height - m.t - m.b);
  const svg = s("svg", { class: "chart", width, height, role: "img", "aria-label": `${yLabel} by ${xLabel}` });
  for (let i = 0; i <= 4; i++) {
    const y = Y0 + ((Y1 - Y0) * i) / 4;
    svg.append(s("line", { x1: m.l, x2: width - m.r, y1: sy(y), y2: sy(y), class: "grid" }));
    svg.append(s("text", { x: m.l - 6, y: sy(y) + 4, "text-anchor": "end", class: "tick" }, y.toFixed(1)));
  }
  for (let i = 0; i <= 4; i++) svg.append(s("text", { x: sx((X * i) / 4), y: height - 10, "text-anchor": "middle", class: "tick" }, Math.round((X * i) / 4).toLocaleString()));
  svg.append(s("text", { x: width - m.r + 48, y: height - 10, "text-anchor": "start" }, xLabel));
  for (const r of refs) {
    svg.append(s("line", { x1: m.l, x2: width - m.r, y1: sy(r.y), y2: sy(r.y), class: "axis", "stroke-dasharray": "4 4" }));
    svg.append(s("text", { x: width - m.r + 6, y: sy(r.y) + 4 }, r.label));
  }
  lines.forEach((l, i) => {
    const color = l.color || series(i);
    if (!l.points.length) return;
    if (l.dots) for (const [x, y] of l.points) svg.append(s("circle", { cx: sx(x), cy: sy(y), r: 4, fill: color, stroke: "var(--card)", "stroke-width": 2 }));
    else svg.append(s("path", { d: l.points.map(([x, y], k) => `${k ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(""), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", opacity: l.faint ? 0.45 : 1 }));
  });
  // Name each line at its end; push names apart so they never overlap.
  const ends = lines.filter((l) => l.points.length && !l.noLabel).map((l) => { const [x, y] = l.points[l.points.length - 1]; return { name: l.name, x: sx(x), y: sy(y) + 4 }; }).sort((a, b) => a.y - b.y);
  ends.forEach((e, k) => { if (k && e.y - ends[k - 1].y < 13) e.y = ends[k - 1].y + 13; svg.append(s("text", { x: e.x + 8, y: e.y, class: "lbl" }, e.name)); });
  // crosshair: nearest step, every series' value there
  const cross = s("line", { y1: m.t, y2: height - m.b, class: "axis", visibility: "hidden" });
  svg.append(cross);
  svg.append(s("rect", { x: m.l, y: m.t, width: width - m.l - m.r, height: height - m.t - m.b, fill: "transparent" }));
  // Every line's value nearest to step x, with the crosshair moved there.
  const readAt = (x) => {
    const lines_ = lines.map((l) => {
      let best = null;
      for (const p of l.points) if (!best || Math.abs(p[0] - x) < Math.abs(best[0] - x)) best = p;
      return best && `${l.name}: ${best[1].toFixed(3)} (step ${best[0]})`;
    }).filter(Boolean);
    cross.setAttribute("x1", sx(Math.max(0, Math.min(X, x)))); cross.setAttribute("x2", sx(Math.max(0, Math.min(X, x))));
    cross.setAttribute("visibility", lines_.length ? "visible" : "hidden");
    return lines_.join("\n");
  };
  svg.addEventListener("mousemove", (e) => {
    const b = svg.getBoundingClientRect();
    const text = readAt(((e.clientX - b.left - m.l) / (width - m.l - m.r)) * X);
    if (text) showTip(text, e.clientX, e.clientY);
  });
  const longest = lines.reduce((a, l) => (l.points.length > a.length ? l.points : a), []);
  if (longest.length) cursor(svg, 1, longest.length, (_, k) => readAt(longest[k][0]), (_, k) => { const b = svg.getBoundingClientRect(); return [b.left + sx(longest[k][0]), b.top + m.t]; });
  svg.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  if (onClick) {
    svg.style.cursor = "pointer";
    svg.addEventListener("click", (e) => { const b = svg.getBoundingClientRect(); onClick(((e.clientX - b.left - m.l) / (width - m.l - m.r)) * X); });
  }
  return svg;
}

// ---- step-through --------------------------------------------------------------------------
// steps: [{name, render() -> Node}]. Back/Next buttons and the arrow keys move between them.
export function stepper(steps, start = 0, onChange, { names = true } = {}) {
  let at = start;
  const bar = h("div", { class: "stepper", role: "group", "aria-label": "Steps" });
  const body = h("div");
  const back = h("button", { class: "btn ghost", type: "button", onclick: () => go(at - 1) }, "← Back");
  const next = h("button", { class: "btn", type: "button", onclick: () => go(at + 1) }, "Next →");
  function go(i) {
    at = Math.max(0, Math.min(steps.length - 1, i));
    bar.querySelectorAll(".step").forEach((b, k) => { b.setAttribute("aria-current", k === at ? "step" : "false"); b.classList.toggle("done", k < at); });
    back.disabled = at === 0; next.disabled = at === steps.length - 1;
    // A step that fails says so, instead of leaving the page looking stuck on the last one.
    try { body.replaceChildren(steps[at].render()); } catch (e) { body.replaceChildren(h("p", { class: "error" }, `This step couldn't be drawn: ${e.message}`)); console.error(e); }
    if (onChange) onChange(at);
  }
  if (names) steps.forEach((st, i) => bar.append(h("button", { class: "step", type: "button", onclick: () => go(i) }, `${i + 1}. ${st.name}`)));
  else bar.append(h("span", { class: "muted small" }, "← → keys move too"));
  bar.append(h("div", { class: "stepnav" }, back, next));
  const root = h("div", { class: "stepper-root", tabindex: "-1" }, bar, body);
  root.addEventListener("keydown", (e) => {
    if (e.target.matches("input, textarea, select")) return;
    if (e.key === "ArrowRight") { go(at + 1); e.preventDefault(); }
    if (e.key === "ArrowLeft") { go(at - 1); e.preventDefault(); }
  });
  root.go = go;
  go(at);
  return root;
}

export function lede(eli5, real) {
  return h("div", { class: "lede" }, h("p", { class: "eli5" }, eli5), real && h("p", { class: "real" }, ...[real].flat()));
}

export const code = (t) => h("code", {}, t);
