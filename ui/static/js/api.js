// Calls to ui/server.py. Errors carry the server's own sentence, which the pages show as is.

let page = new AbortController();

// A request belongs to the page showing when it was sent. Opening another page cancels it, so a
// slow answer can't land on the next page, and the returned signal tells the page's timers to stop.
export function newPage() {
  page.abort();
  page = new AbortController();
  return page.signal;
}

export async function api(path, body) {
  const res = await fetch(path, {
    signal: page.signal,
    ...(body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = data && data.detail;
    if (!detail) throw new Error(`The server had a problem (${res.status}). The terminal running pixi run ui shows what went wrong.`);
    if (typeof detail === "string") throw new Error(detail);
    // FastAPI's checks of a request: a list of {loc, msg}. Say which field and what's wrong with it.
    throw new Error(detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join("; "));
  }
  return data;
}

// {shape, data: base64 float32} -> {shape, v: Float32Array, at(...index)}
export function arr(a) {
  const bytes = Uint8Array.from(atob(a.data), (c) => c.charCodeAt(0));
  const v = new Float32Array(bytes.buffer);
  const strides = a.shape.map((_, i) => a.shape.slice(i + 1).reduce((x, y) => x * y, 1));
  return { shape: a.shape, v, at: (...i) => v[i.reduce((s, x, k) => s + x * strides[k], 0)] };
}

// A 2-D slice [rows x cols] of an array, as a flat Float32Array; `lead` fixes the leading indices.
export function slice2(a, ...lead) {
  const [rows, cols] = a.shape.slice(lead.length);
  const off = lead.reduce((s, x, k) => s + x * a.shape.slice(k + 1).reduce((p, q) => p * q, 1), 0);
  return { rows, cols, v: a.v.subarray(off, off + rows * cols) };
}
