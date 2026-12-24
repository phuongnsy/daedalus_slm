"""Record what happens inside a model on one piece of text, for the web UI.

Nothing here changes a model's math. The numbers come from the models' own code:
- Attention weights: the real `causal_attention`, called again with an identity matrix as the
  values, so it returns its weights (weights @ I = weights).
- Delta-rule states (rwkv7, qwen35): the real `delta_rule`, read with one unit vector per key
  channel, so each read returns one column of the state.
- Mixture-of-experts routing: the layer's own router.
- Mamba-2: its scan is rebuilt here to expose dt, the mixing matrix and the state; tests/test_ui.py
  checks the rebuilt layer gives the module's own output.
"""

import inspect
import textwrap
import threading
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

from daedalus_slm.archs import ARCHS, mamba2, qwen3moe

ROOT = Path(__file__).parent.parent


def source(model):
    """The code one pass runs: the model's logits() and each layer class's forward().

    blocks has one entry per layer class, and layers[i] is the entry for model.layers[i].
    """

    def where(fn):
        lines, start = inspect.getsourcelines(fn)
        file = Path(inspect.getsourcefile(fn)).resolve().relative_to(ROOT).as_posix()
        return {"name": fn.__qualname__, "file": file, "line": start, "code": textwrap.dedent("".join(lines))}

    classes = list(dict.fromkeys(type(layer) for layer in model.layers))
    return {
        "logits": where(type(model).logits),
        "blocks": [where(c.forward) for c in classes],
        "layers": [classes.index(type(layer)) for layer in model.layers],
    }


_local = threading.local()  # calls are recorded only in the thread that asked, never in training


def _recorded(name, fn):
    def wrapper(*args, **kwargs):
        out = fn(*args, **kwargs)
        calls = getattr(_local, "calls", None)
        if calls is not None:
            calls.append({"fn": name, "original": fn, "layer": _local.layer, "args": args, "kwargs": kwargs})
        return out

    wrapper.original = fn
    return wrapper


# The architectures import these functions by name, so wrap each module's own reference.
for _module in ARCHS.values():
    for _name in ("causal_attention", "delta_rule"):
        _fn = getattr(_module, _name, None)
        if _fn is not None and not hasattr(_fn, "original"):
            setattr(_module, _name, _recorded(_name, _fn))


def layer_kind(model, i):
    """A short name for what layer i does instead of (or as well as) attention."""
    c = model.config
    if c.arch == "gemma3":
        return f"local attention (last {c.window})" if c.is_local(i) else "global attention"
    if c.arch == "qwen35":
        return "Gated DeltaNet" if c.is_linear(i) else "gated attention"
    return {
        "llama": "attention",
        "gpt2": "attention",
        "qwen3": "attention",
        "qwen3moe": "attention + experts",
        "mamba2": "Mamba-2 state",
        "rwkv7": "RWKV-7 state",
    }[c.arch]


def head(model, h):
    """The output layer: final norm, then one score per vocabulary entry."""
    h = model.norm(h)
    return F.linear(h, output_weight(model))


def output_weight(model):
    """The output layer's (vocab, dim) weights: its own, or the embedding's when the two are tied."""
    return model.output.weight if hasattr(model, "output") else model.embed.weight


@torch.no_grad()
def last_step(model, ids):
    """The output layer at the last position: its input vector and the model's own scores.

    Every model ends with scores = output_weight @ norm(x), so score c is the sum of
    vector[i] * weight[c, i]; tests/test_ui.py checks that against these scores.
    """
    seen, me = {}, threading.get_ident()

    def hook(module, args, out):
        if threading.get_ident() == me and "vector" not in seen:  # not another request's pass
            seen["vector"] = out[0, -1]

    hook = model.norm.register_forward_hook(hook)
    try:
        logits = model.logits(torch.tensor([ids], device=next(model.parameters()).device))[0, -1]
    finally:
        hook.remove()
    return seen["vector"], logits


@contextmanager
def _record(model):
    """Record each layer's input and output, and the functions it calls, in this thread.

    Hooks sit on the model, which other requests may be running at the same moment, so each hook
    first checks that the pass it sees belongs to this recording.
    """
    seen = {"inputs": [], "outputs": [], "moe": {}, "mamba": {}, "parts": [[] for _ in model.layers]}
    _local.calls, _local.layer, _local.seen = [], None, seen
    hooks = []
    mine = lambda: getattr(_local, "seen", None) is seen

    def before(i):
        def hook(module, args):
            if mine():
                _local.layer = i
                seen["inputs"].append(args[0])

        return hook

    def after(module, args, out):
        if mine():
            seen["outputs"].append(out[0] if isinstance(out, tuple) else out)

    def keep(name, i):
        def hook(module, args):
            if mine():
                seen[name][i] = args[0]

        return hook

    def part(i, name):
        def hook(module, args, out):
            if mine():
                out = out[0] if isinstance(out, tuple) else out
                seen["parts"][i].append((name, module, args[0][0], out[0]))

        return hook

    for i, layer in enumerate(model.layers):
        hooks.append(layer.register_forward_pre_hook(before(i)))
        for name, child in layer.named_children():
            hooks.append(child.register_forward_hook(part(i, name)))
        hooks.append(layer.register_forward_hook(after))
        if isinstance(getattr(layer, "moe", None), qwen3moe.MoE):
            hooks.append(layer.moe.register_forward_pre_hook(keep("moe", i)))
        if isinstance(getattr(layer, "mixer", None), mamba2.Mixer):
            hooks.append(layer.mixer.register_forward_pre_hook(keep("mamba", i)))
    try:
        yield seen
    finally:
        seen["calls"] = _local.calls
        _local.calls = _local.seen = None
        for h in hooks:
            h.remove()


def attention_weights(call):
    """(heads, T, T): how much each position (row) takes from each earlier position (column)."""
    q, k, v = call["args"][:3]
    T = q.shape[2]
    eye = torch.eye(T, device=q.device).expand(v.shape[0], v.shape[1], T, T)
    return call["original"](q, k, eye, *call["args"][3:], **call["kwargs"])[0]


def delta_states(call, h):
    """(T, value, key): head h's delta-rule state after each token."""
    r, w, k, v, a, b = (t[:1, :, h : h + 1] for t in call["args"])
    N = k.shape[-1]
    unit = torch.eye(N, device=k.device)[:, None, None, :].expand(N, r.shape[1], 1, N)
    batch = lambda t: t.expand(N, *t.shape[1:])
    cols = call["original"](unit, batch(w), batch(k), batch(v), batch(a), batch(b))  # (key j, T, 1, value)
    return cols[:, :, 0].permute(1, 2, 0)


def mamba_scan(mixer, u):
    """Mixer.forward rebuilt to keep its internals. Returns the output and a dict of internals."""
    c, H, P, N, G = mixer.c, mixer.n_heads, mixer.c.head_dim, mixer.c.d_state, mixer.c.n_groups
    B_, T, _ = u.shape
    z, xBC, dt = mixer.inp(u).split([c.inner_dim, c.inner_dim + 2 * G * N, H], dim=-1)
    xBC = F.silu(mixer.conv(xBC.transpose(1, 2))[..., :T].transpose(1, 2))
    x, Bm, Cm = xBC.split([c.inner_dim, G * N, G * N], dim=-1)
    x = x.view(B_, T, H, P)
    Bm = Bm.view(B_, T, G, N).repeat_interleave(H // G, dim=2)
    Cm = Cm.view(B_, T, G, N).repeat_interleave(H // G, dim=2)
    dt = F.softplus(dt + mixer.dt_bias)
    A = -torch.exp(mixer.A_log)

    cum = torch.cumsum(dt * A, dim=1).transpose(1, 2)
    diff = cum[..., :, None] - cum[..., None, :]
    causal = torch.ones(T, T, dtype=torch.bool, device=u.device).tril()
    decay = torch.exp(diff.masked_fill(~causal, float("-inf")))
    scores = torch.einsum("bthn,bshn->bhts", Cm, Bm) * decay
    y = torch.einsum("bhts,bshp->bthp", scores, x * dt[..., None]) + mixer.D[:, None] * x

    y = (y.reshape(B_, T, -1) * F.silu(z)).view(B_, T, G, -1)
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + c.eps)
    out = mixer.out(y.reshape(B_, T, -1) * mixer.norm)
    return out, {"dt": dt[0], "mix": scores[0], "x": x[0], "B": Bm[0], "C": Cm[0], "A": A, "D": mixer.D}


def mamba_states(internals, h):
    """(T, head_dim, d_state): head h's state after each token, S_t = exp(dt A) S + dt x B^T."""
    dt, x, Bm, A = internals["dt"][:, h], internals["x"][:, h], internals["B"][:, h], internals["A"][h]
    S = x.new_zeros(x.shape[-1], Bm.shape[-1])
    states = []
    for t in range(len(dt)):
        S = torch.exp(dt[t] * A) * S + dt[t] * x[t][:, None] * Bm[t][None, :]
        states.append(S)
    return torch.stack(states)


def layer_steps(parts, x_in, x_out):
    """What ran inside one layer, in order, for every position at once.

    parts are the layer's own modules as they ran: (name, module, input, output). Between two of
    them the code may do math with no weights; when that math is adding the result back to the
    running total, the numbers show it (input == total + previous output) and it is named "add".
    """
    close = lambda a, b: a.shape == b.shape and torch.allclose(a, b, rtol=1e-4, atol=1e-4)
    steps, total, prev = [], x_in, None
    for name, module, inp, out in parts:
        if prev is not None and not close(inp, prev) and not close(inp, total):
            kind = "add" if prev.shape == total.shape and close(inp, total + prev) else "math"
            total = inp if kind == "add" else total
            steps.append({"name": kind, "kind": kind, "weights": 0, "out": inp})
        weights = sum(p.numel() for p in module.parameters())
        steps.append({"name": name, "kind": type(module).__name__, "weights": weights, "out": out})
        prev = out
    if prev.shape == total.shape and close(x_out, total + prev):
        steps.append({"name": "add", "kind": "add", "weights": 0, "out": x_out})
    return steps


@torch.no_grad()
def trace(model, ids):
    """Run the model on ids and return what each stage produced, as tensors on the model's device.

    The result keeps what the state views need (`_delta`, `_mamba`) under keys starting with _.
    """
    idx = torch.tensor([ids], device=next(model.parameters()).device)
    with _record(model) as seen:
        logits = model.logits(idx)[0]
    calls = {c["layer"]: c for c in seen["calls"]}  # a layer calls at most one of the two

    layers = []
    for i, (inp, out) in enumerate(zip(seen["inputs"], seen["outputs"], strict=True)):
        x_in = inp[0] if isinstance(inp, tuple) else inp
        lens = head(model, out[0]).softmax(-1)
        layer = {
            "kind": layer_kind(model, i),
            "output": out[0],
            "change": (out[0] - x_in[0]).norm(dim=-1),
            "lens": lens,
            "steps": layer_steps(seen["parts"][i], x_in[0], out[0]),
        }
        call = calls.get(i)
        if call and call["fn"] == "causal_attention":
            layer["attention"] = attention_weights(call)
        if call and call["fn"] == "delta_rule":
            w, b = call["args"][1], call["args"][5]
            layer["decay"] = w[0].mean(-1)  # (T, heads): how much of the old state survives
            layer["write"] = b[0].norm(dim=-1)  # (T, heads): how hard it rewrites
            layer["_delta"] = call
        if i in seen["moe"]:
            moe = model.layers[i].moe
            probs = moe.router(seen["moe"][i][0]).softmax(-1)
            layer["experts"] = probs
            layer["chosen"] = probs.topk(moe.c.n_active, dim=-1).indices
        if i in seen["mamba"]:
            _, internals = mamba_scan(model.layers[i].mixer, seen["mamba"][i])
            layer["dt"] = internals["dt"]
            layer["mix"] = internals["mix"]
            layer["_mamba"] = internals
        layers.append(layer)

    x0 = seen["inputs"][0]
    return {
        "embedding": (x0[0] if isinstance(x0, tuple) else x0)[0],
        "layers": layers,
        "logits": logits,
        "probs": logits.softmax(-1),
    }


def states(layer, h):
    """(T, rows, cols) state after each token for a delta-rule or Mamba-2 layer, head h."""
    heads = (
        layer["_delta"]["args"][0].shape[2]
        if "_delta" in layer
        else layer["_mamba"]["dt"].shape[1]
        if "_mamba" in layer
        else 0
    )
    if heads and not 0 <= h < heads:
        raise IndexError(f"head {h} doesn't exist: this layer has {heads}, numbered from 0")
    if "_delta" in layer:
        return delta_states(layer["_delta"], h)
    if "_mamba" in layer:
        return mamba_states(layer["_mamba"], h)
    raise KeyError("this layer keeps no state: it looks back with attention instead")
