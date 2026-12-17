"""A web page to train, look inside and run the models.  Run: pixi run ui, then open the printed address.

The page (ui/static) calls the JSON API below. Large arrays travel as base64 float32, which the
page turns back into Float32Array.
"""

import base64
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter, OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from daedalus_slm.archs import ARCHS
from daedalus_slm.checkpoint import load, path
from daedalus_slm.export import export
from scripts import prepare_data
from scripts.train import STEPS, device, load_data

from . import links, probe, reload, trainer
from .dataset import check, clean

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="daedalus-slm")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
# The built docs, next to the pages that link to them. /docs is taken: FastAPI lists the API there.
app.mount("/guide", StaticFiles(directory=links.BUILT, html=True, check_dir=False), name="guide")
STARTED = uuid.uuid4().hex  # a new one after each restart, so the page can tell
CODE = reload.code()  # the code this process is running


@app.middleware("http")
async def no_stale_files(request, call_next):
    """Without this, a browser may keep using its old copy of a changed script."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache"
    return response


DATA_DIR = Path("data")
ACTIVE = ".dataset"  # in DATA_DIR: the file name of the dataset the UI trains on
MIN_CHARS = 2000  # enough for a test part longer than one context window

_lock = threading.Lock()
_data = None  # (dataset path, its mtime, text, tokenizer, train ids, val ids), loaded once per dataset
_models = {}  # (arch, source) -> (model, checkpoint mtime)
_vocabs = {}  # checkpoint path -> (mtime, vocabulary it was trained with)
_traces = OrderedDict()  # trace id -> raw trace, for the state view; the last few only
_run = None  # the current or last training run


def arr(t):
    """A tensor as {shape, data}: data is base64 of little-endian float32."""
    t = t.detach().float().cpu().contiguous()
    return {"shape": list(t.shape), "data": base64.b64encode(t.numpy().astype("<f4").tobytes()).decode()}


def dataset_path():
    """The dataset picked on the Dataset page, else data/input.txt (what pixi run data downloads)."""
    f = DATA_DIR / ACTIVE
    return DATA_DIR / (f.read_text(encoding="utf-8").strip() if f.exists() else "input.txt")


def dataset():
    """(path, text, tokenizer, train ids, val ids) of the active dataset; reloaded when it changes."""
    global _data
    p = dataset_path()
    if not p.exists():
        raise HTTPException(409, "No dataset yet: download one or add your own on the Dataset page.")
    with _lock:
        if _data is None or _data[0] != p or _data[1] != p.stat().st_mtime:
            tokenizer, train_ids, val_ids = load_data(p)
            _data = (p, p.stat().st_mtime, p.read_text(encoding="utf-8"), tokenizer, train_ids, val_ids)
            _models.clear()  # a new text means a new vocabulary, so cached models no longer fit
        return _data[0], *_data[2:]


def data():
    """(tokenizer, train ids, val ids) of the active dataset."""
    return dataset()[2:]


def checkpoint_vocab(arch):
    """The vocabulary out/<arch>.pt was trained with, so the page can tell a stale checkpoint."""
    p = path(arch)
    mtime = os.path.getmtime(p)
    if _vocabs.get(p, (None,))[0] != mtime:
        _vocabs[p] = (mtime, torch.load(p, map_location="cpu")["chars"])
    return _vocabs[p][1]


def get_model(arch, source):
    """The trained model from out/<arch>.pt, or a fresh untrained one built the way training starts."""
    if arch not in ARCHS:
        raise HTTPException(404, f"unknown architecture {arch!r}")
    tokenizer = data()[0]
    with _lock:
        if source == "trained":
            if not os.path.exists(path(arch)):
                raise HTTPException(409, f"{path(arch)} doesn't exist yet: train {arch} first.")
            mtime = os.path.getmtime(path(arch))
            cached = _models.get((arch, source))
            if not cached or cached[1] != mtime:
                model, tok = load(path(arch), device)
                if tok.tokens != tokenizer.tokens:
                    raise HTTPException(409, f"{path(arch)} was trained on a different dataset; train it again.")
                _models[(arch, source)] = (model, mtime)
            return _models[(arch, source)][0], tokenizer
        if (arch, source) not in _models:
            torch.manual_seed(0)
            module = ARCHS[arch]
            _models[(arch, source)] = (
                module.Model(module.Config(vocab_size=len(tokenizer.tokens))).to(device).eval(),
                0,
            )
        return _models[(arch, source)][0], tokenizer


def encode(tokenizer, text):
    try:
        return tokenizer.encode(text)
    except ValueError as e:
        raise HTTPException(422, f"The model has never seen these {e}") from None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/version")
def version():
    """Changes when the page's files change or the server restarts: the page then reloads itself."""
    return f"{STARTED} {max(reload.files('ui/static/**/*').values())}"


@app.get("/api/status")
def status():
    have_data = dataset_path().exists()
    vocab = data()[0].tokens if have_data else None
    archs = []
    for name, module in ARCHS.items():
        c = module.Config(vocab_size=len(vocab) if vocab else 65)
        torch.manual_seed(0)
        model = module.Model(c)
        exists = os.path.exists(path(name))
        trained = exists and checkpoint_vocab(name) == vocab
        archs.append(
            {
                "name": name,
                "summary": (module.__doc__ or "").strip().split("\n")[0],
                "doc": (module.__doc__ or "").strip(),
                "docs": links.arch_link(name),
                "params": sum(p.numel() for p in model.parameters()),
                "config": {k: v for k, v in vars(c).items()},
                "layers": [probe.layer_kind(model, i) for i in range(c.n_layers)],
                "parts": {k: sum(p.numel() for p in ps) for k, ps in trainer.parts(model).items()},
                "trained": trained,
                "stale": exists and not trained,  # trained on another dataset
                "trained_at": os.path.getmtime(path(name)) if exists else None,
            }
        )
    return {
        "device": device if device == "cpu" else f"cuda ({torch.cuda.get_device_name()})",
        "data": have_data,
        "dataset": dataset_path().name,
        "docs": links.links(),
        "default_steps": STEPS,
        "archs": archs,
        "training": _run.snapshot(len(_run.losses)) if _run else None,
        "llama_cpp": shutil.which("llama-simple") is not None,
    }


def training_now():
    return _run is not None and _run.state in ("starting", "running")


def select_dataset(name):
    if training_now():
        raise HTTPException(409, "A model is training on the current dataset: stop it before changing datasets.")
    if not (DATA_DIR / name).exists():
        raise HTTPException(404, f"No dataset called {name} in {DATA_DIR}/.")
    (DATA_DIR / ACTIVE).write_text(name, encoding="utf-8")
    return text_info()


@app.post("/api/data/download")
def download():
    prepare_data.main()
    return select_dataset("input.txt")


@app.get("/api/data")
def text_info():
    p, text, tokenizer, train_ids, val_ids = dataset()
    counts = Counter(text)
    return {
        "name": p.name,
        "chars": len(text),
        "train": len(train_ids),
        "val": len(val_ids),
        "vocab": [{"ch": ch, "id": i, "count": counts[ch]} for i, ch in enumerate(tokenizer.tokens)],
    }


@app.get("/api/datasets")
def datasets():
    active = dataset_path().name
    found = []
    for f in sorted(DATA_DIR.glob("*.txt")):
        found.append({"name": f.name, "bytes": f.stat().st_size, "active": f.name == active})
    return {"active": active, "datasets": found}


class NewDataset(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    text: str = Field(max_length=50_000_000)


def tidy(text):
    """The text as it will be stored, or a refusal if it's too short to split."""
    text = text.replace("\r\n", "\n")  # Windows line ends would add a "\r" token for nothing
    if len(text) < MIN_CHARS:
        raise HTTPException(422, f"That's {len(text):,} characters; a dataset needs at least {MIN_CHARS:,}.")
    return text


class MaybeText(BaseModel):
    text: str | None = Field(None, max_length=50_000_000)  # None: the dataset in use


@app.post("/api/datasets/check")
def check_dataset(body: MaybeText):
    return check(dataset()[1] if body.text is None else tidy(body.text))


@app.post("/api/datasets/clean")
def clean_dataset(body: MaybeText):
    """The cleaned text and what changed. Nothing is saved: the page shows it, and adding it is a separate step."""
    text, changes = clean(dataset()[1] if body.text is None else body.text)
    return {"text": text, "changes": changes}


@app.post("/api/datasets")
def add_dataset(body: NewDataset):
    text = tidy(body.text)
    f = DATA_DIR / f"{body.name}.txt"
    if f.exists():
        raise HTTPException(409, f"{f} already exists: pick another name.")
    DATA_DIR.mkdir(exist_ok=True)
    f.write_text(text, encoding="utf-8", newline="")
    return datasets()


class DatasetChoice(BaseModel):
    name: str


@app.post("/api/datasets/select")
def choose_dataset(body: DatasetChoice):
    if Path(body.name).name != body.name or not body.name.endswith(".txt"):
        raise HTTPException(422, "Pick a .txt file from the list.")
    return select_dataset(body.name)


@app.get("/api/dataset/text")
def dataset_text(start: int = 0, length: int = 4000):
    _, text, _, train_ids, _ = dataset()
    start = max(0, min(start, len(text)))
    length = max(1, min(length, 20_000))
    return {"start": start, "text": text[start : start + length], "total": len(text), "split": len(train_ids)}


def part(start, end, split):
    """Which part of the dataset the characters start..end (end exclusive) are in."""
    return "train" if end <= split else "test" if start >= split else "both"


class PassageRequest(BaseModel):
    arch: str
    source: str = "trained"
    start: int = Field(ge=0)
    length: int = Field(128, ge=1, le=2000)


@app.post("/api/dataset/loss")
def passage_loss(body: PassageRequest):
    """How surprised the model is by each next character of one passage of the dataset."""
    model, tokenizer = get_model(body.arch, body.source)
    _, train_ids, val_ids = data()
    ids, split = torch.cat([train_ids, val_ids]), len(train_ids)
    n = min(body.length, model.config.context, len(ids) - 1 - body.start)
    if n < 1:
        raise HTTPException(422, "That passage runs off the end of the dataset.")
    x, y = ids[body.start : body.start + n], ids[body.start + 1 : body.start + n + 1]
    with torch.no_grad():
        probs = model.logits(x[None])[0].softmax(-1)
    p = probs.gather(-1, y[:, None])[:, 0]
    top = probs.topk(3, dim=-1)
    dec = tokenizer.decode
    return {
        "start": body.start,
        "text": dec(x.tolist()),
        "next": dec(y.tolist()),
        "p_target": [round(v, 4) for v in p.tolist()],
        "top": [
            [(dec([i]), round(q, 4)) for i, q in zip(ii, qq, strict=True)]
            for ii, qq in zip(top.indices.tolist(), top.values.tolist(), strict=True)
        ],
        "loss": round(-p.clamp_min(1e-12).log().mean().item(), 4),
        "part": part(body.start, body.start + n + 1, split),
        "guessing": round(math.log(len(tokenizer.tokens)), 4),
    }


class MapRequest(BaseModel):
    arch: str
    source: str = "trained"
    n: int = Field(300, ge=10, le=2000)


@app.post("/api/dataset/loss-map")
def loss_map(body: MapRequest):
    """The model's loss on n windows spread evenly over the whole dataset, each inside one part."""
    model, tokenizer = get_model(body.arch, body.source)
    _, train_ids, val_ids = data()
    ids, split, C = torch.cat([train_ids, val_ids]), len(train_ids), model.config.context
    starts = []
    for s in torch.linspace(0, len(ids) - C - 2, body.n).long().tolist():
        if s < split < s + C + 1:  # straddles the cut: move it to whichever side is nearer
            s = split - C - 1 if split - s > (C + 1) / 2 else split
        if s + C + 1 <= len(ids) and (not starts or s != starts[-1]):
            starts.append(s)
    losses = []
    with torch.no_grad():
        for i in range(0, len(starts), 64):
            batch = starts[i : i + 64]
            x = torch.stack([ids[s : s + C] for s in batch])
            y = torch.stack([ids[s + 1 : s + C + 1] for s in batch])
            logits = model.logits(x)
            loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
            losses += loss.tolist()
    windows = [
        {"start": s, "loss": round(v, 4), "part": part(s, s + C + 1, split)}
        for s, v in zip(starts, losses, strict=True)
    ]
    mean = lambda which: round(
        sum(w["loss"] for w in windows if w["part"] == which) / max(1, sum(w["part"] == which for w in windows)), 4
    )
    return {
        "windows": windows,
        "context": C,
        "total": len(ids),
        "split": split,
        "train": mean("train"),
        "test": mean("test"),
        "guessing": round(math.log(len(tokenizer.tokens)), 4),
    }


class Text(BaseModel):
    text: str = Field(max_length=2000)


@app.post("/api/tokenize")
def tokenize(body: Text):
    tokenizer = data()[0]
    unknown = sorted(set(body.text) - set(tokenizer.tokens))
    return {
        "tokens": [
            {"ch": ch, "id": tokenizer.tokens.index(ch) if ch in tokenizer.tokens else None} for ch in body.text
        ],
        "unknown": unknown,
    }


class TraceRequest(BaseModel):
    arch: str
    source: str = "trained"
    text: str = Field(min_length=1, max_length=128)


@app.post("/api/trace")
def trace(body: TraceRequest):
    model, tokenizer = get_model(body.arch, body.source)
    ids = encode(tokenizer, body.text)[-model.config.context :]
    raw = probe.trace(model, ids)
    trace_id = uuid.uuid4().hex
    with _lock:
        _traces[trace_id] = raw
        while len(_traces) > 8:
            _traces.popitem(last=False)

    def top(probs, k=5):
        p, i = probs.topk(k, dim=-1)
        return [
            [(tokenizer.tokens[a], round(b, 4)) for a, b in zip(ii, pp, strict=True)]
            for ii, pp in zip(i.tolist(), p.tolist(), strict=True)
        ]

    layers = []
    for layer in raw["layers"]:
        out = {
            "kind": layer["kind"],
            "output": arr(layer["output"]),
            "change": layer["change"].tolist(),
            "lens": top(layer["lens"], 3),
            "steps": [{**s, "out": arr(s["out"])} for s in layer["steps"]],
        }
        for key in ("attention", "experts", "decay", "write", "dt", "mix"):
            if key in layer:
                out[key] = arr(layer[key])
        if "chosen" in layer:
            out["chosen"] = layer["chosen"].tolist()
        out["has_state"] = "_delta" in layer or "_mamba" in layer
        layers.append(out)
    next_ids = ids[1:]
    return {
        "id": trace_id,
        "tokens": [{"ch": tokenizer.tokens[i], "id": i} for i in ids],
        "embedding": arr(raw["embedding"]),
        "layers": layers,
        "logits": arr(raw["logits"]),  # (T, vocab): every position guesses its next letter
        "top": top(raw["probs"], 5),
        # how much probability each position gave the character that really came next
        "p_next": [round(raw["probs"][t, i].item(), 4) for t, i in enumerate(next_ids)],
        "vocab": tokenizer.tokens,
    }


@app.get("/api/trace/{trace_id}/state")
def state(trace_id: str, layer: int, head: int = 0):
    with _lock:
        raw = _traces.get(trace_id)
    if raw is None:
        raise HTTPException(404, "This trace has expired: run the model again.")
    try:
        S = probe.states(raw["layers"][layer], head)
    except (KeyError, IndexError) as e:
        raise HTTPException(422, str(e)) from None
    return {"states": arr(S)}


@app.post("/api/last-step")
def last_step(body: TraceRequest):
    """The output layer's multiply-and-add for the last letter: vector, weights, scores."""
    model, tokenizer = get_model(body.arch, body.source)
    ids = encode(tokenizer, body.text)[-model.config.context :]
    vector, scores = probe.last_step(model, ids)
    return {
        "vector": arr(vector),
        "weights": arr(probe.output_weight(model)),
        "scores": scores.tolist(),
        "tied": not hasattr(model, "output"),
        "vocab": tokenizer.tokens,
    }


class StepRequest(BaseModel):
    arch: str
    source: str = "trained"
    text: str = Field(min_length=1, max_length=5000)
    temperature: float = Field(0.8, gt=0, le=5)
    top_k: int = Field(20, ge=1)


@app.post("/api/generate/step")
def generate_step(body: StepRequest):
    """One step of LanguageModel.generate, with every number it uses."""
    model, tokenizer = get_model(body.arch, body.source)
    ids = encode(tokenizer, body.text)
    window = ids[-model.config.context :]
    with torch.no_grad():
        logits = model.logits(torch.tensor([window], device=device))[0, -1]
    scaled = logits / body.temperature
    k = min(body.top_k, len(logits))
    cutoff = torch.topk(scaled, k).values[-1]
    kept = scaled >= cutoff
    probs = scaled.masked_fill(~kept, float("-inf")).softmax(-1)
    # Draw the way torch.multinomial does in effect: a random point on the stacked probabilities.
    u = random.random()
    order = probs.argsort(descending=True)
    cum = probs[order].cumsum(0)
    pick = order[min(int((cum < u).sum()), len(order) - 1)].item()
    return {
        "window_start": len(ids) - len(window),
        "context": model.config.context,
        "logits": logits.tolist(),
        "scaled": scaled.tolist(),
        "kept": kept.tolist(),
        "probs": probs.tolist(),
        "u": u,
        "pick": pick,
        "char": tokenizer.tokens[pick],
        "vocab": tokenizer.tokens,
    }


class GenerateRequest(BaseModel):
    arch: str
    source: str = "trained"
    text: str = Field(min_length=1, max_length=5000)
    n: int = Field(300, ge=1, le=2000)
    temperature: float = Field(0.8, gt=0, le=5)
    top_k: int = Field(20, ge=1)


@app.post("/api/generate")
def generate(body: GenerateRequest):
    model, tokenizer = get_model(body.arch, body.source)
    idx = torch.tensor([encode(tokenizer, body.text)], device=device)
    out = model.generate(idx, body.n, temperature=body.temperature, top_k=min(body.top_k, len(tokenizer.tokens)))
    return {"text": tokenizer.decode(out[0].tolist())}


class TrainRequest(BaseModel):
    arch: str
    steps: int = Field(STEPS, ge=1, le=100_000)
    lr: float = Field(1e-3, gt=0, le=1)


@app.post("/api/train/start")
def train_start(body: TrainRequest):
    global _run
    if body.arch not in ARCHS:
        raise HTTPException(404, f"unknown architecture {body.arch!r}")
    tokenizer, train_ids, val_ids = data()
    with _lock:
        if _run and _run.state in ("starting", "running"):
            raise HTTPException(409, f"Already training {_run.arch.Config.arch}: stop it first.")
        _run = trainer.new_run(body.arch, tokenizer, train_ids, val_ids, body.steps, body.lr)
    return _run.snapshot()


@app.post("/api/train/stop")
def train_stop(save: bool = False):
    if not _run:
        raise HTTPException(409, "Nothing is training.")
    _run.stop(save)
    _run.join(timeout=30)
    return _run.snapshot(len(_run.losses))


@app.get("/api/train/status")
def train_status(since: int = 0):
    return _run.snapshot(since) if _run else None


class ExplainRequest(BaseModel):
    arch: str
    source: str = "untrained"
    lr: float = Field(1e-3, gt=0, le=1)
    start: int | None = Field(None, ge=0)  # where the batch's first chunk starts; random if None


@app.post("/api/train/explain")
def train_explain(body: ExplainRequest):
    model, tokenizer = get_model(body.arch, body.source)
    _, train_ids, val_ids = data()
    if body.start is not None and body.start + model.config.context + 1 > len(train_ids):
        raise HTTPException(
            422,
            f"Characters {body.start:,} to {body.start + model.config.context:,} reach into the test part, which "
            f"training never reads. Pick a passage that ends before character {len(train_ids):,}.",
        )
    result = trainer.explain_step(model, tokenizer, train_ids, body.lr, first=body.start)
    return {**result, "total": len(train_ids) + len(val_ids), "picked": body.start is not None}


class ArchRequest(BaseModel):
    arch: str


@app.post("/api/export")
def export_check(body: ArchRequest):
    """Write out/<arch>.gguf, then let llama.cpp and PyTorch both write greedily after ROMEO:."""
    model, tokenizer = get_model(body.arch, "trained")
    gguf_path = f"out/{body.arch}.gguf"
    export(model, tokenizer, gguf_path)
    result = {"path": gguf_path, "bytes": os.path.getsize(gguf_path)}
    prompt = tokenizer.decode(trainer.prompt_ids(tokenizer))
    n = model.config.context - len(prompt)
    idx = torch.tensor([tokenizer.encode(prompt)], device=device)
    result["pytorch"] = tokenizer.decode(model.generate(idx, n, top_k=1)[0].tolist())
    if not shutil.which("llama-simple"):
        result["error"] = "llama-simple isn't on the PATH: start the page with pixi run ui."
        return result
    run = subprocess.run(
        ["llama-simple", "-m", gguf_path, "-n", str(n), "-ngl", "99", prompt],
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    if run.returncode != 0:
        result["error"] = run.stderr[-2000:]
    else:
        result["llama_cpp"] = run.stdout.removesuffix("\n")
    return result


def main():
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    changed = False

    def watch():
        nonlocal changed
        while not changed:
            time.sleep(1)
            # A run counts until its thread ends: it is "done" a moment before its checkpoint is saved.
            changed = reload.code() != CODE and not (_run and _run.alive())
        server.should_exit = True

    def follow_parent():
        os.read(0, 1)  # returns when ui/reload.py is gone
        os._exit(0)

    if os.environ.get("UI_RELOAD"):
        threading.Thread(target=watch, daemon=True).start()
        threading.Thread(target=follow_parent, daemon=True).start()
    print(f"open http://127.0.0.1:{port}", flush=True)
    server.run()
    sys.exit(reload.RESTART if changed else 0)


if __name__ == "__main__":
    main()
