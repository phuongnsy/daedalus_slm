"""Training for the web UI: the loop of scripts/train.py, with a record of each step.

A run with the default learning rate gives the same weights as `pixi run train`
(tests/test_ui.py checks it): batches come from the run's own generator, the extra
measurements draw no random numbers, and the sample text is written with the global random
state saved and restored around it.
"""

import copy
import threading
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from daedalus_slm.archs import ARCHS
from daedalus_slm.checkpoint import data_id, path, save
from scripts.train import BATCH, get_batch, new_model, val_loss

# Every user of torch's global generator in this process takes this lock: a training run while it
# builds its model, and the server's requests (untrained models, sampling) inside private_rng().
# Without it a request could reseed the generator between a run's seed and its first weights.
RNG_LOCK = threading.Lock()


@contextmanager
def private_rng(seed=None):
    """Use the global generator (from seed, if given), then put it back exactly as it was."""
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with RNG_LOCK, torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.manual_seed(seed)
        yield


SAMPLE_EVERY = 250  # as scripts/train.py prints validation loss


def parts(model):
    """Parameter names grouped into the parts a reader sees: embedding, each layer, output."""
    groups = {}
    for name, p in model.named_parameters():
        bits = name.split(".")
        key = f"layer {int(bits[1]) + 1}" if bits[0] == "layers" else {"embed": "embedding"}.get(bits[0], "output")
        if bits[0] == "pos_embed":
            key = "embedding"
        groups.setdefault(key, []).append(p)
    order = ["embedding", *(f"layer {i + 1}" for i in range(len(model.layers))), "output"]
    return {k: groups[k] for k in order if k in groups}


def grad_norms(groups):
    """How big each part's gradient is: how strongly the loss pulls on its weights."""
    return {k: sum((p.grad**2).sum() for p in ps if p.grad is not None).sqrt().item() for k, ps in groups.items()}


def copy_weights(groups):
    return {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}


def moved(groups, before):
    """How far each part's weights moved in one step, as a fraction of their size."""
    out = {}
    for k, ps in groups.items():
        change = sum(((p - b) ** 2).sum() for p, b in zip(ps, before[k], strict=True)).sqrt()
        size = sum((b**2).sum() for b in before[k]).sqrt()
        out[k] = (change / size.clamp_min(1e-12)).item()
    return out


def prompt_ids(tokenizer, ids, n=40):
    """The start of the dataset's first line: a prompt in the dataset's own alphabet and style.

    Training samples and the export check write after it.
    """
    head = ids[:n].tolist()
    newline = tokenizer.tokens.index("\n") if "\n" in tokenizer.tokens else None
    return head[: max(1, head.index(newline) if newline in head else len(head))]


@torch.no_grad()
def sample(model, tokenizer, prompt, n=200):
    """Text the model writes now. Restores the random state, so training continues unchanged."""
    device = next(model.parameters()).device
    with private_rng():
        model.eval()
        idx = torch.tensor([prompt], device=device)
        k = min(20, len(tokenizer.tokens))
        text = tokenizer.decode(model.generate(idx, n, temperature=0.8, top_k=k)[0].tolist())
        model.train()
    return text


@torch.no_grad()
def peek(logits, x, y, tokenizer, n=64):
    """For the first chunk of the batch: each input character, the real next one, the model's guess."""
    probs = logits[0, :n].softmax(-1)
    guess = probs.argmax(-1)
    right = probs.gather(-1, y[0, :n, None])[:, 0]
    return {
        "input": tokenizer.decode(x[0, :n].tolist()),
        "target": tokenizer.decode(y[0, :n].tolist()),
        "guess": tokenizer.decode(guess.tolist()),
        "p_target": [round(p, 4) for p in right.tolist()],
    }


class Run:
    """One training run in a background thread. Read `snapshot(since)` to follow it."""

    def __init__(self, arch, tokenizer, train_data, val_data, steps, lr=1e-3, detail_every=None):
        self.arch, self.tokenizer, self.steps, self.lr = arch, tokenizer, steps, lr
        self.train_data, self.val_data = train_data, val_data
        self.detail_every = detail_every or max(1, steps // 60)
        self.state, self.error, self.saved = "starting", None, None
        self.losses, self.details, self.samples = [], [], []
        self.started, self.ended = time.time(), None
        self.prompt = prompt_ids(tokenizer, train_data)
        self.model = None
        self._stop, self._save_on_stop = threading.Event(), False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self, save=False):
        self._save_on_stop = save
        self._stop.set()

    def alive(self):
        """Still training, or still saving the checkpoint."""
        return self._thread.is_alive()

    def join(self, timeout=None):
        self._thread.join(timeout)

    def _run(self):
        try:
            self.model = self.train()
            stopped = self.state == "stopped"
            if not stopped or self._save_on_stop:
                # "done" only once the file is written: the page reloads its list of trained models then.
                self.state = "saving"
                file = path(self.arch.Config.arch)
                save(self.model, self.tokenizer, file, data_id(self.tokenizer, self.train_data, self.val_data))
                self.saved = file
            self.state = "stopped" if stopped else "done"
        except Exception as e:  # shown in the UI instead of dying silently in a thread
            self.state, self.error = "failed", f"{type(e).__name__}: {e}"
        finally:
            self.ended = time.time()

    def train(self):
        """scripts/train.py's train(), recording each step."""
        with RNG_LOCK:
            model = new_model(self.arch, self.tokenizer)
        gen = torch.Generator().manual_seed(0)
        self.model = model
        groups = parts(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr)
        self.state = "running"
        for step in range(self.steps + 1):
            if self._stop.is_set():
                self.state = "stopped"
                return model
            x, y = get_batch(self.train_data, model.config.context, gen)
            logits, loss = model(x, y)
            optimizer.zero_grad()
            loss.backward()
            detail = step % self.detail_every == 0 or step == self.steps
            if detail:
                grad, before = grad_norms(groups), copy_weights(groups)
            optimizer.step()
            # The loss to show is the cross-entropy alone; qwen3moe trains on it plus a balance term.
            record = {"step": step, "loss": round(cross_entropy(logits, y).item(), 4)}
            text = None
            if step % SAMPLE_EVERY == 0 or step == self.steps:
                record["val"] = round(val_loss(model, self.val_data, gen), 4)
                text = sample(model, self.tokenizer, self.prompt)
            close_look = {"step": step, "peek": peek(logits, x, y, self.tokenizer), "grad": grad} if detail else None
            if detail:
                close_look["moved"] = moved(groups, before)
            with self._lock:
                self.losses.append(record)
                if close_look:
                    self.details.append(close_look)
                if text is not None:
                    self.samples.append({"step": step, "text": text})
        return model

    def snapshot(self, since=0, samples_since=0):
        with self._lock:
            return {
                "arch": self.arch.Config.arch,
                "state": self.state,
                "error": self.error,
                "saved": self.saved,
                "steps": self.steps,
                "lr": self.lr,
                "batch": BATCH,
                "elapsed": round((self.ended or time.time()) - self.started, 1),
                "prompt": self.tokenizer.decode(self.prompt),
                "losses": self.losses[since:],
                "count": len(self.losses),
                "detail": self.details[-1] if self.details else None,
                "samples": self.samples[samples_since:],
                "sample_count": len(self.samples),
            }


def explain_step(model, tokenizer, train_data, lr=1e-3, show=48, first=None):
    """One training step on a copy of model, with every stage recorded for the step-through.

    first, if given, is where the batch's first chunk starts; the other chunks are random.
    """
    model = copy.deepcopy(model).train()
    context = model.config.context
    gen = torch.Generator(device="cpu").manual_seed(int(time.time()))
    starts = torch.randint(len(train_data) - context - 1, (BATCH,), generator=gen)
    if first is not None:
        starts[0] = first
    device = next(model.parameters()).device
    x = torch.stack([train_data[j : j + context] for j in starts]).to(device)
    y = torch.stack([train_data[j + 1 : j + context + 1] for j in starts]).to(device)

    logits, loss = model(x, y)
    probs = logits[0, :show].softmax(-1).detach()
    p_target = probs.gather(-1, y[0, :show, None])[:, 0]
    top = probs.topk(min(3, probs.shape[-1]), dim=-1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    optimizer.zero_grad()
    loss.backward()
    groups = parts(model)
    grad = grad_norms(groups)
    with torch.no_grad():  # the comparison below uses eval mode on both sides
        model.eval()
        _, loss_before = model(x, y)

    # Follow one character's embedding row through the update: the most common one in the batch.
    ch = torch.bincount(x.flatten().cpu(), minlength=len(tokenizer.tokens)).argmax().item()
    row_before = model.embed.weight[ch, :16].detach().clone()
    row_grad = model.embed.weight.grad[ch, :16].detach().clone()
    before = copy_weights(groups)
    optimizer.step()
    with torch.no_grad():
        model.eval()
        _, loss_after = model(x, y)
        p_after = model(x[:1])[0][0, :show].softmax(-1).gather(-1, y[0, :show, None])[:, 0]

    dec = tokenizer.decode
    return {
        "batch": BATCH,
        "context": context,
        "starts": starts.tolist(),
        "train_chars": len(train_data),
        "rows": [dec(x[i, :show].tolist()) for i in range(min(8, BATCH))],
        "input": dec(x[0, :show].tolist()),
        "target": dec(y[0, :show].tolist()),
        "top": [
            [(dec([i]), round(p, 4)) for i, p in zip(ids, ps, strict=True)]
            for ids, ps in zip(top.indices.tolist(), top.values.tolist(), strict=True)
        ],
        "p_target": [round(p, 4) for p in p_target.tolist()],
        "p_after": [round(p, 4) for p in p_after.tolist()],
        "loss": round(cross_entropy(logits, y).item(), 4),
        "loss_before": round(loss_before.item(), 4),
        "loss_after": round(loss_after.item(), 4),
        "vocab": len(tokenizer.tokens),
        "grad": grad,
        "moved": moved(groups, before),
        "lr": lr,
        "row": {
            "char": dec([ch]),
            "id": ch,
            "before": row_before.tolist(),
            "grad": row_grad.tolist(),
            "after": model.embed.weight[ch, :16].tolist(),
        },
        "params": sum(p.numel() for p in model.parameters()),
    }


def cross_entropy(logits, y):
    return F.cross_entropy(logits.detach().flatten(0, 1), y.flatten())


def new_run(arch_name, tokenizer, train_data, val_data, steps, lr=1e-3):
    return Run(ARCHS[arch_name], tokenizer, train_data, val_data, steps, lr).start()
