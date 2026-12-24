"""Check the web UI shows the models' real numbers.  Run: pixi run test

1. The probe's views of each architecture reproduce the model's own outputs.
2. Training from the UI gives the same weights as scripts/train.py, and requests can't change them.
3. The API answers, on an untrained model so no checkpoint is needed, and only to this machine.
4. Choosing, reading and measuring a dataset, in a scratch folder so data/ is left alone.
"""

import base64
import math
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from myst_parser.mdit_to_docutils.base import default_slugify

import scripts.train
from daedalus_slm.archs import ARCHS
from daedalus_slm.checkpoint import data_id
from ui import links, probe, server, trainer

V, T = 50, 16

# 1. The probe.
for name, arch in ARCHS.items():
    torch.manual_seed(0)
    model = arch.Model(arch.Config(vocab_size=V, context=T)).eval()
    ids = torch.randint(V, (T,)).tolist()
    t = probe.trace(model, ids)
    logits = model.logits(torch.tensor([ids]))[0]
    assert torch.allclose(t["logits"], logits, atol=1e-5), name
    # the last layer's guesses are the model's own
    assert torch.allclose(t["layers"][-1]["lens"], logits.softmax(-1), atol=1e-5), name

    for i, layer in enumerate(t["layers"]):
        if "attention" in layer:  # each row is a causal average: sums to 1, nothing from the future
            a = layer["attention"]
            assert torch.allclose(a.sum(-1), torch.ones(a.shape[:-1]), atol=1e-5), name
            assert a.triu(1).abs().max() == 0, name
        if "_delta" in layer:  # reading each state with r gives the layer's real output
            call = layer["_delta"]
            r, out = call["args"][0], call["original"](*call["args"])
            for h in range(r.shape[2]):
                read = torch.einsum("tvk,tk->tv", probe.states(layer, h), r[0, :, h])
                assert torch.allclose(read, out[0, :, h], atol=1e-4), (name, i, h)
        if "_mamba" in layer:  # the rebuilt scan gives the module's output, and its states agree
            mixer = model.layers[i].mixer
            x_in = t["embedding"] if i == 0 else t["layers"][i - 1]["output"]
            u = model.layers[i].norm(x_in[None])
            assert torch.allclose(probe.mamba_scan(mixer, u)[0], mixer(u), atol=1e-5), name
            m = layer["_mamba"]
            x, dt = m["x"][:, 0], m["dt"][:, 0]
            from_states = torch.einsum("tpn,tn->tp", probe.mamba_states(m, 0), m["C"][:, 0])
            from_mix = m["mix"][0] @ (x * dt[:, None])
            assert torch.allclose(from_states, from_mix, atol=1e-4), name
        if "chosen" in layer:
            assert layer["chosen"].shape == (T, model.config.n_active), name
    print(f"probe {name}: ok")

# Two requests to one model at the same moment must not record each other's numbers.
for name in ("llama", "qwen3moe", "mamba2", "rwkv7"):
    torch.manual_seed(0)
    model = ARCHS[name].Model(ARCHS[name].Config(vocab_size=V)).eval()
    texts = [list(range(1, 4 + i)) for i in range(8)]
    alone = [probe.trace(model, t) for t in texts]
    with ThreadPoolExecutor(8) as pool:
        together = list(pool.map(partial(probe.trace, model), texts * 4))
    for k, got in enumerate(together):
        for a, b in zip(alone[k % 8]["layers"], got["layers"], strict=True):
            for key in a.keys() - {"kind"}:
                if torch.is_tensor(a[key]):
                    assert a[key].shape == b[key].shape and torch.allclose(a[key], b[key], atol=1e-5), (name, key)
# The same for page 1's output layer: each request gets its own vector.
model = ARCHS["llama"].Model(ARCHS["llama"].Config(vocab_size=V)).eval()
alone = [probe.last_step(model, t)[0] for t in texts]
with ThreadPoolExecutor(8) as pool:
    together = list(pool.map(lambda t: probe.last_step(model, t)[0], texts * 4))
assert all(torch.allclose(alone[k % 8], v, atol=1e-5) for k, v in enumerate(together))
print("probe: requests at the same time stay apart")

# 2. Training: the same weights as scripts/train.py, on the CPU so both runs are deterministic.
device, scripts.train.device = scripts.train.device, "cpu"
tokenizer, train_ids, val_ids = scripts.train.load_data()
train_ids, val_ids = train_ids.cpu(), val_ids.cpu()
want = scripts.train.train(ARCHS["llama"], tokenizer, train_ids, val_ids, steps=3)
run = trainer.Run(ARCHS["llama"], tokenizer, train_ids, val_ids, steps=3, detail_every=1)
got = run.train()
for (n, a), b in zip(want.state_dict().items(), got.state_dict().values(), strict=True):
    assert torch.equal(a, b), f"UI training differs from scripts/train.py at {n}"
assert [d["step"] for d in run.details] == [0, 1, 2, 3] and len(run.samples) == 2

# A whole run: "done" only after the checkpoint is written, with the text's id in it.
saved = []
real_save, trainer.save = trainer.save, lambda model, tok, file, data: saved.append((file, data))
done = trainer.Run(ARCHS["llama"], tokenizer, train_ids, val_ids, steps=2).start()
done.join()
assert done.state == "done" and done.saved == "out/llama.pt" and done.ended, done.snapshot()
assert saved == [("out/llama.pt", data_id(tokenizer, train_ids, val_ids))]
stopped = trainer.Run(ARCHS["llama"], tokenizer, train_ids, val_ids, steps=10_000)
stopped.stop()
stopped.start().join()
assert stopped.state == "stopped" and stopped.saved is None and len(saved) == 1
trainer.save = real_save
scripts.train.device = device
print("trainer: same weights as scripts/train.py")

# 3. The API.
server.ACTIVE = ".dataset-test"  # ignore the dataset picked in the UI: these tests expect data/input.txt
client = TestClient(server.app, base_url="http://127.0.0.1:8000")

# Requests never touch the global generator a training run builds its model from.
rng = lambda: (torch.get_rng_state(), torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
before = rng()
client.get("/api/status")
for name in ARCHS:
    client.post("/api/last-step", json={"arch": name, "source": "untrained", "text": "ROMEO:"})
client.post("/api/generate", json={"arch": "llama", "source": "untrained", "text": "ROMEO:", "n": 20})
after = rng()
assert torch.equal(before[0], after[0]) and (before[1] is None or torch.equal(before[1], after[1]))

# Only this machine's own pages: not another name for it, not another website's page.
assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 403
assert client.post("/api/train/stop", headers={"origin": "http://evil.example"}).status_code == 403
assert client.post("/api/train/stop", headers={"origin": "http://127.0.0.1:8000"}).status_code == 409  # nothing runs
decode = lambda a: torch.frombuffer(bytearray(base64.b64decode(a["data"])), dtype=torch.float32).view(a["shape"])
assert client.get("/api/status").json()["data"]
assert client.post("/api/tokenize", json={"text": "ROMEO:"}).json()["tokens"][0] == {"ch": "R", "id": 30}
for name in ARCHS:
    r = client.post("/api/trace", json={"arch": name, "source": "untrained", "text": "ROMEO:"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["layers"]) == ARCHS[name].Config(vocab_size=V).n_layers
    for i, layer in enumerate(body["layers"]):
        # The parts of a layer, in the order they ran, end on the layer's own output; any math
        # between parts other than adding back to the running total is gpt2's GELU.
        steps = layer["steps"]
        last = decode(layer["output"])
        assert steps[-1]["kind"] == "add" and torch.allclose(decode(steps[-1]["out"]), last, atol=1e-4), (
            f"{name} layer {i}"
        )
        assert all(s["kind"] != "math" for s in steps) or name == "gpt2", (
            f"{name} layer {i}: {[s['name'] for s in steps]}"
        )
        if layer["has_state"]:
            assert client.get(f"/api/trace/{body['id']}/state", params={"layer": i}).status_code == 200
            for bad in ({"layer": i, "head": 999}, {"layer": -1}, {"layer": 999}):  # refused, not a server error
                assert client.get(f"/api/trace/{body['id']}/state", params=bad).status_code == 422, (name, bad)
    # The Inside page highlights each part's line of code by finding `self.<name>(` in its layer's forward().
    src = client.get(f"/api/source/{name}").json()
    for i, layer in enumerate(body["layers"]):
        code = src["blocks"][src["layers"][i]]["code"]
        for s in layer["steps"]:
            assert s["kind"] in ("add", "math") or f"self.{s['name']}(" in code, (
                f"{name} layer {i}: no self.{s['name']}("
            )
        assert " + " in code, f"{name} layer {i}: forward() has no add back to the running total"
    assert "self.embed(" in src["logits"]["code"] and "layer(" in src["logits"]["code"], name
    # Page 1 shows each score as the sum of vector[i] * weight[c, i]: that sum must be the model's own.
    last = client.post("/api/last-step", json={"arch": name, "source": "untrained", "text": "ROMEO:"}).json()
    sums = decode(last["weights"]) @ decode(last["vector"])
    assert torch.allclose(sums, torch.tensor(last["scores"]), atol=1e-4), f"{name}: last step isn't vector @ weights"
step = client.post("/api/generate/step", json={"arch": "llama", "source": "untrained", "text": "ROMEO:", "top_k": 3})
assert sum(step.json()["kept"]) == 3 and abs(sum(step.json()["probs"]) - 1) < 1e-4
# ...and they are the probabilities LanguageModel.generate draws from, built its own way.
model, tok = server.get_model("llama", "untrained")
logits = model.logits(torch.tensor([tok.encode("ROMEO:")], device=scripts.train.device))[:, -1] / 0.8
logits = logits.masked_fill(logits < torch.topk(logits, 3).values[:, -1:], float("-inf"))
assert torch.allclose(torch.tensor(step.json()["probs"]), logits.softmax(-1)[0].cpu(), atol=1e-5)
assert client.post("/api/trace", json={"arch": "llama", "source": "untrained", "text": "é"}).status_code == 422
explained = client.post("/api/train/explain", json={"arch": "gpt2"}).json()
assert explained["loss_after"] < explained["loss_before"], "one step should lower the loss on its own batch"
print("api: ok")

# Links into the docs: each heading exists, and the anchor is the one MyST makes for it.
for page, heading in links.PAGES.values():
    assert heading in links.headings(page), f"ui/links.py: docs/{page}.md has no heading {heading!r}"
for page in ("how-it-works", "architectures", "inference"):
    for heading in links.headings(page):
        assert links.anchor(heading) == default_slugify(heading), heading
assert [a for a in ARCHS if not links.arch_link(a)] == ["llama"], "docs/architectures.md lacks a section"
# ...and each link from the docs opens a page the UI has.
pages = set(re.findall(r'data-stage="(\w+)"', (server.STATIC / "index.html").read_text(encoding="utf-8")))
targets = {t for f in links.DOCS.glob("*.md") for t in re.findall(r":8000/#(\w+)", f.read_text(encoding="utf-8"))}
assert targets and targets <= pages, targets - pages

# The page reloads when this changes: steady while nothing changes, new when a page file does.
real_static = server.STATIC
with tempfile.TemporaryDirectory() as tmp:
    server.STATIC = Path(tmp)
    page_file = Path(tmp) / "page.js"
    page_file.write_text("1")
    seen = client.get("/api/version")
    assert seen.json() == client.get("/api/version").json() and seen.headers["cache-control"] == "no-cache"
    page_file.write_text("2")
    os.utime(page_file, ns=(page_file.stat().st_mtime_ns + 10**9,) * 2)
    assert client.get("/api/version").json() != seen.json()
server.STATIC = real_static

# 4. Datasets.
real_dir = server.DATA_DIR
with tempfile.TemporaryDirectory() as tmp:
    server.DATA_DIR = Path(tmp)
    text = (real_dir / "input.txt").read_text(encoding="utf-8")[:20_000]
    assert client.post("/api/datasets", json={"name": "tiny", "text": text[:100]}).status_code == 422  # too short
    assert client.post("/api/datasets", json={"name": "../x", "text": text}).status_code == 422  # not a plain name
    assert client.post("/api/datasets", json={"name": "tiny", "text": text.replace("\n", "\r\n")}).status_code == 200
    assert client.post("/api/datasets", json={"name": "tiny", "text": text}).status_code == 409  # no overwriting
    assert (Path(tmp) / "tiny.txt").read_text(encoding="utf-8") == text, "line ends should be stored as \\n"
    assert client.post("/api/datasets/select", json={"name": "tiny.txt"}).json()["chars"] == len(text)
    assert client.get("/api/status").json()["dataset"] == "tiny.txt"

    # The checks: a clean text passes, and each fault is caught by its own check.
    clean = (real_dir / "input.txt").read_text(encoding="utf-8")
    check = lambda t: {c["title"]: c["level"] for c in client.post("/api/datasets/check", json={"text": t}).json()}
    assert set(check(clean).values()) == {"good"}, check(clean)
    assert client.post("/api/datasets/check", json={}).json()[0]["level"] == "bad"  # the one in use: 20,000 characters
    assert check(clean[:300_000] * 2)["No repeats across the cut"] == "bad"
    assert check("<p>hi</p>\n" * 10 + clean)["Only the writing itself"] == "warn"
    assert check("\ufffd" + clean)["Only the writing itself"] == "bad"
    assert check(clean.replace("'", "’"))["A small alphabet"] == "warn"
    assert check(clean[:900_000] + clean[:100_000].upper())["The end is like the rest"] == "warn"

    # Cleaning: each mechanical fault is fixed, the writing itself is kept, and nothing is saved.
    clean_up = lambda t: client.post("/api/datasets/clean", json={"text": t}).json()
    messy = (
        "\ufeff<!-- x --><style>p {}</style><p class='a'>“It’s” <b>fine</b>…</p><p>R&amp;D &lt; 5,\u00a0a < b</p>\r\n"
        "\r\n\r\n\r\nSee https://example.com/a?b=1.  \n<name> said\u2003hi\x0c\tthere"
    )
    r = clean_up(messy)
    assert r["text"] == "\n".join(
        ['"It\'s" fine...', "", "R&D < 5, a < b", "", "See .", "<name> said hi    there", ""]
    ), r["text"]
    assert len(r["changes"]) == 7, r["changes"]
    assert clean_up(r["text"]) == {"text": r["text"], "changes": []}, "cleaning twice should change nothing more"
    lines = lambda t: [line.rstrip() for line in t.split("\n") if line.strip()]
    assert lines(clean_up(clean)["text"]) == lines(clean), "cleaning a good text should only touch its blank space"
    assert clean_up("می\u200cخواهم\n")["changes"] == []  # a joiner is part of the spelling
    assert clean_up("caf\ufffd\n")["text"] == "caf\ufffd\n"  # lost already: report it, don't hide it
    fancy = clean.replace("'", "’").replace("\n\n", "<br><br>")
    assert set(check(clean_up(fancy)["text"]).values()) == {"good"}
    assert lines(client.post("/api/datasets/clean", json={}).json()["text"]) == lines(text)  # the one in use
    assert [f.name for f in Path(tmp).glob("*.txt")] == ["tiny.txt"]

    # A file that can't be trained on is refused before it becomes the active one...
    (Path(tmp) / "latin1.txt").write_bytes("café ".encode("latin-1") * 1000)
    (Path(tmp) / "short.txt").write_text("too short", encoding="utf-8")
    for bad in ("latin1.txt", "short.txt"):
        assert client.post("/api/datasets/select", json={"name": bad}).status_code == 422, bad
        assert client.get("/api/status").json()["dataset"] == "tiny.txt"
    # ...and one broken behind the page's back is reported, so another can still be picked.
    (Path(tmp) / server.ACTIVE).write_text("latin1.txt", encoding="utf-8")
    broken = client.get("/api/status").json()
    assert not broken["data"] and "UTF-8" in broken["data_error"]
    assert client.post("/api/datasets/select", json={"name": "tiny.txt"}).status_code == 200

    # A tiny alphabet: fewer characters than the top guesses the pages list.
    assert client.post("/api/datasets", json={"name": "abc", "text": "abc" * 1000}).status_code == 200
    client.post("/api/datasets/select", json={"name": "abc.txt"})
    for name in ("llama", "qwen3moe"):
        assert client.post("/api/trace", json={"arch": name, "source": "untrained", "text": "abc"}).status_code == 200
    assert client.post("/api/train/explain", json={"arch": "llama"}).status_code == 200
    client.post("/api/datasets/select", json={"name": "tiny.txt"})

    # The download never replaces a file already called input.txt.
    (Path(tmp) / "input.txt").write_text(text, encoding="utf-8")
    real_download, scripts_download = server.prepare_data.main, []
    server.prepare_data.main = lambda: scripts_download.append(1)
    assert client.post("/api/data/download").json()["chars"] == len(text) and not scripts_download
    server.prepare_data.main = real_download
    client.post("/api/datasets/select", json={"name": "tiny.txt"})

    split = int(scripts.train.SPLIT * len(text))
    page = client.get("/api/dataset/text", params={"start": split - 5, "length": 10}).json()
    assert page["text"] == text[split - 5 : split + 5] and page["split"] == split

    vocab = len(set(text))
    r = client.post(
        "/api/dataset/loss", json={"arch": "llama", "source": "untrained", "start": 100, "length": 64}
    ).json()
    assert r["part"] == "train" and r["text"] == text[100:164] and r["next"] == text[101:165]
    assert abs(r["loss"] - math.log(vocab)) < 0.5, r["loss"]  # untrained: about as good as guessing
    r = client.post("/api/dataset/loss", json={"arch": "llama", "source": "untrained", "start": split + 10}).json()
    assert r["part"] == "test"

    m = client.post("/api/dataset/loss-map", json={"arch": "llama", "source": "untrained", "n": 50}).json()
    C = 128
    assert all(w["part"] in ("train", "test") for w in m["windows"]), "a window crosses the cut"
    assert {w["part"] for w in m["windows"]} == {"train", "test"}
    assert all(w["start"] + C + 1 <= len(text) for w in m["windows"])

    picked = client.post("/api/train/explain", json={"arch": "llama", "start": 500}).json()
    assert picked["starts"][0] == 500 and picked["picked"] and picked["rows"][0] == text[500:548]
    assert client.post("/api/train/explain", json={"arch": "llama", "start": split - 10}).status_code == 422
server.DATA_DIR = real_dir
server._data = None
assert client.get("/api/status").json()["dataset"] == "input.txt"
print("datasets: ok")
print("all ui tests passed")
