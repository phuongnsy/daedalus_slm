"""Where each page of the UI sends the reader for more: a heading in docs/.

Headings are written out in full, so tests/test_ui.py can tell when one is renamed.
"""

import re
from pathlib import Path

DOCS = Path(__file__).parent.parent / "docs"
BUILT = DOCS / "_build" / "html"  # what pixi run docs writes; the server shows it at /guide
PUBLIC = "https://phuongnsy.github.io/daedalus_slm/"

PAGES = {
    "model": ("how-it-works", "How a language model writes text"),
    "tokens": ("how-it-works", "What numbers does `ROMEO:` become?"),
    "inside": ("how-it-works", "What happens inside a layer?"),
    "train": ("how-it-works", "How wrong is an untrained model?"),
    "write": ("how-it-works", "How does the model pick the next character?"),
    "ship": ("inference", "Running a model in an inference engine"),
}


def headings(page):
    return re.findall(r"^#+ (.+)$", (DOCS / f"{page}.md").read_text(encoding="utf-8"), re.M)


def anchor(heading):
    """The id MyST gives a heading."""
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def link(page, heading):
    """{title, url}: the docs built here, which match this code, else the public site."""
    base = "/guide/" if (BUILT / "index.html").exists() else PUBLIC
    return {"title": heading.replace("`", ""), "url": f"{base}{page}.html#{anchor(heading)}"}


def links():
    return {name: link(*target) for name, target in PAGES.items()}


def arch_link(arch):
    """The section about one architecture; llama has none, as the docs' main example."""
    found = [h for h in headings("architectures") if h.startswith(f"{arch}:")]
    return link("architectures", found[0]) if found else None
