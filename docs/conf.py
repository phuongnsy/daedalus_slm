import glob
import shutil
import sys
from pathlib import Path

project = "daedalus-slm"
author = "daedalus-slm contributors"

extensions = ["myst_parser", "sphinxcontrib.plantuml"]
myst_heading_anchors = 3  # lets pages link to "page.md#a-heading"
myst_enable_extensions = ["tasklist"]  # renders "- [ ]" steps in docs/plans as checkboxes
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]

# Run pixi's PlantUML jar with Java directly: conda-forge's plantuml.bat on Windows echoes its own
# command line into stdout, which lands at the top of every SVG and breaks it.
jar = glob.glob(f"{sys.prefix}/**/plantuml.jar", recursive=True)
if not jar:
    raise RuntimeError("plantuml.jar not found: run the docs through pixi (pixi run docs)")
plantuml = f'"{shutil.which("java")}" -Djava.awt.headless=true -jar "{jar[0]}"'
plantuml_output_format = "svg_img"

html_theme = "furo"
html_title = "daedalus-slm"
html_static_path = ["_static"]
html_css_files = ["custom.css"]


def check_diagrams(app, exception):
    """Fail the build if a rendered diagram isn't an SVG: the build otherwise succeeds with a broken image."""
    if exception is None:
        for svg in Path(app.outdir, "_images").glob("plantuml-*.svg"):
            if not svg.read_text(encoding="utf-8").lstrip().startswith(("<svg", "<?xml")):
                raise RuntimeError(f"{svg.name} is not an SVG; see its first line")


def setup(app):
    app.connect("build-finished", check_diagrams)
