"""Write out/<arch>.pt as out/<arch>.gguf for llama.cpp.  Usage: [ARCH=llama] pixi run export"""

import os

from daedalus_slm.checkpoint import load, path
from daedalus_slm.export import export

arch = os.environ.get("ARCH", "llama")
out = f"out/{arch}.gguf"
export(*load(path(arch)), out)
print(f"saved {out}")
