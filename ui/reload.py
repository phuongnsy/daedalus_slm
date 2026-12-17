"""Runs the web UI and restarts it when its Python code changes.  Run: pixi run ui

uvicorn's own --reload would kill a training run. Here the server restarts itself: it exits with
RESTART once no training is left to lose, and this process, which never loads torch, starts it again.
The page watches /api/version and reloads itself.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESTART = 75  # the server's exit code for "start me again"


def files(*patterns):
    """{file: when it last changed}, to compare with a later call."""
    found = {}
    for pattern in patterns:
        for f in ROOT.glob(pattern):
            try:
                found[f] = f.stat().st_mtime_ns
            except FileNotFoundError:  # an editor replacing the file right now
                pass
    return found


def code():
    return files("ui/*.py", "daedalus_slm/**/*.py", "scripts/*.py")


def main():
    restarted = False
    while True:
        before = code()
        # The server also watches this pipe: it closes if this process dies, so no server is left behind.
        server = subprocess.Popen(
            [sys.executable, "-m", "ui.server"], stdin=subprocess.PIPE, env={**os.environ, "UI_RELOAD": "1"}
        )
        try:
            status = server.wait()
            if status == RESTART:
                print("the code changed: restarting", flush=True)
            elif restarted and status:  # the edit broke it
                print("the server can't start: fix the error above and save, and it starts again", flush=True)
                while code() == before:
                    time.sleep(0.5)
            else:
                return status
        except KeyboardInterrupt:  # the server got the same Ctrl+C
            return server.wait()
        restarted = True


if __name__ == "__main__":
    sys.exit(main())
