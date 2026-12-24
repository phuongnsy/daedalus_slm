"""Download Tiny Shakespeare (about 1 MB of public-domain plays) to data/input.txt."""

import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main():
    os.makedirs("data", exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        body = r.read()
    # Written to a temporary name first, so a failed download never leaves half a dataset.
    with open("data/input.txt.part", "wb") as f:
        f.write(body)
    os.replace("data/input.txt.part", "data/input.txt")
    print(f"saved data/input.txt ({len(body):,} bytes)")


if __name__ == "__main__":
    main()
