"""Download Tiny Shakespeare (about 1 MB of public-domain plays) to data/input.txt."""

import os
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main():
    os.makedirs("data", exist_ok=True)
    urllib.request.urlretrieve(URL, "data/input.txt")
    print(f"saved data/input.txt ({os.path.getsize('data/input.txt'):,} bytes)")


if __name__ == "__main__":
    main()
