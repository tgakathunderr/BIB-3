"""Teach a brain to read a text file, then let it write.

    python examples/read_text.py path/to/any.txt 200000

It reads the first characters given (all of them if no number is given), one
at a time, learning as it goes. It then reports how surprised it is by text it
has not seen, in bits per character, and writes a few lines of its own.
"""
import math
import sys
import time

from bib3.easy import Symbols


def main() -> None:
    text = open(sys.argv[1], encoding="utf-8").read()
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(text)
    cut = min(limit, int(len(text) * 0.9))
    learn, held_out = text[:cut], text[cut:cut + 5_000]
    reader = Symbols(sorted(set(text)))
    start = time.time()
    for at in range(0, len(learn), 10_000):
        reader.read(learn[at:at + 10_000])
        print(f"read {at + 10_000:>9,} characters ({time.time() - start:.0f}s)", flush=True)
    surprise = 0.0
    for symbol in held_out:
        surprise -= math.log2(max(reader.odds()[symbol], 1e-12))
        reader.read(symbol, learn=False)
    print(f"held-out text: {surprise / len(held_out):.2f} bits per character")
    print(reader.write(300, start=held_out[-40:]))


if __name__ == "__main__":
    main()
