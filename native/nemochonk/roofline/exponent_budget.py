"""Size estimates for lossless exponent selectors on the two large BF16 groups."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roofline.bf16_planes import BLOCK, group
from weights import Release


def strip_bytes(words, bits):
    if not 1 <= bits <= 7 or len(words) % BLOCK:
        raise ValueError("invalid width or incomplete BF16 block")
    exponents = ((words >> 7) & 255).astype(np.uint8)
    counts = np.bincount(exponents, minlength=256)
    return cost(counts, bits)


def cost(counts, bits):
    # Pick the best contiguous exponent range within this strip. One code
    # handles all exceptions. Each exception gets its original exponent byte.
    n = int(sum(counts))
    ordinary = (1 << bits) - 1
    best = int(
        np.convolve(counts, np.ones(ordinary, dtype=np.int64), mode="valid").max()
    )
    escapes = n - best
    total = n + n * bits // 8 + n // BLOCK * 4 + 1 + escapes
    return {"bytes": total, "escapes": escapes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    sizes = {k: {b: Counter() for b in range(1, 8)} for k in ("head", "qkvg")}
    with Release(a.root) as source:
        for name in source.files:
            kind = group(source, name)
            if not kind:
                continue
            for part in source.read(name).split(1024):
                words = part.view(torch.uint16).numpy().reshape(-1)
                if words.size % BLOCK:
                    raise ValueError("incomplete exponent block")
                counts = np.bincount(
                    ((words >> 7) & 255).astype(np.uint8), minlength=256
                )
                for bits, total in sizes[kind].items():
                    total.update(cost(counts, bits))
    for kind, expected in (("head", 1233305912), ("qkvg", 2774859065)):
        if sizes[kind][4]["bytes"] != expected:
            raise ValueError("four-bit inventory mismatch")
    with a.out.open("x") as out:
        json.dump(sizes, out, indent=2)
    for b in range(1, 8):
        print(b, sum(s[b]["bytes"] for s in sizes.values()))
    print("PASS estimates")


if __name__ == "__main__":
    main()
