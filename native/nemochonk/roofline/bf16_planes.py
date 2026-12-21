"""CPU prototype of lossless sign, fraction and exponent storage for BF16 weights."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weights import Release

BLOCK = 128


def encode(raw):
    if raw.dtype != np.uint16 or raw.ndim != 1 or not raw.size or raw.size % BLOCK:
        raise ValueError("whole blocks of BF16 words required")
    exp = ((raw >> 7) & 255).astype(np.uint8)
    counts = np.bincount(exp, minlength=256)
    start = int(np.convolve(counts, np.ones(15, dtype=int), mode="valid").argmax())
    # Modulo 256 subtraction also puts any below-range exponent in the escape bucket.
    symbols = np.minimum(exp - np.uint8(start), np.uint8(15))
    escape = symbols == 15
    offsets = np.cumsum(escape.reshape(-1, BLOCK).sum(axis=1), dtype=np.uint32)
    offsets = np.roll(offsets, 1)
    offsets[0] = 0
    return (
        np.array(start, dtype=np.uint8),
        ((raw & 127) | ((raw >> 8) & 128)).astype(np.uint8),
        symbols[::2] | (symbols[1::2] << 4),
        offsets,
        exp[escape],
    )


def decode(start, low, pairs, offsets, exceptions):
    symbols = np.empty(len(low), dtype=np.uint8)
    symbols[::2] = pairs & 15
    symbols[1::2] = pairs >> 4
    escape = (symbols == 15).reshape(-1, BLOCK)
    rows, cols = np.nonzero(escape)
    ordinal = escape.cumsum(axis=1, dtype=np.uint8)[rows, cols] - 1
    exp = symbols + start
    exp.reshape(-1, BLOCK)[rows, cols] = exceptions[offsets[rows] + ordinal]
    return (
        (low & 127).astype(np.uint16)
        | (exp.astype(np.uint16) << 7)
        | ((low.astype(np.uint16) & 128) << 8)
    )


def group(base, key):
    if key == "output.weight":
        return "head"
    if not key.startswith("layers."):
        return None
    _, i, k = key.split(".", 2)
    if base.config["hybrid_layer_pattern"][int(i)] == "M" and k in {
        "attention.wq.weight",
        "attention.wk.weight",
        "attention.wv.weight",
        "attention.wo_gate.weight",
    }:
        return "qkvg"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    totals = {"qkvg": Counter(), "head": Counter()}
    with Release(args.root) as base:
        for key in sorted(base.files):
            kind = group(base, key)
            if not kind:
                continue
            w = base.read(key)
            if w.dtype != torch.bfloat16 or w.size(1) != 3072:
                raise ValueError("unexpected projection")
            counts = totals[kind]
            for part in w.split(1024):
                raw = part.view(torch.uint16).numpy().reshape(-1)
                data = encode(raw)
                if not np.array_equal(decode(*data), raw):
                    raise ValueError("BF16 mismatch")
                counts.update(
                    original=raw.nbytes,
                    packed=sum(a.nbytes for a in data),
                    exceptions=data[-1].size,
                    strips=1,
                )
            counts.update(matrices=1)
        if totals["qkvg"]["matrices"] != 128 or totals["head"]["matrices"] != 1:
            raise ValueError("missing projections")
    print(json.dumps(totals, sort_keys=True))
    print("PASS 129")


if __name__ == "__main__":
    main()
