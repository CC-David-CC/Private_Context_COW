"""Compare equally sized tile searches. Weighted sums are estimates for 80 calls."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

SHAPES = {(12288, 3072): 4, (3072, 12288): 4, (4096, 3072): 36, (3072, 4096): 36}
TILES = {(16, 1), (16, 2), (32, 1), (32, 2), (32, 4), (64, 2), (64, 4), (128, 4)}


def best(items):
    if len(items) != 8 or {(v["bn"], v["warps"]) for v in items} != TILES:
        raise ValueError("incomplete or repeated tiles")
    for v in items:
        if len(v["us"]) != 8 or not all(math.isfinite(t) and t > 0 for t in v["us"]):
            raise ValueError("incomplete or invalid timing")
    return min((median(v["us"]), v["bn"], v["warps"]) for v in items)


def report(d):
    if d["counts"] != {"total_scales": 38535168, "decode_scales": 37748736}:
        raise ValueError("wrong scale inventory")
    want = {(shape, r) for shape in SHAPES for r in (1, 4)}
    totals = {1: [0.0, 0.0, 0.0], 4: [0.0, 0.0, 0.0]}
    for row in d["samples"]:
        shape = tuple(row["shape"])
        n = row["rows"]
        if (
            (shape, n) not in want
            or SHAPES[shape] != row["count"]
            or len(row["variants"]) != 16
        ):
            raise ValueError("invalid shape or coverage")
        want.remove((shape, n))
        a, b = [
            best([v for v in row["variants"] if v["scale_bits"] == bits])
            for bits in (32, 8)
        ]
        for i, t in enumerate([a[0], b[0], min(a[0], b[0])]):
            totals[n][i] += row["count"] * t
        print(shape, n, "F32", a, "E8", b)
    if want:
        raise ValueError("missing samples")
    return totals


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    print(
        "projection estimates (microseconds)",
        report(json.loads(p.parse_args().path.read_text())),
    )
