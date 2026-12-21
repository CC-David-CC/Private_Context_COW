"""Validate the six-way offline proposal screen and pool decode seconds per trial."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

ROWS, WIDTH = 262144, 3072
WEIGHTS = ROWS * WIDTH
BYTES = {
    "bf16": 2 * WEIGHTS,
    "int8": WEIGHTS + 4 * ROWS,
    "fp8": WEIGHTS + 4 * ROWS,
    "fp8_dot": WEIGHTS + 4 * ROWS,
    "q8_block": WEIGHTS + WEIGHTS // 16,
    "mxfp8": WEIGHTS + WEIGHTS // 32,
}


def report(data):
    rows = data["measurements"]
    sizes = data["resources"]
    if (
        not re.fullmatch("[a-f0-9]{64}", data["profile"])
        or sizes.keys() != BYTES.keys()
    ):
        raise ValueError("invalid profile or format inventory")
    keys = {(kind, rep, p) for kind in BYTES for rep in range(1, 6) for p in range(6)}
    for row in rows:
        key = row["format"], row["rep"], row["prompt"]
        if key not in keys:
            raise ValueError("duplicate or invalid sample")
        keys.remove(key)
        if (
            row["n"] != 192
            or not math.isfinite(row["decode"])
            or row["decode"] <= 0
            or type(row["windows"]) is not int
            or not 1 <= row["windows"] <= 192
            or row["free"] <= 0
        ):
            raise ValueError("invalid timing or incomplete response")
    if keys:
        raise ValueError("incomplete trial coverage")
    summary = {}
    for kind, size in BYTES.items():
        extra = 0 if kind == "bf16" else size
        if sizes[kind]["bytes"] != size or sizes[kind]["extra_weight_bytes"] != extra:
            raise ValueError("unexpected weight accounting")
        samples = [r for r in rows if r["format"] == kind]
        trials = [
            1152 / sum(r["decode"] for r in samples if r["rep"] == rep)
            for rep in range(1, 6)
        ]
        summary[kind] = {
            "extra_MiB": extra / 2**20,
            "tokens_per_window": round(5760 / sum(r["windows"] for r in samples), 4),
            "median_tokens_per_second": round(median(trials), 4),
            "trials": [round(t, 4) for t in trials],
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    print(json.dumps(report(json.loads(p.parse_args().screen.read_text())), indent=2))
