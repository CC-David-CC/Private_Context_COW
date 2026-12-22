"""Rebuild aggregate measurements from the paired PCC device-window screens."""

import json
import math
import statistics
import sys
from pathlib import Path

ATTENTION = ("control", "short", "long", "both")
WINDOWS = ("current", "device", "reuse", "repair")
STRICT = ("0.55", "0.70", "0.85", "0.95")
SPLIT = ("0.55", "0.45/0.55", "0.55/0.40", "0.55/0.70")
DEPTH = ("repair", "0.10", "0.30", "0.55")


def summarize(data, arms):
    by_key = {}
    for row in data["samples"]:
        key = row["arm"], row["rep"], row["prompt"]
        if (
            key in by_key
            or row["n"] != 192
            or not math.isfinite(row["seconds"])
            or row["seconds"] <= 0
            or not 48 <= row["windows"] <= 192
            or row["free"] < 8 * 2**30
        ):
            raise ValueError("bad timing row")
        by_key[key] = row
    pairs = [(r, p) for r in range(1, 5) for p in range(6)]
    if set(by_key) != {(a, r, p) for a in arms for r, p in pairs}:
        raise ValueError("incomplete panel")
    report = {}
    for arm in arms:
        times = []
        wins = 0
        counts = set()
        for r in range(1, 5):
            wall = 0
            total = 0
            for i in range(6):
                m, ref = by_key[arm, r, i], by_key[arms[0], r, i]
                wall += m["seconds"]
                wins += int(m["seconds"] < ref["seconds"])
                total += m["windows"]
                if arms in (WINDOWS, ATTENTION) and m["windows"] != ref["windows"]:
                    raise ValueError("verification schedule mismatch")
            times.append(1152 / wall)
            counts.add(total)
        if len(counts) != 1:
            raise ValueError("unstable verification count")
        report[arm] = {
            "median_tps": round(statistics.median(times), 3),
            "range": [round(min(times), 3), round(max(times), 3)],
            "wins_vs_first": wins if arm != arms[0] else None,
            "windows": counts.pop(),
        }
    return report


def attention(data):
    """Separate the five short prompts from the single long prompt."""
    out = summarize(data, ATTENTION)
    for arm, result in out.items():
        for label, long in (("short_tps", False), ("long_tps", True)):
            rows = [
                m
                for m in data["samples"]
                if m["arm"] == arm and (m["prompt"] == 5) == long
            ]
            result[label] = round(
                sum(m["n"] for m in rows) / sum(m["seconds"] for m in rows), 3
            )
    return out


def transfer(data):
    pairs = {(m["rep"], m["prompt"], m["arm"]): m for m in data["samples"]}
    keys = [(r, i) for r in (1, 2) for i in range(6)]
    if len(pairs) != len(data["samples"]) or set(pairs) != {
        (r, i, a) for r, i in keys for a in ("baseline", "candidate")
    }:
        raise ValueError("missing or repeated transfer row")
    output = {}
    wins = 0
    for r, i in keys:
        before, after = (pairs[r, i, a] for a in ("baseline", "candidate"))
        if not 0 < before["n"] == after["n"] <= 128:
            raise ValueError("unpaired outputs")
        wins += after["seconds"] < before["seconds"]
    for a in ("baseline", "candidate"):
        items = [pairs[r, i, a] for r, i in keys]
        if any(m["seconds"] <= 0 or not math.isfinite(m["seconds"]) for m in items):
            raise ValueError("invalid duration")
        count = sum(m["n"] for m in items)
        output[a] = {
            "tokens": count,
            "pooled_tps": round(count / sum(m["seconds"] for m in items), 3),
        }
    output["wins"] = wins
    return output


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--attention":
        print(
            json.dumps(attention(json.loads(Path(sys.argv[2]).read_text())), indent=2)
        )
        sys.exit(0)
    _, first, second, third, fourth, *validation = sys.argv
    for file, treatments in (
        (first, WINDOWS),
        (second, DEPTH),
        (third, STRICT),
        (fourth, SPLIT),
    ):
        print(
            json.dumps(
                summarize(json.loads(Path(file).read_text()), treatments), indent=2
            )
        )
    for file in validation:
        print(json.dumps(transfer(json.loads(Path(file).read_text())), indent=2))
