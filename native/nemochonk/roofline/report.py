"""Validate the paired panel and reproduce the decode rates without a GPU."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def rate(items):
    return sum(r["tokens"] for r in items) / sum(r["seconds"] for r in items)


def panel(name, expected):
    rows = json.loads(Path(__file__).with_name(name + ".json").read_text())
    groups = defaultdict(list)
    for row in rows:
        key = row["width"], row.get("graph")
        if (row["match"] is not True or row["tokens"] != 192
                or not math.isfinite(row["seconds"]) or row["seconds"] <= 0):
            raise ValueError("Incomplete run or target disagreement")
        groups[key].append(row)
    if set(groups) != expected:
        raise ValueError("Unexpected treatment set")
    target = []
    for i in range(6):
        block = [r for r in rows if r["prompt"] == i]
        order = [(r["width"], r.get("graph")) for r in block]
        if len(order) != 8 or order[:4] != order[4:][::-1]:
            raise ValueError("Unpaired ordering")
        if len({(r["prefix"], r["target_time"]) for r in block}) != 1:
            raise ValueError("Reference mismatch")
        target.append(block[0]["target_time"])
    print(name, "target", round(6 * 192 / sum(target), 2))
    for key, items in groups.items():
        if Counter(r["prompt"] for r in items) != dict.fromkeys(range(6), 2):
            raise ValueError("Incomplete prompt panel")
        by_prompt = [rate([r for r in items if r["prompt"] == i]) for i in range(6)]
        print(key, round(rate(items), 2), [round(v, 1) for v in by_prompt])


if __name__ == "__main__":
    panel("varied236", {(w, None) for w in (1, 2, 3, "adaptive")})
    panel("draft237", {(w, g) for w in (2, 3) for g in (True, False)})
    panel("combined238", {("adaptive", False), ("adaptive", True),
                          (2, True), (3, True)})
