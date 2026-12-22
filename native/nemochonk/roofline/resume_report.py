"""Validate paired PCC timings and print an offline Markdown table."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

ARMS = {
    "fresh": "Fresh prefix",
    "resident": "Resident snapshot",
    "file": "Checkpoint file",
}


def require(ok, field):
    if not ok:
        raise ValueError(field)


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def table(data):
    profile = data["profile"]
    require(
        isinstance(profile, str)
        and len(profile) == 64
        and len(bytes.fromhex(profile)) == 32,
        "profile",
    )
    n = data.get("positions", 50000)
    require(type(n) is int and n in (50000, 131072), "positions")
    require([c["prefix"] for c in data["cases"]] == [n, n - 26], "prefixes")
    lines = [
        "| Added tokens | Start | First token, s | Decode tokens/s | Last token, s | Request complete, s | Effective tokens/s |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for case in data["cases"]:
        rows = case["samples"]
        prefix = case["prefix"]
        delta = n - prefix
        require(
            type(prefix) is int
            and type(case["state_bytes"]) is int
            and case["state_bytes"] > 0
            and positive(case["save_s"]),
            "state",
        )
        require(len(rows) == 9, "sample count")
        signature = set()
        for row in rows:
            kind = row["arm"]
            require(kind in ARMS, "arm")
            for key in (
                "cached_tokens",
                "reread_tokens",
                "appended_tokens",
                "outputs",
                "windows",
                "forwards",
                "free_bytes",
            ):
                require(type(row[key]) is int, key)
            require(
                row["cached_tokens"] == (0 if kind == "fresh" else prefix)
                and row["reread_tokens"] == (prefix if kind == "fresh" else 0)
                and row["appended_tokens"] == delta,
                "prefix work",
            )
            generated = row["outputs"]
            verified = row["forwards"] - row["reread_tokens"] - delta
            require(
                1 < generated <= 192
                and 0 < row["windows"] <= generated <= verified <= 4 * row["windows"],
                "output work",
            )
            signature.add((generated, row["windows"], verified))
            require(
                all(
                    positive(row[k])
                    for k in ("first_s", "generation_s", "last_s", "done_s")
                )
                and row["first_s"] <= row["last_s"] <= row["done_s"]
                and row["generation_s"] <= row["done_s"]
                and row["free_bytes"] >= 8 * 2**30,
                "timings or headroom",
            )
            if kind == "file":
                require(
                    type(row["load_bytes"]) is int
                    and row["load_bytes"] + 262144 * 4 == case["state_bytes"]
                    and positive(row["deserialize_s"])
                    and row["deserialize_s"] < row["first_s"],
                    "restore",
                )
            else:
                require(
                    row["load_bytes"] is None and row["deserialize_s"] is None,
                    "unexpected reload",
                )
            if kind == "fresh":
                require(
                    positive(row["create_s"]) and row["create_s"] < row["first_s"],
                    "create",
                )
            else:
                require(row["create_s"] is None, "unexpected creation")
        require(len(signature) == 1, "inconsistent output work")
        for arm, label in ARMS.items():
            group = [r for r in rows if r["arm"] == arm]
            require(len(group) == 3, "unpaired samples")
            first, last, done = [
                median(r[k] for r in group) for k in ("first_s", "last_s", "done_s")
            ]
            decode, effective = [
                median(r["outputs"] / r[k] for r in group)
                for k in ("generation_s", "done_s")
            ]
            lines.append(
                f"| {delta} | {label} | {first:.3f} | {decode:.2f} | {last:.3f} | {done:.3f} | {effective:.2f} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    print(table(json.loads(parser.parse_args().measurements.read_text())))
