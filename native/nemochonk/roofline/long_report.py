"""Validate public paired measurements and render long-context decode rates offline."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

PREFIXES = (2046, 4096, 32768, 131072, 262144, 399968)


def validate_index(data, sample):
    if type(data["bytes"]) is not int or data["bytes"] != 9 * 400000 * 128 * 4:
        raise ValueError("unexpected expanded storage")
    n = sample["prefix"]
    calls = sample["calls"]
    rows = sample["rows_unpacked"]
    if len(calls) != 9 or len(rows) != 9:
        raise ValueError("index layer count")
    for i, (count, read) in enumerate(zip(calls, rows, strict=True)):
        if type(count) is not int or type(read) is not int:
            raise ValueError("invalid counter")
        if n >= 131072 and (i < 8 or sample["mode"] == "mtp"):
            if not (count > 5 and 5 * (n - 1) <= read <= 5 * (n + 256)):
                raise ValueError("missing reuse or repeated prefix")
        elif count or read:
            raise ValueError("unexpected cache work")


def analyze(data, *, expanded=False):
    arms = ("original", "expanded") if expanded else ("dense", "lookup")
    profile = data["profile"]
    if (
        not isinstance(profile, str)
        or len(profile) != 64
        or len(bytes.fromhex(profile)) != 32
    ):
        raise ValueError("missing execution identity")
    if data["rollbacks_per_prefix"] != 4:
        raise ValueError("incomplete rollback coverage")
    expected = {(n, m) for n in PREFIXES for m in ("target", "mtp")}
    tokens = {}
    rows = {}
    for sample in data["samples"]:
        n, mode, count, windows = (
            sample[k] for k in ("prefix", "mode", "tokens", "windows")
        )
        if type(n) is not int or (n, mode) not in expected:
            raise ValueError("repeated or unexpected measurement")
        expected.remove((n, mode))
        if (
            type(count) is not int
            or not 1 <= count <= 32
            or tokens.setdefault(n, count) != count
            or type(windows) is not int
            or not windows <= count <= 4 * windows
            or (mode == "target" and windows != count)
        ):
            raise ValueError("incorrect token budget")
        if (
            type(sample["min_free_bytes"]) is not int
            or sample["min_free_bytes"] < 8 * 2**30
        ):
            raise ValueError("insufficient headroom")
        times = sample["seconds"]
        if expanded:
            validate_index(data, sample)
        if set(times) != set(arms):
            raise ValueError("missing control")
        for values in times.values():
            if len(values) != 4 or not all(
                type(t) in (int, float) and math.isfinite(t) and t > 0 for t in values
            ):
                raise ValueError("invalid timing")
        base, new = ([count / t for t in times[key]] for key in arms)
        rows[n, mode] = {
            "tokens": count,
            "windows": windows,
            "dense": median(base),
            "lookup": median(new),
            "gain": 100 * (median(new) / median(base) - 1),
            "wins": sum(b > a for a, b in zip(base, new, strict=True)),
        }
    if expected:
        raise ValueError("missing prefix or mode")
    return rows


def figure(rows, *, expanded=False):
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1100 685", role="img"
    )
    ET.SubElement(
        svg, "title"
    ).text = "NemoChonk Exact generation at six prompt lengths"
    ET.SubElement(svg, "desc").text = (
        "Long text decode with repeated index expansion and with cached FP32 keys."
        if expanded
        else "Decode throughput with and without direct lookup in long text graphs. Each pair starts from the same prefix."
    )
    ink = "#162e43"
    blue = "#7694ad"
    teal = "#037966"

    def rect(x, y, w, h, color):
        ET.SubElement(
            svg,
            "rect",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            fill=color,
            rx="3",
        )

    def label(x, y, text, size=16, color=ink, weight=400):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-family": "DejaVu Sans,sans-serif",
                "font-size": str(size),
                "font-weight": str(weight),
            },
        ).text = text

    rect(0, 0, 1100, 685, "#f8fafc")
    label(
        32,
        44,
        "NemoChonk Exact    /    Cache attention keys"
        if expanded
        else "NemoChonk Exact    /    Longer prompts",
        28,
        weight=700,
    )
    label(
        32,
        76,
        "Generated tokens/s   ·   RTX PRO 6000 Blackwell   ·   median of four runs   ·   single sequence",
    )
    for x, name, color in [
        (32, "Original ranker" if expanded else "Dense after 2,048", blue),
        (
            242,
            "Reuse from 131,072 positions" if expanded else "Lookup after 2,048",
            teal,
        ),
    ]:
        rect(x, 100, 22, 13, color)
        label(x + 30, 112, name, 16, weight=700)
    label(32, 156, "Prefix tokens", 16, weight=700)
    maximum = (
        math.ceil(max(v[k] for v in rows.values() for k in ("dense", "lookup")) / 25)
        * 25
    )
    for j, (mode, title) in enumerate(
        [("target", "Target only"), ("mtp", "With INT8 proposals")]
    ):
        x = 186 + 453 * j
        label(x, 156, title, 18, weight=700)
        for i, n in enumerate(PREFIXES):
            y = 175 + i * 72
            if not j:
                rect(30, y - 7, 1034, 1, "#dbe5ed")
                label(32, y + 30, f"{n:,}", 18, weight=700)
            r = rows[n, mode]
            for off, k, color in [(0, "dense", blue), (24, "lookup", teal)]:
                width = 273 * r[k] / maximum
                rect(x, y + off, width, 18, color)
                label(x + width + 8, y + off + 15, f"{r[k]:.2f}", 15, weight=700)
            label(
                x + 346,
                y + 28,
                f"{r['gain']:+.1f}%",
                16,
                teal if r["gain"] >= 0 else "#96382b",
                700,
            )
    label(
        32,
        627,
        "Both arms use extended lookup. Each trial includes the first expansion of the live keys. Bars start at zero."
        if expanded
        else "Both paths share sparse attention, the short graphs and the 65,536-row INT8 draft. Bars start at zero.",
        15,
    )
    label(
        32,
        654,
        "Prefix 2,046 crosses the graph boundary during generation. Timings exclude prefill, checkpoint restore and validation.",
        15,
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--svg", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    records = analyze(json.loads(args.results.read_text()), expanded=args.expanded)
    if args.svg:
        print(figure(records, expanded=args.expanded))
    else:
        for (n, mode), r in records.items():
            print(
                f"| {n:,} | {mode} | {r['tokens']} | {r['windows']} | {r['dense']:.2f} | {r['lookup']:.2f} | {r['gain']:+.2f}% | {r['wins']}/4 |"
            )
