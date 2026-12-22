"""Read private-workspace aggregate timings and render the draft ablation offline."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

ARMS = ("dense", "attention", "ffn", "both")
PREFIXES = (2046, 4096, 32768, 131072, 262144, 399968)


GRAPH_ARMS = ("dense", "compact", "dense_graph", "compact_graph")
GRAPH_PREFIXES = (2046, 4096, 32768, 50000, 131072)


def analyze(doc, *, graphs=False):
    arms = GRAPH_ARMS if graphs else ARMS
    prefixes = GRAPH_PREFIXES if graphs else PREFIXES
    if (
        not re.fullmatch("[0-9a-f]{64}", doc["profile"])
        or type(doc["bytes"]) is not int
        or doc["bytes"] != 54 * 2**20
    ):
        raise ValueError("execution profile or payload")
    orders = doc["orders"]
    if len(orders) != 8 or any(sorted(r) != sorted(arms) for r in orders):
        raise ValueError("missing paired arm")
    if any(col.count(a) != 2 for col in zip(*orders, strict=True) for a in arms):
        raise ValueError("unbalanced order")
    if tuple(r["prefix"] for r in doc["samples"]) != prefixes:
        raise ValueError("incomplete prefix sweep")
    results = {}
    for r in doc["samples"]:
        if (
            any(
                type(r[k]) is not int
                for k in ("prefix", "tokens", "windows", "proposals", "min_free_bytes")
            )
            or r["tokens"] != 32
            or not 8 <= r["windows"] <= 32
            or not 1 <= r["proposals"] <= 3 * r["windows"]
            or r["min_free_bytes"] < 8 * 2**30
        ):
            raise ValueError("invalid work or headroom")
        seconds = r["seconds"]
        if set(seconds) != set(arms) or any(
            len(ts) != len(orders)
            or not all(
                type(t) in (int, float) and t > 0 and math.isfinite(t) for t in ts
            )
            for ts in seconds.values()
        ):
            raise ValueError("missing or invalid timings")
        results[r["prefix"]] = {}
        for key in arms:
            pairs = [
                100 * (a / b - 1)
                for a, b in zip(seconds["dense"], seconds[key], strict=True)
            ]
            results[r["prefix"]][key] = {
                "rate": median(r["tokens"] / t for t in seconds[key]),
                "median_pct": median(pairs),
                "wins": sum(p > 0 for p in pairs),
                "pairs": pairs,
            }
    return results


def table(rows, *, graphs=False):
    arms = GRAPH_ARMS if graphs else ARMS
    if graphs:
        yield "| Prefix | BF16 | FP8 | BF16 graph | FP8 graph | FP8 graph vs BF16 | Wins |"
    else:
        yield "| Prefix | Dense | Attention | FFN | Both | Both vs dense | Wins |"
    yield "|---:|---:|---:|---:|---:|---:|---:|"
    for n, row in rows.items():
        rates = " | ".join(f"{row[k]['rate']:.2f}" for k in arms)
        both = row[arms[-1]]
        yield f"| {n:,} | {rates} | {both['median_pct']:+.2f}% | {both['wins']}/8 |"


def figure(rows, *, graphs=False):
    arms = GRAPH_ARMS if graphs else ARMS
    labels = (
        ("FP8", "BF16 with graphs", "FP8 with graphs")
        if graphs
        else ("Attention only", "Feed-forward only", "Both")
    )
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1130 580", role="img"
    )
    ET.SubElement(
        svg, "title"
    ).text = "Draft FP8. Paired changes in verified decode speed versus BF16."
    ET.SubElement(
        svg, "desc"
    ).text = "Small dots show individual timings. Dark diamonds show median changes. Right of zero is faster."

    def draw(tag, **attrs):
        return ET.SubElement(
            svg, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()}
        )

    ink = "#172f46"
    muted = "#475f73"

    def label(x, y, text, size=15, color=ink, anchor="start", bold=False):
        draw(
            "text",
            x=x,
            y=y,
            fill=color,
            font_family="system-ui, sans-serif",
            font_size=size,
            text_anchor=anchor,
            font_weight="bold" if bold else "normal",
        ).text = text

    draw("rect", width=1130, height=580, rx=14, fill="#f8fafc")
    label(28, 41, "NemoChonk  /  Draft projections", 26, bold=True)
    label(
        28,
        73,
        "Verified decode speed relative to BF16    •    32 tokens per run    •    8 paired runs per prefix",
        17,
        muted,
    )
    label(28, 121, "Prefix tokens", 15, muted, bold=True)
    for i, n in enumerate(rows):
        y = 175 + 56 * i
        if i % 2 == 0:
            draw("rect", x=15, y=y - 27, width=1100, height=54, rx=5, fill="#eaf0f5")
        label(28, y + 5, f"{n:,}", 17, bold=True)
    peak = max(abs(v) for row in rows.values() for a in arms for v in row[a]["pairs"])
    extent = max(1, math.ceil(peak))
    for j, (k, title, c) in enumerate(
        zip(arms[1:], labels, ("#245f9b", "#7c4296", "#087965"), strict=True)
    ):
        center = 268 + 319 * j
        label(center + 26, 121, title, 18, c, "middle", True)
        for side in (-1, 0, 1):
            x = center + side * 104
            draw(
                "line",
                x1=x,
                y1=147,
                x2=x,
                y2=482,
                stroke=muted if not side else "#b9c9d5",
            )
            label(x, 507, f"{side * extent:+d}%" if side else "0", 14, muted, "middle")
        for i, row in enumerate(rows.values()):
            y = 175 + 56 * i
            data = row[k]
            for h, v in enumerate(data["pairs"]):
                draw(
                    "circle",
                    cx=center + 104 * v / extent,
                    cy=y + ((h % 4) - 1.5) * 7,
                    r=3.3,
                    fill=c,
                    opacity="0.55",
                )
            v = data["median_pct"]
            x = center + 104 * v / extent
            draw("path", d=f"M{x} {y - 7}l7 7 -7 7 -7 -7z", fill=c, stroke="white")
            label(center + 117, y + 5, f"{v:+.2f}%", 14, c, bold=True)
    label(
        28,
        553,
        "Each dot is one pair. Diamonds show the median. Faster results are to the right of zero.",
        16,
        muted,
    )
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--svg", action="store_true")
    p.add_argument("--graphs", action="store_true")
    a = p.parse_args()
    rows = analyze(json.loads(a.data.read_text()), graphs=a.graphs)
    print(
        figure(rows, graphs=a.graphs)
        if a.svg
        else "\n".join(table(rows, graphs=a.graphs))
    )
