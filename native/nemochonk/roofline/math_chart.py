"""Render the public aggregate as a static GitHub figure, using only the standard library."""

import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET


def chart(data, *, names=None):
    results = data["measurements"]
    names = names or {
        "reference": "Reference",
        "exact": "Exact",
        "exact_draft8": "Exact + D8",
        "fast95": "Fast95",
        "fast90": "Fast90",
    }
    total = data["prompts"] * data["steps"]
    rows = [(name, results[name]) for name in names if name in results]
    scale = (
        math.ceil(max(row["mtp"]["median"]["decode_tps"] for _, row in rows) / 50) * 50
    )
    h = 175 + len(rows) * 84
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 1000 {h}", role="img"
    )
    ET.SubElement(
        svg, "title"
    ).text = "NemoChonk decode throughput and next-token agreement"
    ET.SubElement(
        svg, "desc"
    ).text = "Paired ordinary and assisted decode. Each row also reports matches against the installed reference on identical prefixes."

    def rect(x, y, w, height, color):
        ET.SubElement(
            svg,
            "rect",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(height),
            rx="3",
            fill=color,
        )

    def label(x, y, s, size=16, fill="#27384c", weight=400, align="start"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=fill,
            **{
                "font-family": "DejaVu Sans, sans-serif",
                "font-size": str(size),
                "font-weight": str(weight),
                "text-anchor": align,
            },
        ).text = s

    rect(0, 0, 1000, h, "#f7fafc")
    label(26, 36, "NemoChonk decode speed and agreement", 25, weight=700)
    label(
        26,
        65,
        "RTX PRO 6000 Blackwell    /    one sequence    /    median of five runs    /    400K capacity",
    )
    label(26, 106, "Mode", 16, weight=700)
    base = 163
    width = 449
    for x, color, name in [
        (base, "#93b0d3", "Target only"),
        (base + 160, "#08756d", "Speculative"),
    ]:
        rect(x, 93, 22, 13, color)
        label(x + 31, 106, name, 16, weight=700)
    label(704, 106, "Top token", 16, weight=700)
    label(838, 106, "Matches", 16, weight=700)
    for i, (key, row) in enumerate(rows):
        y = 127 + i * 84
        rect(24, y - 5, 952, 1, "#d6e2eb")
        label(26, y + 39, names[key], 18, weight=700)
        for offset, kind, color in [(9, "target", "#93b0d3"), (35, "mtp", "#08756d")]:
            tps = row[kind]["median"]["decode_tps"]
            n = width * tps / scale
            rect(base, y + offset, n, 19, color)
            label(base + n + 9, y + offset + 16, f"{tps:.2f}", 15, weight=700)
        if key == "reference":
            label(704, y + 38, "Reference")
        else:
            hits = sum(row["hits_by_prompt"])
            label(704, y + 38, f"{hits / total:.2%}", 18, weight=700)
            label(838, y + 38, f"{hits:,} / {total:,}", 16)
    label(
        26,
        h - 19,
        "Bars start at zero and show generated tokens per second. Agreement uses the same reference prefixes.",
        15,
    )
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    print(chart(json.loads(Path(sys.argv[1]).read_text())))
