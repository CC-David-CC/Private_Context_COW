"""Offline dot plot of verified rates from the four paired screens."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

from device_report import DEPTH, SPLIT, STRICT, WINDOWS, summarize


def figure():
    chart = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1000 940", role="img"
    )
    ET.SubElement(
        chart, "title"
    ).text = "NemoChonk verified decode speed on one RTX PRO 6000 Blackwell"
    ET.SubElement(
        chart, "desc"
    ).text = "Each row reports verified tokens per second over four trials, with range and median. A 0.55 cutoff is fastest among the single thresholds."
    ink = "#132d42"
    dim = "#465e72"
    green = "#007763"
    ET.SubElement(chart, "rect", width="1000", height="940", rx="20", fill="#f6f8f9")
    group = ET.SubElement(chart, "g", {"font-family": "DejaVu Sans, sans-serif"})

    def label(x, y, value, size=15, color=ink, bold=False, align="start"):
        ET.SubElement(
            group,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            style=f"font-size:{size}px;font-weight:{700 if bold else 400};text-anchor:{align}",
        ).text = value

    def line(x, y, end, height, stroke, width=1):
        ET.SubElement(
            group,
            "line",
            x1=str(x),
            y1=str(y),
            x2=str(end),
            y2=str(height),
            stroke=stroke,
            **{"stroke-width": str(width)},
        )

    def coord(rate):
        return 290 + (rate - 186) * 36

    label(36, 48, "When should the draft stop guessing?", 30, ink, True)
    label(
        36,
        79,
        "NemoChonk   /   RTX PRO 6000 Blackwell   /   Six prompts, 1,152 verified tokens per trial",
        17,
        dim,
    )
    label(36, 115, "Within each screen", 15, dim, True)
    label(894, 115, "Tokens/s", 15, dim, True, "end")
    label(975, 115, "Calls", 15, dim, True, "end")
    for tick in range(186, 201, 2):
        x = coord(tick)
        line(x, 130, x, 865, "#d3dee4")
        label(x, 115, str(tick), 14, dim, False, "middle")
    screens = (
        (
            331,
            "01    Stream and cache",
            WINDOWS,
            [
                "Previous graph path",
                "GPU draft IDs",
                "+ Reuse next choice",
                "+ Cache repair graphs",
            ],
        ),
        (
            334,
            "02    Stop by confidence",
            DEPTH,
            ["Prior depth rule", "0.10", "0.30", "0.55"],
        ),
        (337, "03    Stricter cutoffs", STRICT, STRICT),
        (
            340,
            "04    Second / third cutoff",
            SPLIT,
            ["0.55 / 0.55", "0.45 / 0.55", "0.55 / 0.40", "0.55 / 0.70"],
        ),
    )
    for i, (number, title, arms, labels) in enumerate(screens):
        doc = json.loads(Path(__file__).with_name(f"device{number}.json").read_text())
        data = summarize(doc, arms)
        y = 152 + i * 187
        ET.SubElement(
            group,
            "rect",
            x="23",
            y=str(y - 21),
            width="954",
            height="30",
            rx="4",
            fill="#e2eaef",
        )
        label(36, y, title, 16, ink, True)
        for j, (arm, name) in enumerate(zip(arms, labels, strict=True)):
            row = data[arm]
            ypos = y + 36 + 36 * j
            value = row["median_tps"]
            hi = arm == "0.55" or (arm == "repair" and i == 0)
            color = green if hi else "#356790"
            label(36, ypos, name, 16, green if hi else ink, hi)
            a, b = map(coord, row["range"])
            line(a, ypos - 5, b, ypos - 5, color, 3)
            for point in (a, b):
                line(point, ypos - 10, point, ypos, color, 1.7)
            ET.SubElement(
                group,
                "circle",
                cx=str(coord(value)),
                cy=str(ypos - 5),
                r="5",
                fill=color,
                stroke="white",
            )
            label(892, ypos, f"{value:.2f}", 16, color, True, "end")
            label(970, ypos, str(row["windows"]), 16, dim, False, "end")
    label(
        36,
        895,
        "Dot = median   |   Whiskers = full range of four timed trials   |   Calls = target checks per trial",
        15,
        dim,
    )
    label(
        36,
        919,
        "Green marks the cache repair setting and the repeated 0.55 cutoff. Compare settings within a screen.",
        14,
        dim,
    )
    return ET.tostring(chart, encoding="unicode")


if __name__ == "__main__":
    print(figure())
