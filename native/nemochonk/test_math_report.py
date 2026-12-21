"""Check complete timing coverage and the redacted public figure."""

from xml.etree import ElementTree as ET

import pytest

from roofline.math_chart import chart
from roofline.math_report import summarize


def rows():
    return [
        {
            "rep": rep,
            "mode": mode,
            "prompt": prompt,
            "prefix": 10 + prompt,
            "feed": 0.1,
            "n": 192,
            "calls": 192 if mode == "target" else 96,
            "decode": 2 if mode == "target" else 1,
            "free": 10 * 2**30,
        }
        for rep in range(1, 6)
        for mode in ("target", "mtp")
        for prompt in range(6)
    ]


def test_complete():
    base = summarize(rows())
    assert base["mtp"]["median"]["decode_tps"] == 192
    assert base["target"]["median"]["tokens_per_window"] == 1
    assert base["mtp"]["by_prompt"][0]["median_total_ms"] == 1100
    full = {**base, "hits_by_prompt": [152] * 36}
    tree = ET.fromstring(
        chart(
            {
                "measurements": {"reference": base, "fast95": full},
                "prompts": 36,
                "steps": 160,
            }
        )
    )
    labels = list(tree.itertext())
    assert "95.00%" in labels and "5,472 / 5,760" in labels


@pytest.mark.parametrize(
    ("key", "value"),
    [("rep", 2), ("prefix", 400), ("decode", 0), ("feed", float("nan")), ("n", 190)],
)
def test_invalid(key, value):
    bad = rows()
    bad[0][key] = value
    with pytest.raises(ValueError):
        summarize(bad)
