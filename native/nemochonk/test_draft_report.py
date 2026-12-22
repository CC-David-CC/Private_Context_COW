from xml.etree import ElementTree as ET

import pytest

from roofline.draft_report import ARMS, PREFIXES, analyze, figure, table


def data():
    return {
        "bytes": 54 * 2**20,
        "profile": "1" * 64,
        "orders": [ARMS[i:] + ARMS[:i] for i in range(4)] * 2,
        "samples": [
            {
                "prefix": n,
                "windows": 15,
                "tokens": 32,
                "min_free_bytes": 10 * 2**30,
                "proposals": 28,
                "seconds": {k: [0.2] * 8 for k in ARMS},
            }
            for n in PREFIXES
        ],
    }


def test_paired_statistics():
    doc = data()
    doc["samples"][0]["seconds"]["both"] = [0.1] * 5 + [0.4] * 3
    result = analyze(doc)
    assert result[2046]["both"]["median_pct"] == 100
    assert result[2046]["both"]["wins"] == 5
    assert result[2046]["both"]["rate"] == 320
    assert result[4096]["ffn"]["wins"] == 0
    assert "5/8" in list(table(result))[2]
    assert ET.fromstring(figure(result)).tag.endswith("svg")
    assert "NaN" not in figure(analyze(data()))


@pytest.mark.parametrize("key", ["bytes", "profile", "orders", "samples"])
def test_incomplete_run(key):
    doc = data()
    doc[key] = {
        "bytes": 54,
        "profile": "abc",
        "orders": [ARMS] * 8,
        "samples": doc["samples"][:-1],
    }[key]
    with pytest.raises(ValueError):
        analyze(doc)


@pytest.mark.parametrize("value", [0, -1, None, float("nan"), float("inf"), True])
def test_bad_time(value):
    doc = data()
    doc["samples"][0]["seconds"]["attention"][2] = value
    with pytest.raises(ValueError):
        analyze(doc)


@pytest.mark.parametrize(
    ("k", "v"),
    [
        ("windows", 4),
        ("proposals", 0),
        ("min_free_bytes", 7 * 2**30),
        ("tokens", 0),
        ("seconds", {}),
    ],
)
def test_incompatible_work(k, v):
    doc = data()
    doc["samples"][2][k] = v
    with pytest.raises(ValueError):
        analyze(doc)
