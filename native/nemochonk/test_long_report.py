from xml.etree import ElementTree as ET

import pytest

from roofline.long_report import PREFIXES, analyze, figure


def fixture():
    samples = [
        {
            "prefix": n,
            "mode": m,
            "windows": 32 if m == "target" else 12,
            "tokens": 32,
            "seconds": {"dense": [1.0, 2.0, 2.0, 1.0], "lookup": [0.5, 1.0, 1.0, 0.5]},
            "min_free_bytes": 9 * 2**30,
        }
        for n in PREFIXES
        for m in ("target", "mtp")
    ]
    return {"samples": samples, "profile": "a" * 64, "rollbacks_per_prefix": 4}


def test_paired_figure():
    rows = analyze(fixture())
    assert len(rows) == 12
    assert all(v["gain"] == 100 and v["wins"] == 4 for v in rows.values())
    labels = list(ET.fromstring(figure(rows)).itertext())
    assert "399,968" in labels and "+100.0%" in labels


@pytest.mark.parametrize(
    "fault",
    [
        "repeated",
        "missing",
        "identity",
        "budget",
        "bad-time",
        "control",
        "repetitions",
        "safety",
        "rollback",
        "windows",
    ],
)
def test_invalid_panel(fault):
    data = fixture()
    rows = data["samples"]
    row = rows[1]
    if fault == "repeated":
        rows.append(row)
    elif fault == "missing":
        rows.pop()
    elif fault == "identity":
        data["profile"] = "bad"
    elif fault == "budget":
        row["tokens"] = 31
    elif fault == "bad-time":
        row["seconds"]["dense"][0] = float("nan")
    elif fault == "control":
        row["seconds"].pop("dense")
    elif fault == "repetitions":
        row["seconds"]["lookup"].pop()
    elif fault == "safety":
        row["min_free_bytes"] = 1
    elif fault == "rollback":
        data["rollbacks_per_prefix"] = 0
    elif fault == "windows":
        row["windows"] = 1
    with pytest.raises(ValueError):
        analyze(data)
