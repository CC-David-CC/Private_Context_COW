from copy import deepcopy
from xml.etree import ElementTree as ET

import pytest

from roofline.lookup_chart import LABELS, PROFILES, combine
from roofline.math_chart import chart


def fixture():
    row = {
        "prefixes": [10] * 6,
        "checks": ["full-logits"],
        "eligible": ["100"],
        "floor_pct": 100,
        "hits_by_prompt": [160] * 36,
        "target": {"trials": [0] * 5, "median": {"decode_tps": 100}},
        "mtp": {"trials": [0] * 5, "median": {"decode_tps": 150}},
    }
    data = {}
    for name, (_, p) in PROFILES.items():
        runs = {
            k: deepcopy(row)
            for k in ("reference", "exact", "fast95", "fast90", "exact_draft8")
        }
        runs["exact_draft8"]["profile"] = p
        data[name] = {
            "prompts": 36,
            "steps": 160,
            "timed_tokens_per_prompt": 192,
            "reference_profile": "fixture",
            "measurements": runs,
        }
    return data


def test_panel():
    labels = list(ET.fromstring(chart(combine(fixture()), names=LABELS)).itertext())
    assert all(s in labels for s in LABELS.values())


@pytest.mark.parametrize(
    "bad", ["control", "fingerprint", "trials", "hits", "prefix", "checks"]
)
def test_mismatch(bad):
    reports = fixture()
    m = reports["lookup"]["measurements"]
    row = m["exact_draft8"]
    if bad == "control":
        m["reference"]["target"]["median"]["decode_tps"] += 1
    elif bad == "fingerprint":
        row["profile"] = PROFILES["smaller"][1]
    elif bad == "trials":
        row["mtp"]["trials"].pop()
    elif bad == "hits":
        row["hits_by_prompt"][-1] = 159
    elif bad == "prefix":
        row["prefixes"][0] += 1
    else:
        row["checks"].clear()
    with pytest.raises(ValueError):
        combine(reports)
