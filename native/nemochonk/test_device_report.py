from copy import deepcopy

import pytest

from roofline.device_report import ATTENTION, WINDOWS, attention, summarize


def data():
    return {
        "samples": [
            {
                "rep": r,
                "prompt": p,
                "arm": a,
                "windows": 96,
                "n": 192,
                "seconds": 1.0 if a == "current" else 0.8,
                "free": 9 * 2**30,
            }
            for r in range(1, 5)
            for p in range(6)
            for a in WINDOWS
        ]
    }


def test_report():
    result = summarize(data(), WINDOWS)
    assert result["current"]["median_tps"] == 192
    assert result["repair"]["median_tps"] == 240
    assert result["repair"]["wins_vs_first"] == 24


def test_incomplete_or_incompatible():
    d = data()
    d["samples"].pop()
    with pytest.raises(ValueError):
        summarize(d, WINDOWS)
    for key, value in {
        "windows": 97,
        "free": 1,
        "seconds": float("inf"),
        "n": 193,
    }.items():
        d = data()
        d["samples"][-1][key] = value
        with pytest.raises(ValueError):
            summarize(d, WINDOWS)
    d = data()
    d["samples"].append(deepcopy(d["samples"][0]))
    with pytest.raises(ValueError):
        summarize(d, WINDOWS)


def test_transfer_needs_paired_outputs():
    from roofline.device_report import transfer

    rows = [
        {"rep": r, "prompt": i, "arm": a, "seconds": t, "n": 120}
        for r in (1, 2)
        for i in range(6)
        for a, t in (("candidate", 0.5), ("baseline", 1.0))
    ]
    result = transfer({"samples": rows})
    assert result["wins"] == 12 and result["candidate"]["pooled_tps"] == 240
    rows[0]["n"] -= 1
    with pytest.raises(ValueError):
        transfer({"samples": rows})


def test_attention_requires_same_schedule_and_separates_prompt_lengths():
    d = data()
    for m in d["samples"]:
        m["arm"] = ATTENTION[WINDOWS.index(m["arm"])]
        m["seconds"] = 2.0 if m["prompt"] == 5 else 1.0
    result = attention(d)["both"]
    assert result["short_tps"] == 192
    assert result["long_tps"] == 96
    assert result["median_tps"] == round(1152 / 7, 3)
    d["samples"][1]["windows"] += 1
    with pytest.raises(ValueError, match="schedule"):
        attention(d)
