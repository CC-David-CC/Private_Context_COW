import numpy as np
import pytest

from qualify_extra_weights import packed_strip
from roofline.long_report import analyze, figure
from roofline.lut_planes import decode, encode
from test_long_report import fixture


def test_same_table():
    rng = np.random.default_rng(315)
    for groups in (1, 4, 100, 512):
        exps = rng.integers(99, 111, 128 * groups, dtype=np.uint16)
        exps[::40] = rng.integers(20, 210, len(exps[::40]), dtype=np.uint16)
        raw = (exps << 7) | rng.integers(0, 128, len(exps), dtype=np.uint16)
        fast = packed_strip(raw)
        assert np.array_equal(decode(*fast), raw)
        for a, b in zip(fast, encode(raw), strict=True):
            assert np.array_equal(a, b)
    bad = np.arange(128, dtype=np.uint16) << 7
    for fn in (encode, packed_strip):
        with pytest.raises(ValueError, match="no shared range"):
            fn(bad)


def build_rows():
    data = fixture()
    data["bytes"] = 9 * 400000 * 128 * 4
    for row in data["samples"]:
        n = row["prefix"]
        times = row["seconds"]
        row["seconds"] = {"original": times["dense"], "expanded": times["lookup"]}
        count = (9 if row["mode"] == "mtp" else 8) if n >= 131072 else 0
        row["calls"] = [10] * count + [0] * (9 - count)
        row["rows_unpacked"] = [5 * n] * count + [0] * (9 - count)
    return data


def test_independent_figure():
    data = build_rows()
    rows = analyze(data, expanded=True)
    assert "Original ranker" in figure(rows, expanded=True)
    with pytest.raises(ValueError, match="missing control"):
        analyze(data)


@pytest.mark.parametrize(
    "case", ["storage", "prefix", "reuse", "init", "extra", "shape"]
)
def test_missing_measurements(case):
    data = build_rows()
    first, last = data["samples"][0], data["samples"][-1]
    if case == "storage":
        data["bytes"] -= 1
    if case == "prefix":
        first["calls"][1] = 1
    if case == "reuse":
        last["rows_unpacked"][0] *= 2
    if case == "init":
        last["calls"][-1] = 0
    if case == "extra":
        last["calls"][0] = False
    if case == "shape":
        last["calls"].pop()
    with pytest.raises(ValueError):
        analyze(data, expanded=True)
