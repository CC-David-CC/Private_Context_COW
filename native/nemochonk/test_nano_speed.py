"""CPU checks for math policy, causal indices and adaptive verification."""

import pytest
import torch

from continuation import Image, Session
from nano_qualification import passes
from nano_speed import causal_tables
from profile_nano import math_mode
from test_continuation import Drafter, Target


@pytest.mark.parametrize("mode", ["exact", "fast95", "fast90"])
def test_policy(monkeypatch, mode):
    monkeypatch.delenv("PCC_NANO_MATH", raising=False)
    assert math_mode("triton") is None
    monkeypatch.setenv("PCC_NANO_MATH", mode)
    monkeypatch.delenv("PCC_NANO_RECONSTRUCTION", raising=False)
    with pytest.raises(ValueError):
        math_mode("strata-humming")
    monkeypatch.setenv("PCC_NANO_RECONSTRUCTION", "fixture")
    with pytest.raises(ValueError):
        math_mode("strata")
    assert math_mode("strata-humming") == mode
    monkeypatch.setenv("PCC_NANO_MATH", "fast")
    with pytest.raises(ValueError):
        math_mode("strata-humming")


@pytest.mark.parametrize(
    ("mode", "minimum"), [("exact", 100), ("fast95", 95), ("fast90", 90)]
)
def test_threshold(mode, minimum):
    assert passes(mode, minimum, 100)
    assert not passes(mode, minimum * 1000 - 1, 100000)
    assert not passes(mode, 0, 0)
    assert not passes(mode, 11, 10)


def test_floor_requires_a_mode(monkeypatch):
    monkeypatch.delenv("PCC_NANO_MATH", raising=False)
    monkeypatch.setenv("PCC_NANO_MIN_TOP1", "95")
    with pytest.raises(ValueError, match="requires PCC_NANO_MATH"):
        math_mode("strata-humming")


def test_tables():
    tables = causal_tables("cpu")
    assert sum(t.nbytes for t in tables.values()) == 22347776
    for width, table in tables.items():
        col = torch.arange(width, dtype=torch.int32)
        for start in range(0, width, 128):
            lengths = start + 1 + torch.arange(128)
            expected = torch.where(col[None, :] < lengths[:, None], col, -1)
            assert torch.equal(expected, table[start : start + 128])


@pytest.mark.parametrize("cut", [1, 2, 3, 4, 7, 12])
def test_depth_is_a_hint_only(cut):
    def new(profile):
        model = Target()
        model.math = "exact"
        return Session(model, Drafter(model), profile)

    prefix = [41, 82, 13]
    s = new("a" * 64)
    parent = s.feed(prefix)
    expected = s.generate(17)
    image = s.current.dumps()
    s.restore(parent, prefix)
    s.generate(7, defer=True)
    s.abort()
    assert s._depth == 2
    partial = s.generate(cut)
    history = prefix + partial
    restored = new("a" * 64)
    restored.restore(Image.loads(s.current.dumps(), restored, history), history)
    assert partial + restored.generate(17 - cut) == expected
    assert restored.current.dumps() == image
    with pytest.raises(ValueError):
        Image.loads(s.current.dumps(), new("b" * 64), history)
