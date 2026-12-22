"""Policy, ownership and rollback checks for long text graphs."""

from types import SimpleNamespace

import pytest

import nano_lookup_long as long
from profile_nano import math_mode


def graph(n, slots, name):
    return SimpleNamespace(width=n, slots=slots, step=lambda m, ids: (name, ids))


@pytest.mark.parametrize("n", range(1, 5))
def test_limits_and_visual(n):
    slots = None if n == 1 else object()
    pair = long.TextGraph(graph(n, slots, "dense"), graph(n, slots, "packed"))
    ids = list(range(n))
    model = SimpleNamespace(visual=None, position=2048 - n)
    assert pair.step(model, ids) == ("dense", ids)
    model.position += 1
    assert pair.step(model, ids) == ("packed", ids)
    model.position = 400000 - n
    assert pair.step(model, ids) == ("packed", ids)
    model.visual = object()
    assert pair.step(model, ids) == ("dense", ids)
    for wrong in (graph(n + 1, slots, "bad"), graph(n, object(), "bad")):
        with pytest.raises(ValueError, match="incompatible"):
            long.TextGraph(pair.dense, wrong)


@pytest.mark.parametrize("failure", [0, 1, 2, 3, 4])
def test_capture_and_failure(monkeypatch, failure):
    slots = object()
    blocks = [SimpleNamespace(kind=k) for k in "MM*MM"]
    model = SimpleNamespace(
        decoder=graph(1, None, "old"),
        verifier=graph(4, slots, "old"),
        verifiers={n: graph(n, slots, "old") for n in (2, 3)},
        blocks=blocks,
        trace=None,
        staging=None,
        short_graphs={},
        fast_head=None,
    )
    old = vars(model).copy()
    draft = SimpleNamespace(target=model, slots=slots)
    data = tuple(object() for i in range(5))

    def short(builder):
        assert builder.target is not model and builder.slots is slots
        builder.target.lookup_projections = data
        builder.target.short_graphs = {"test": True}

    def capture(view, s=None, *, width=1):
        assert view.fast_head is data[0] and s is (slots if width > 1 else None)
        assert [b.fast_qkvg for b in view.blocks if b.kind == "M"] == list(data[1:])
        if width == failure:
            raise RuntimeError("capture failed")
        return graph(width, s, "new")

    monkeypatch.setattr(long, "pack_short", short)
    monkeypatch.setattr(long, "DecodeGraphs", capture)
    monkeypatch.setattr(long, "reserve", lambda: None)
    if failure:
        with pytest.raises(RuntimeError):
            long.install_windows(draft)
        assert vars(model) == old
    else:
        long.install_windows(draft)
        assert model.lookup_projections == data
        assert model.short_graphs == {"test": True}
        assert model.verifier.slots is slots
        assert [
            model.decoder.width,
            *(g.width for g in model.verifiers.values()),
            model.verifier.width,
        ] == [1, 2, 3, 4]
        with pytest.raises(ValueError, match="fresh"):
            long.install_windows(draft)
    assert model.fast_head is None and all(
        not hasattr(b, "fast_qkvg") for b in model.blocks
    )


@pytest.mark.parametrize(
    "math,head", [("exact", "int8"), ("fast95", "int8-64k"), ("fast90", "int8-64k")]
)
def test_profile_restriction(monkeypatch, math, head):
    monkeypatch.setenv("PCC_NANO_MATH", math)
    monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", head)
    monkeypatch.setenv("PCC_NANO_OUTPUT_LAYOUT", "lookup12-long")
    with pytest.raises(ValueError, match="lookup12-long"):
        math_mode("strata-humming")
