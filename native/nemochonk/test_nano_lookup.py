"""Keep the lookup layout private to freshly captured short windows."""

from types import SimpleNamespace

import pytest
import torch

import nano_lookup as layout
from profile_nano import math_mode


def fake():
    blocks = [SimpleNamespace(kind="M", qkvg=object()) for _ in range(32)]
    blocks.insert(10, SimpleNamespace(kind="A"))
    model = SimpleNamespace(
        math="exact",
        blocks=blocks,
        out=object(),
        fast_head=None,
        short_graphs={(1, 128): "prior", (4, 128): "prior"},
        position=0,
    )
    return SimpleNamespace(target=model, position=0, slots=object())


@pytest.mark.parametrize("failure", ["packing", "graph", None])
def test_capture(monkeypatch, failure):
    draft = fake()
    model = draft.target
    original = model.short_graphs
    projections = []

    def project(m, w, width):
        assert m is model
        assert (w is model.out) == (width == layout.HEAD)
        if failure == "packing" and len(projections) == 10:
            raise RuntimeError("packing")
        p = object()
        projections.append(p)
        return p

    def capture(view, slots, count, width):
        assert view is not model
        assert slots is (None if count == 1 else draft.slots)
        assert width == 128 and view.fast_head is projections[0]
        assert [b.fast_qkvg for b in view.blocks if b.kind == "M"] == projections[1:]
        assert not hasattr(view.blocks[10], "fast_qkvg")
        assert all(a is not b for a, b in zip(view.blocks, model.blocks, strict=True))
        if failure == "graph" and count == 4:
            raise RuntimeError("graph")
        return count

    monkeypatch.setattr(layout, "reserve", lambda: None)
    monkeypatch.setattr(layout, "Projection", project)
    monkeypatch.setattr(layout, "Window", capture)
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            layout.install_windows(draft)
        assert model.short_graphs is original and not hasattr(
            model, "lookup_projections"
        )
    else:
        layout.install_windows(draft)
        assert len(projections) == 33 and model.lookup_projections == tuple(projections)
        assert list(model.short_graphs.values()) == [1, 4]
    assert model.fast_head is None and all(
        not hasattr(b, "fast_qkvg") for b in model.blocks
    )


@pytest.mark.parametrize(
    "reason", ["count", "position", "draft", "head", "existing", "mode"]
)
def test_wrong_model(reason):
    d = fake()
    if reason == "count":
        d.target.blocks.pop()
    elif reason == "position":
        d.target.position = 3
    elif reason == "draft":
        d.position = 3
    elif reason == "head":
        d.target.fast_head = object()
    elif reason == "existing":
        d.target.blocks[0].fast_qkvg = object()
    else:
        d.target.math = "fast90"
    with pytest.raises(ValueError, match="fresh"):
        layout.install_windows(d)


def test_bad_projection():
    with pytest.raises(ValueError, match="projection"):
        layout.Projection(None, torch.ones(4, 3), layout.HEAD)
    rejected = layout.Projection.__new__(layout.Projection)
    with pytest.raises(ValueError, match="contiguous"):
        rejected(torch.ones(3, 3072, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "head,math", [("int8", "exact"), ("int8-64k", "fast95"), ("int8-64k", "fast90")]
)
def test_wrong_profile(monkeypatch, head, math):
    monkeypatch.setenv("PCC_NANO_OUTPUT_LAYOUT", "lookup12")
    monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", head)
    monkeypatch.setenv("PCC_NANO_MATH", math)
    with pytest.raises(ValueError, match="lookup12"):
        math_mode("strata-humming")
