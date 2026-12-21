"""The proposal-only head cannot replace target arithmetic or silently skip MTP."""

from types import SimpleNamespace

import pytest

import nano_draft8
from profile_nano import math_mode


def test_draft_only_policy(monkeypatch):
    monkeypatch.setenv("PCC_NANO_RECONSTRUCTION", "fixture")
    monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", "int8")
    monkeypatch.delenv("PCC_NANO_MATH", raising=False)
    with pytest.raises(ValueError):
        math_mode("strata-humming")
    for mode in ("fast95", "fast90"):
        monkeypatch.setenv("PCC_NANO_MATH", mode)
        with pytest.raises(ValueError):
            math_mode("strata-humming")
    monkeypatch.setenv("PCC_NANO_MATH", "exact")
    assert math_mode("strata-humming") == "exact"
    monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", "invalid")
    with pytest.raises(ValueError):
        math_mode("strata-humming")


@pytest.mark.parametrize("fail", [False, True])
def test_private_capture(monkeypatch, fail):
    target = SimpleNamespace(
        position=0, fast_head=None, math="exact", out=object(), embed=object()
    )
    original, proposed, accelerated = object(), object(), object()
    draft = SimpleNamespace(target=target, position=0, accelerator=original)

    def capture(view):
        assert view is not draft and view.target is not draft.target
        assert view.target.embed is target.embed
        assert view.target.fast_head is proposed
        assert target.fast_head is None
        if fail:
            raise RuntimeError("capture")
        return accelerated

    monkeypatch.setattr(nano_draft8, "DraftGraphs", capture)
    monkeypatch.setattr(nano_draft8, "RowInt8", lambda weight, logits: proposed)
    monkeypatch.setattr(nano_draft8, "reserve", lambda: None)
    if fail:
        with pytest.raises(RuntimeError, match="capture"):
            nano_draft8.install(draft)
        assert draft.accelerator is original
    else:
        nano_draft8.install(draft)
        assert draft.accelerator is accelerated
        assert draft.proposal_head is proposed
    assert target.fast_head is None
    draft.position = 1
    with pytest.raises(ValueError, match="consuming"):
        nano_draft8.install(draft)
    with pytest.raises(ValueError, match="MTP"):
        nano_draft8.install(None)
