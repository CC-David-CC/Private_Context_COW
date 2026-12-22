from types import SimpleNamespace

import pytest
import torch

import nano_planes
from profile_nano import math_mode
from qualify_bf16_planes import column_order


def test_column_permutation_only_reorders():
    order = column_order()
    assert torch.equal(order.sort().values, torch.arange(3072))


@pytest.mark.parametrize(
    "head,math,layout",
    [
        ("int8", "exact", "planes12"),
        ("int8-64k", "exact", "unknown"),
        ("int8-64k", "fast95", "planes12"),
        ("int8-64k", "fast90", "planes12"),
        (None, "exact", "planes12"),
    ],
)
def test_packed_policy_rejected(monkeypatch, head, math, layout):
    monkeypatch.setenv("PCC_NANO_OUTPUT_LAYOUT", layout)
    monkeypatch.setenv("PCC_NANO_MATH", math)
    monkeypatch.setenv("PCC_NANO_RECONSTRUCTION", "fixture")
    if head is not None:
        monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", head)
    else:
        monkeypatch.delenv("PCC_NANO_DRAFT_HEAD", raising=False)
    with pytest.raises(ValueError, match="planes12"):
        math_mode("strata-humming")


@pytest.mark.parametrize("fault", [True, False])
def test_private_window_bindings(monkeypatch, fault):
    prior = {(1, 128): None, (2, 128): None}
    original = object()
    model = SimpleNamespace(
        math="exact", out=original, fast_head=None, short_graphs=prior, position=0
    )
    draft = SimpleNamespace(target=model, position=0, slots=object())
    head = object()
    monkeypatch.setattr(nano_planes, "reserve", lambda: None)
    monkeypatch.setattr(nano_planes, "PackedLogits", lambda m: head)

    def window(view, slots, count, width):
        assert view is not model and view.out is original and view.fast_head is head
        assert width == 128 and slots is (draft.slots if count > 1 else None)
        if fault and count == 2:
            raise RuntimeError("capture failure")
        return count

    monkeypatch.setattr(nano_planes, "Window", window)
    if fault:
        with pytest.raises(RuntimeError, match="capture failure"):
            nano_planes.install_windows(draft)
        assert model.short_graphs is prior and not hasattr(model, "packed_logits")
    else:
        nano_planes.install_windows(draft)
        assert model.packed_logits is head
        assert list(model.short_graphs.values()) == [1, 2]
    assert model.fast_head is None and model.out is original
    model.position = 1
    with pytest.raises(ValueError, match="fresh Exact"):
        nano_planes.install_windows(draft)
