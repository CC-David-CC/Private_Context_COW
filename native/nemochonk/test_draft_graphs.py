from types import SimpleNamespace

import pytest
import torch

import nano_draft_graphs as dg
from qualify_draft_fp8 import orders as schedule


def test_balanced_orders():
    arms = ("a", "b", "c", "d")
    orders = schedule(arms)
    for column in zip(*orders, strict=True):
        assert all(column.count(name) == 2 for name in arms)
    with pytest.raises(ValueError):
        schedule(("a",) * 4)


def test_live_input_guard(monkeypatch):
    x = torch.ones(4, 3072)
    replays = []

    def capture(fn):
        return SimpleNamespace(replay=lambda: replays.append(True)), fn()

    monkeypatch.setattr(dg, "capture", capture)

    class Driver:
        def __init__(self):
            self.block = SimpleNamespace(linear=lambda x, name: x + 1)

        def sparse(self, x, runtime, cache_only=False):
            if cache_only:
                return None
            return self.block.linear(x, "attention.wq")

    driver = Driver()
    graph = SimpleNamespace(parts=[None, None, x])
    dg.build_replays(driver.block, graph)
    wrapper = dg.Around(driver, graph)
    runtime = SimpleNamespace(active=1)
    assert wrapper.sparse(x, runtime, cache_only=True) is None
    assert torch.equal(wrapper.sparse(x + 3, runtime), x + 4)
    runtime.active = 2
    wrapper.sparse(x, runtime)
    assert not replays
    runtime.active = 1
    assert torch.equal(wrapper.sparse(x, runtime), x + 1)
    assert replays == [True]
    with pytest.raises(ValueError, match="input changed"):
        wrapper.projections(x.clone(), "attention.wq")
    with pytest.raises(ValueError, match="output shape"):
        wrapper.projections(x, "attention.wo")
    z = torch.randn(4, 4096)
    wrapper.projections(z, "attention.wo")
    assert torch.equal(wrapper.projections.scratch, z)
    assert wrapper.projections.calls == 1 and len(replays) == 2
    assert torch.equal(wrapper.projections(x, "other"), x + 1)


def test_capture_order_and_cleanup(monkeypatch):
    import nano_shortlist
    import qualify_draft_fp8 as bench

    original = nano_shortlist.DraftGraphs
    draft = SimpleNamespace(block=SimpleNamespace(packed={"test": True}))
    seen = []

    def graph(view):
        seen.append(bool(view.block.packed))
        return SimpleNamespace()

    monkeypatch.setattr(bench, "DraftGraphs", graph)
    with pytest.raises(RuntimeError, match="interrupt"), bench.capture_controls():
        result = nano_shortlist.DraftGraphs(draft)
        assert result.dense_control is not result
        assert seen == [False, True]
        assert draft.block.packed == {"test": True}
        raise RuntimeError("interrupt")
    assert nano_shortlist.DraftGraphs is original


@pytest.mark.parametrize(("flag", "scales"), [("0", True), ("", True), ("1", False)])
def test_graph_option_guard(monkeypatch, flag, scales):
    from profile_nano import math_mode

    for k, v in {
        "MATH": "exact",
        "DRAFT_HEAD": "int8-64k",
        "OUTPUT_LAYOUT": "lookup12-index",
        "DRAFT_GRAPH": flag,
    }.items():
        monkeypatch.setenv("PCC_NANO_" + k, v)
    if scales:
        monkeypatch.setenv("PCC_NANO_DRAFT_SCALES", "/example")
    else:
        monkeypatch.delenv("PCC_NANO_DRAFT_SCALES", raising=False)
    with pytest.raises(ValueError, match="DRAFT_GRAPH"):
        math_mode("strata-humming")
