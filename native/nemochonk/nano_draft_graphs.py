"""Capture only the draft's fixed-shape projections. Ranking uses the live prefix."""

from copy import copy

import torch

from nano_speed import capture, reserve


def check(ok, message):
    if not ok:
        raise ValueError(message)


NAMES = ("attention.wk", "attention.wv", "attention.indexer.wk", "attention.wq")


class Replays:
    """Only the accelerated single-row draft owns this input buffer."""

    def __init__(self, source, x):
        self.dense = source.linear
        self.x = x
        self.before, self.input_projections = capture(
            lambda: {k: self.dense(self.x, k) for k in NAMES}
        )
        self.scratch = x.new_zeros(4, 4096)
        self.after, self.output = capture(
            lambda: self.dense(self.scratch, "attention.wo")
        )
        self.calls = 0

    def __call__(self, x, name):
        if name in self.input_projections:
            check(x is self.x, "graph input changed")
            return self.input_projections[name]
        if name == "attention.wo":
            check(
                x.shape == self.scratch.shape and x.dtype == self.scratch.dtype,
                "graph output shape",
            )
            self.scratch.copy_(x)
            self.after.replay()
            self.calls += 1
            return self.output
        return self.dense(x, name)


def build_replays(source, graph):
    graph.project = Replays(source, graph.parts[2])


class Around:
    def __init__(self, original, graph):
        self.original = original
        self.driver = copy(original)
        self.driver.block = copy(original.block)
        self.projections = graph.project
        self.driver.block.linear = self.projections

    def sparse(self, x, runtime, *, cache_only=False):
        if cache_only or x is not self.projections.x or runtime.active != 1:
            return self.original.sparse(x, runtime, cache_only=cache_only)
        self.projections.before.replay()
        return self.driver.sparse(x, runtime)


def captured(pair):
    original, graph = pair
    layer = copy(original)
    wrapper = Around(layer.sparse.__self__, graph)
    layer.sparse = wrapper.sparse
    return (layer, graph), wrapper.projections


@torch.inference_mode()
def prepare(draft):
    check(
        draft.position == draft.target.position == 0
        and draft.accelerator is not None
        and not hasattr(draft.accelerator, "project"),
        "expected fresh draft graphs",
    )
    reserve()
    build_replays(draft.block, draft.accelerator)
    reserve()


def attach(draft):
    from nano_index import Sparse

    check(
        isinstance(draft.block.sparse.__self__, Sparse), "missing draft index wrapper"
    )
    (layer, _), _ = captured((draft.block, draft.accelerator))
    draft.block = layer
