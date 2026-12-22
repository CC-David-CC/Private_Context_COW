"""Reuse the verified short-window projections between live sparse attention calls."""

from copy import copy

import torch

from nano_graph import DecodeGraphs
from nano_lookup import install_windows as pack_short
from nano_speed import reserve


class TextGraph:
    """Keep the prior visual path and pass the original rollback addresses through."""

    def __init__(self, dense, packed):
        if dense.width != packed.width or dense.slots is not packed.slots:
            raise ValueError("incompatible long graph")
        self.width = dense.width
        self.slots = dense.slots
        self.dense = dense
        self.packed = packed

    def step(self, model, ids):
        if model.visual is not None or model.position + len(ids) <= 2048:
            return self.dense.step(model, ids)
        return self.packed.step(model, ids)


@torch.inference_mode()
def install_windows(draft):
    model = draft.target
    if (
        model.trace is not None
        or model.staging is not None
        or hasattr(model, "lookup_projections")
        or model.decoder is None
        or model.verifier is None
        or set(model.verifiers) != {2, 3}
    ):
        raise ValueError("expected a fresh graph workspace")
    # Capture against a private view. Only publish it after every graph succeeds.
    view = copy(model)
    builder = copy(draft)
    builder.target = view
    pack_short(builder)
    view.fast_head, *projections = view.lookup_projections
    view.blocks = [copy(b) for b in model.blocks]
    recurrent = [b for b in view.blocks if b.kind == "M"]
    for block, projection in zip(recurrent, projections, strict=True):
        block.fast_qkvg = projection
    prior = {1: model.decoder, **model.verifiers, 4: model.verifier}
    windows = {}
    for n in range(1, 5):
        reserve()
        slots = None if n == 1 else draft.slots
        packed = DecodeGraphs(view) if n == 1 else DecodeGraphs(view, slots, width=n)
        windows[n] = TextGraph(prior[n], packed)
    reserve()
    model.lookup_projections = view.lookup_projections
    model.short_graphs = view.short_graphs
    model.decoder = windows[1]
    model.verifiers = {n: windows[n] for n in (2, 3)}
    model.verifier = windows[4]
