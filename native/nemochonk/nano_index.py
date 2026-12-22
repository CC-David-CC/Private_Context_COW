"""Optional FP32 index scratch for the long text graphs, never checkpoint state."""

from collections.abc import Mapping
from copy import copy
from types import SimpleNamespace

import torch

from nano_lookup_long import install_windows as install_long
from nano_speed import reserve

START = 131072


class Ranking:
    """Rebuild missing keys in weight order, including overwritten speculative rows."""

    def __init__(self, ops, packed):
        self.ops = ops
        self.packed = packed
        self.keys = packed.new_empty((len(packed), 128), dtype=torch.float32)
        self.valid = 0
        self.enabled = True
        self.calls = self.refilled = 0

    def __getattr__(self, name):
        return getattr(self.ops, name)

    def truncate(self, position):
        self.valid = min(self.valid, position)

    def rank_index(self, q, w, packed, active, return_scores):
        n = len(packed)
        if (
            packed.data_ptr() != self.packed.data_ptr()
            or n > len(self.keys)
            or packed.shape[1:] != (132,)
            or packed.dtype != torch.uint8
            or not packed.is_contiguous()
            or not 0 < active <= n
        ):
            raise ValueError("wrong packed index or length")
        self.truncate(n - active)
        if not self.enabled or n < START or len(q) != 4 or return_scores:
            return self.ops.rank_index(q, w, packed, active, return_scores)
        # Identical FP32 scoring expression to the reference tiled implementation.
        # Do not read the rejected tail or any rows beyond the live prefix.
        begin = self.valid
        self.keys[begin:n].copy_(self.ops.unpack_index(packed[begin:]))
        self.valid = n
        self.calls += 1
        self.refilled += n - begin
        scores = ((q @ self.keys[:n].T).relu_() * w[..., None]).sum(1)
        return self.ops.select_prefix(scores[:active])


class Canonical(Mapping):
    """Hand out canonical buffers to prefill, export and restore conservatively.

    Session.components exposes mutable destinations even on an equal-length
    restore. Invalidate before handing those buffers out. Graph replays retain
    the original addresses. Only the exclusive local sparse driver below uses
    the private incremental view.
    """

    def __init__(self, storage, ranks):
        self._storage = storage
        self.ranks = ranks

    def __iter__(self):
        return iter(self._storage)

    def __len__(self):
        return len(self._storage)

    def __getitem__(self, layer):
        if layer in self.ranks:
            self.ranks[layer].truncate(0)
        return self._storage[layer]


class Sparse:
    """Keep one derived copy per physical layer across the four graph widths."""

    def __init__(self, block, cache, rank):
        self.block = copy(block)
        self.block.ops = rank
        self.cache = cache
        self.rank = rank
        self.layer = block.layer

    def sparse(self, x, runtime, *, cache_only=False):
        if runtime.cache is not self.cache:
            raise ValueError("foreign index workspace")
        pos = runtime.position
        # Includes draft cache-only writes, rollback and returning from short graphs.
        self.rank.truncate(pos)
        if pos < START - 4:
            self.rank.truncate(0)
        local = SimpleNamespace(
            cache=self.cache._storage, active=runtime.active, position=pos
        )
        return self.block.sparse(x, local, cache_only=cache_only)


def bank(runtime, blocks):
    ranks = {}
    for block in blocks:
        reserve()
        ranks[block.layer] = Ranking(block.ops, runtime.cache[block.layer][1])
    return Canonical(runtime.cache, ranks)


@torch.inference_mode()
def install_windows(draft):
    model = draft.target
    if model.capacity < START or torch.get_float32_matmul_precision() != "highest":
        raise ValueError(
            "expanded index requires long capacity and highest FP32 precision"
        )
    blocks = [b for b in model.blocks if b.kind == "*"]
    if len(blocks) != 8 or draft.block.layer != -1:
        raise ValueError("unexpected index layers")
    install_long(draft)
    target = bank(model, blocks)
    proposal = bank(draft, [draft.block])
    wrapped = {b.layer: Sparse(b, target, target.ranks[b.layer]) for b in blocks}
    draft_block = copy(draft.block)
    draft_block.sparse = Sparse(draft.block, proposal, proposal.ranks[-1]).sparse
    graphs = [model.decoder, model.verifier, *model.verifiers.values()]
    lists = [[wrapped[b.layer] for b in g.packed.sparse] for g in graphs]
    reserve()
    model.cache = target
    draft.cache = proposal
    draft.block = draft_block
    for graph, layers in zip(graphs, lists, strict=True):
        graph.packed.sparse = layers
