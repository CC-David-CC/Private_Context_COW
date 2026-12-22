"""Offline only. Isolate additional short draft and long target attention replays."""

from copy import copy
from unittest.mock import patch

import torch
import torch.nn.functional as F

import nano_draft_graphs
from nano_draft_graphs import Replays
from nano_speed import capture, reserve


class ShortAttention:
    """Capture the whole draft attention at fixed table widths with live positions."""

    def __init__(self, draft):
        b = draft.block
        self.x = draft.accelerator.parts[2]
        self.position = torch.zeros(1, dtype=torch.long, device=self.x.device)
        cache, index = draft.cache[-1]

        def run(table):
            k = b.linear(self.x, "attention.wk")
            v = b.linear(self.x, "attention.wv")
            cache.index_copy_(0, self.position, torch.cat((k, v), -1)[:1])
            keys = b.linear(self.x, "attention.indexer.wk")[:1]
            packed = torch.empty_like(index[:1])
            b.ops.write_index(
                keys,
                b.w["attention.indexer.k_norm.weight"],
                b.w["attention.indexer.k_norm.bias"],
                packed,
            )
            index.index_copy_(0, self.position, packed)
            q = b.linear(self.x, "attention.wq")[:1].view(1, 16, 256)
            ids = table.index_select(0, self.position)
            y = b.ops.attend(q, cache, ids)
            return b.linear(F.pad(y.flatten(1), (0, 0, 0, 3)), "attention.wo")

        self.graphs = {
            width: capture(lambda t=table: run(t))
            for width, table in draft.target.tables.items()
        }

    def sparse(self, x, runtime, *, cache_only=False):
        if (
            runtime.position >= 2048
            or cache_only
            or runtime.active != 1
            or x is not self.x
        ):
            return self.original(x, runtime, cache_only=cache_only)
        runtime.cache.ranks[-1].truncate(0)
        self.position.fill_(runtime.position)
        width = max(128, 1 << runtime.position.bit_length())
        graph, out = self.graphs[width]
        graph.replay()
        self.calls += 1
        return out


class LongAttention:
    """Reuse fixed projections for all verification widths. Ranking stays live."""

    def __init__(self, driver, projection):
        self.driver = copy(driver)
        self.driver.block = copy(driver.block)
        self.driver.block.linear = projection
        self.projection = projection

    def sparse(self, x, runtime):
        p = self.projection
        p.x.copy_(x)
        p.before.replay()
        return self.driver.sparse(p.x, runtime)


class Comparison:
    def __init__(self, draft, install):
        original = nano_draft_graphs.prepare

        def early(proposer):
            original(proposer)
            self.short = ShortAttention(proposer)
            self.projections = {
                b.layer: Replays(b, proposer.target.embed.new_zeros(4, 3072))
                for b in proposer.target.blocks
                if b.kind == "*"
            }
            reserve()

        with patch.object(nano_draft_graphs, "prepare", early):
            install(draft)
        self.short.calls = 0
        self.short.original = draft.block.sparse
        self.draft = draft
        m = draft.target
        self.variants = []
        for graph in (m.decoder, *m.verifiers.values(), m.verifier):
            old = graph.packed.sparse
            new = [LongAttention(b, self.projections[b.layer]) for b in old]
            self.variants.append((graph.packed, old, new))
        reserve()

    def select(self, arm):
        self.draft.block.sparse = (
            self.short.sparse if arm in ("short", "both") else self.short.original
        )
        for graph, old, new in self.variants:
            graph.sparse = new if arm in ("long", "both") else old

    def counts(self):
        return self.short.calls, sum(p.calls for p in self.projections.values())
