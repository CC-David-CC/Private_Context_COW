"""Keep proposed IDs on the GPU and let the target verify the entire window."""

from copy import copy
from types import SimpleNamespace

import torch

from continuation import Session as BaseSession

CUTOFF = (0.55, 0.55)


class ScoredHead:
    """Pin the shortlist outputs produced by each replay of the post graph."""

    def __init__(self, head):
        self.head = head

    def __call__(self, hidden):
        self.scores = self.head(hidden)
        return self.scores


def install_scored(draft):
    """Build the same INT8 shortlist with its scores available to the depth policy."""
    from nano_draft8 import install
    from nano_shortlist import ROWS, prefix
    from nano_speed import DraftGraphs, reserve

    install(draft)
    view = copy(draft)
    head = ScoredHead(prefix(draft.proposal_head, ROWS))
    view.target = SimpleNamespace(embed=draft.target.embed, fast_head=head)
    draft.accelerator = DraftGraphs(view)
    reserve()
    return head.scores


def accepted(trial, predictions):
    """The first row is authoritative. A proposed EOS can itself be rejected."""
    keep = 1
    while (
        keep < len(trial)
        and trial[keep - 1] != 2
        and trial[keep] == predictions[keep - 1]
    ):
        keep += 1
    return keep


class Pipeline:
    """Exclusive workspace. Never export tentative IDs or a pointer to graph output."""

    def __init__(self, draft, scores=None):
        self.ids = draft.accelerator.tokens.new_empty(4)
        self.scores = scores
        self.cutoff = CUTOFF if scores is not None else None
        self.windows = 0
        self.repair_graph = True
        self.repairs = 0
        self.reuse = True

    def repair(self, draft, emitted, hidden):
        if not self.repair_graph:
            draft.predict(emitted[1:], hidden, cache_only=True)
            return
        # The pre-graph and the projection graph already process four rows.
        # Pair the accepted IDs with their true target predecessors. Discard
        # padding and write just the first n new KV and index rows.
        n = len(hidden)
        start = draft.position
        end = start + n
        graph = draft.accelerator
        graph.tokens[:n].copy_(self.ids[1 : n + 1])
        graph.hidden[:n].copy_(hidden)
        graph.pre.replay()
        graph.project.before.replay()
        outputs = graph.project.input_projections
        draft.cache.ranks[-1].truncate(start)
        kv, index = draft.cache._storage[-1]
        kv[start:end].copy_(
            torch.cat((outputs["attention.wk"][:n], outputs["attention.wv"][:n]), -1)
        )
        w = draft.block.w
        draft.block.ops.write_index(
            outputs["attention.indexer.wk"][:n],
            w["attention.indexer.k_norm.weight"],
            w["attention.indexer.k_norm.bias"],
            index[start:end],
        )
        draft.active = n
        draft.position = end
        self.repairs += 1

    def propose(self, draft, pending, hidden, width):
        graph = draft.accelerator
        draft.active = 1
        self.ids[0].fill_(pending)
        confidence = 1.0
        for i in range(width):
            graph.tokens[0].copy_(self.ids[i])
            graph.hidden[:1].copy_(hidden)
            graph.pre.replay()
            graph.attention.copy_(draft.block.sparse(graph.parts[2], draft))
            graph.post.replay()
            draft.position += 1
            hidden, proposal = graph.output
            self.ids[i + 1].copy_(proposal)
            if self.cutoff is not None and i + 1 < width:
                # The product is a scheduling hint only. Reading a scalar
                # before extending a draft is cheaper than a wasted draft step.
                confidence *= self.scores.softmax(-1).amax().item()
                if confidence < self.cutoff[i]:
                    break
        return self.ids[: i + 2]

    def verify(self, model, draft, trial):
        n = len(trial)
        end = model.position + n
        if end <= 2048:
            width = max(128, 1 << (end - 1).bit_length())
            graph = model.short_graphs[n, width]
        else:
            graph = model.verifier if n == 4 else model.verifiers[n]
        if graph.slots is not draft.slots or model.staging is not None:
            raise ValueError("incorrect verification workspace")
        model.active = n
        model.staging = draft.slots
        try:
            logits = graph.step(model, trial.unbind())
        finally:
            model.staging = None
        # A single device-to-host read across all proposal and target rows.
        pair = torch.cat((trial, logits.argmax(-1))).tolist()
        ids, predictions = pair[:n], pair[n:]
        keep = accepted(ids, predictions)
        if keep < n:
            model.rollbacks[keep].replay()
            model.position = end - n + keep
            model.hidden = model.hidden[:keep]
        self.windows += 1
        return ids[:keep], predictions[keep - 1], logits[keep - 1]


class Session(BaseSession):
    """Use the fast path only for PCC's deferred streaming text windows."""

    # A hint is valid only for the same private logits tensor. Feed, restore,
    # publication and abort replace or clear the frontier.
    _predicted_row = None

    @torch.inference_mode()
    def generate(self, limit, *, one_window=False, defer=False):
        pipe = getattr(self.draft, "pipeline", None)
        model, draft = self.model, self.draft
        if (
            pipe is None
            or not one_window
            or not defer
            or not self._adaptive
            or self.constraint is not None
            or model.visual is not None
            or model.trace is not None
            or draft.trace is not None
            or type(limit) is not int
            or limit < 2
            or (self.current is None and not self._pending)
            or len(self._ids) + len(self._pending) + limit > model.capacity
        ):
            return super().generate(limit, one_window=one_window, defer=defer)
        frontier = self._frontier if self._pending else self.current._parts["logits"]
        pending = (
            self._predicted_id
            if pipe.reuse and frontier is self._predicted_row
            else frontier.argmax().item()
        )
        if pending == 2:
            return super().generate(limit, one_window=True, defer=True)
        width = min(self._depth if pipe.cutoff is None else 3, limit - 1)
        base = model.position
        try:
            if (
                base != len(self._ids) + len(self._pending)
                or draft.position != base - 1
                or not 1 <= width <= 3
            ):
                raise ValueError("misaligned device window")
            trial = pipe.propose(draft, pending, model.hidden[-1:], width)
            emitted, prediction, logits = pipe.verify(model, draft, trial)
            keep = len(emitted)
            self._depth = (
                min(3, self._depth + 1)
                if keep > self._depth
                else max(1, self._depth - 1)
            )
            # Discard every tentative draft row after the known first input.
            # Rewrite accepted rows with target hidden states before further use.
            draft.position = base
            if keep > 1:
                pipe.repair(draft, emitted, model.hidden[: keep - 1])
            self._pending.extend(emitted)
            self._frontier = self._predicted_row = logits
            self._predicted_id = prediction
            self.last_target_rows = len(trial)
            return emitted
        except Exception:
            self.abort()
            raise
