"""Deterministic checks for single-window speculative streaming."""

from types import SimpleNamespace

import pytest
import torch

from nano_device import Pipeline, Session, accepted
from test_continuation import Drafter, Target


@pytest.mark.parametrize(
    "ids,predictions,keep",
    [
        ([8, 7, 6, 5], [7, 6, 5, 4], 4),
        ([8, 7, 6, 5], [7, 6, 9, 4], 3),
        ([8, 7, 6, 5], [7, 3, 5, 4], 2),
        ([8, 7, 6, 5], [6, 6, 5, 4], 1),
        ([8, 2, 6, 5], [2, 6, 5, 4], 2),
        ([8, 2, 6, 5], [7, 6, 5, 4], 1),
    ],
)
def test_prefix(ids, predictions, keep):
    assert accepted(ids, predictions) == keep


class Fake(Pipeline):
    def propose(self, draft, pending, hidden, width):
        ids = [pending]
        for _ in range(width):
            proposal, hidden = draft.predict(ids[-1:], hidden)
            ids.append(proposal)
        return torch.tensor(ids)

    def repair(self, draft, emitted, hidden):
        draft.predict(emitted[1:], hidden, cache_only=True)


def fixture():
    model = Target()
    model.math = "exact"
    model.visual = model.trace = None
    draft = Drafter(model)
    draft.trace = None
    draft.accelerator = SimpleNamespace(tokens=torch.zeros(4, dtype=torch.long))
    draft.pipeline = Fake(draft)

    def rollback(keep):
        for dest, original in zip(model.cache[0], draft.slots[0], strict=True):
            dest.copy_(original[keep - 1])

    graph = SimpleNamespace(
        slots=draft.slots, step=lambda m, ids: m.forward([int(i) for i in ids])
    )
    model.verifier = graph
    model.short_graphs = {(i, 128): graph for i in (2, 3, 4)}
    model.rollbacks = {
        k: SimpleNamespace(replay=lambda k=k: rollback(k)) for k in (1, 2, 3)
    }
    return Session(model, draft, "c" * 64)


def stream(s, n):
    result = []
    while len(result) < n:
        result.extend(s.generate(n - len(result), one_window=True, defer=True))
        if result[-1] == 2:
            break
    return result


def test_stream_abort_restore_and_feed():
    s = fixture()
    baseline = fixture()
    baseline.draft.pipeline = None
    ids = [11, 4, 61]
    prior = s.feed(ids)
    baseline.feed(ids)
    for item in [s, baseline]:
        item.feed([17], defer=True)
    expected = stream(baseline, 21)
    assert stream(s, 21) == expected and s.draft.pipeline.windows > 0
    s.abort()
    for _ in range(2):
        s.restore(prior, ids)
        s.feed([17], defer=True)
        assert stream(s, 21) == expected
        assert torch.equal(s.logits, baseline.logits)
    s.feed([5], defer=True)
    baseline.feed([5], defer=True)
    assert stream(s, 15) == stream(baseline, 15)
    assert s.publish().dumps() == baseline.publish().dumps()


def test_failure_does_not_publish_rows():
    s = fixture()
    prior = s.feed([17, 23, 34])
    s.feed([43], defer=True)
    s.model.fail = True
    with pytest.raises(RuntimeError, match="injected"):
        stream(s, 9)
    assert s.model.staging is None and s.publish() is prior
    assert s.model.position == 3 and s.draft.position == 2


@pytest.mark.parametrize("flag,graph", [("0", "1"), ("1", None), ("", "1")])
def test_requires_graph(monkeypatch, flag, graph):
    from profile_nano import math_mode

    for k, v in {
        "MATH": "exact",
        "DRAFT_HEAD": "int8-64k",
        "OUTPUT_LAYOUT": "lookup12-index",
        "DRAFT_GRAPH": graph,
        "DRAFT_SCALES": "/model",
        "DEVICE_WINDOW": flag,
    }.items():
        if v is None:
            monkeypatch.delenv("PCC_NANO_" + k, raising=False)
        else:
            monkeypatch.setenv("PCC_NANO_" + k, v)
    with pytest.raises(ValueError, match="DEVICE_WINDOW"):
        math_mode("strata-humming")


@torch.inference_mode()
def test_eos_and_rejection_count():
    s = fixture()
    s.feed([11, 4], defer=True)
    s._frontier.fill_(-1)
    s._frontier[2] = 0
    assert stream(s, 9) == [2]
    assert s.draft.pipeline.windows == 0 and s.last_target_rows == 1
    assert s.draft.position == s.model.position - 1


def test_no_device_window_when_tracing_or_unbuffered():
    s = fixture()
    s.feed([11, 4], defer=True)
    s.model.trace = {}
    s.generate(5, one_window=True, defer=True)
    s.model.trace = None
    s.generate(5, one_window=True, defer=False)
    assert s.draft.pipeline.windows == 0


@torch.inference_mode()
@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_forced_rollback_with_graph_staging(depth):
    s = fixture()
    model, draft = s.model, s.draft
    ids = [11, 4, 61]
    s.feed(ids, defer=True)
    ref = fixture()
    ref.feed(ids, defer=True)
    path = []
    for _ in range(depth):
        next_id = ref.logits.argmax().item()
        assert next_id != 2
        path.append(next_id)
        ref.feed([next_id], defer=True)
    trial = [*path, (ref.logits.argmax().item() + 1) % 256, 0, 0][:4]
    out, prediction, frontier = draft.pipeline.verify(model, draft, torch.tensor(trial))
    assert out == path and prediction == ref.logits.argmax().item()
    assert torch.equal(frontier, ref.logits)
    assert model.position == ref.model.position and model.staging is None
    assert torch.equal(model.hidden[-1], ref.model.hidden[-1])
    for a, b in zip(model.cache[0], ref.model.cache[0], strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("confidence,expected", [(0.99, 3), (0.6, 2), (0.51, 1)])
def test_confidence_controls_only_proposal_count(confidence, expected):
    def replay():
        pass

    step = SimpleNamespace(replay=replay)
    x = torch.zeros(4, 4)
    graph = SimpleNamespace(
        tokens=torch.zeros(4, dtype=torch.long),
        pre=step,
        post=step,
        parts=(None, None, x),
        output=(x[:1], torch.tensor(7)),
        hidden=x.clone(),
        attention=x.clone(),
    )
    draft = SimpleNamespace(
        position=7,
        accelerator=graph,
        block=SimpleNamespace(sparse=lambda x, runtime: x),
    )
    p = Pipeline(draft, torch.tensor([confidence, 1 - confidence]).log())
    p.cutoff = (0.55, 0.55)
    trial = p.propose(draft, 6, torch.zeros(1, 4), 3)
    assert trial.tolist() == [6] + [7] * expected
    assert draft.position == 7 + expected
    assert accepted(trial.tolist(), [9] * len(trial)) == 1


def test_immediate_stream_after_restore_uses_current_frontier():
    s = fixture()
    baseline = fixture()
    baseline.draft.pipeline = None
    ids = [14, 11, 4]
    original = s.feed(ids)
    baseline.feed(ids)
    expected = stream(baseline, 18)
    stream(s, 11)
    s.restore(original, ids)
    previous = s.draft.pipeline.windows
    start = s.generate(18, one_window=True, defer=True)
    assert s.draft.pipeline.windows == previous + 1
    assert start + stream(s, 18 - len(start)) == expected
    assert torch.equal(s.logits, baseline.logits)
