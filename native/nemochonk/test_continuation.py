"""CPU storage tests. The transition is a test double, never inference evidence."""

from types import SimpleNamespace

import pytest
import torch

from continuation import Image, Session, storage_bytes


class Target:
    def __init__(self):
        self.blocks = [
            SimpleNamespace(layer=0, kind="M"),
            SimpleNamespace(layer=5, kind="*"),
        ]
        self.cache = {
            0: (torch.zeros(3, 6, dtype=torch.bfloat16), torch.zeros(2, 3, 4)),
            5: (
                torch.zeros(140, 12, dtype=torch.uint8),
                torch.zeros(140, 4, dtype=torch.uint8),
            ),
        }
        self.capacity = 140
        self.embed = torch.zeros(256, 4, dtype=torch.bfloat16)
        self.out = self.embed
        self.staging = None
        self.fail = False
        self.calls = 0
        self.reset()

    def reset(self):
        self.position = 0
        self.hidden = None
        for t in self.cache[0]:
            t.zero_()

    def forward(self, ids, *, need_logits=True):
        self.calls += 1
        hidden = []
        logits = []
        for j, i in enumerate(ids):
            pos = self.position
            h, s = self.cache[0]
            s.add_(float(h.sum()) + i)
            h.copy_(h.roll(-1, 0))
            h[-1].fill_(i)
            if self.staging is not None:
                self.staging[0][0][j].copy_(h)
                self.staging[0][1][j].copy_(s)
            kv, index = self.cache[5]
            kv[pos].fill_(i)
            index[pos].fill_(pos)
            self.position += 1
            if self.fail:
                raise RuntimeError("injected")
            v = int(kv[: pos + 1].sum() + index[: pos + 1].sum() + s.sum()) % 251
            hidden.append(self.embed.new_full((4,), v))
            logits.append(-(torch.arange(256).float() - v).abs())
        self.hidden = torch.stack(hidden)
        return torch.stack(logits) if need_logits else None


class Drafter:
    def __init__(self, target):
        self.target = target
        self.slots = {0: tuple(t.new_empty(4, *t.shape) for t in target.cache[0])}
        self.position = 0
        self.cache = {
            -1: (target.embed.new_zeros(140, 8), torch.zeros(140, 4, dtype=torch.uint8))
        }

    def predict(self, ids, hidden, *, cache_only=False):
        assert len(ids) == len(hidden)
        for i, previous in zip(ids, hidden):
            kv, idx = self.cache[-1]
            kv[self.position].copy_(previous.repeat(2))
            idx[self.position].fill_(i)
            self.position += 1
        return 7, hidden[-1:]


def session(draft=True, profile="a" * 64):
    model = Target()
    return Session(model, Drafter(model) if draft else None, profile)


@pytest.mark.parametrize("n", [1, 63, 64, 65, 129])
@pytest.mark.parametrize("draft", [False, True])
def test_roundtrip_and_siblings(n, draft):
    s = session(draft)
    prefix = list(range(n))
    parent = s.feed(prefix)
    saved = parent.dumps()
    fork = parent.fork()
    assert storage_bytes(parent, fork)["private"] == 0
    left = s.feed([81, 7])
    actual = s.logits.clone()
    s.restore(fork, prefix)
    right = s.feed([26, 8])
    assert not torch.equal(s.logits, actual)
    assert saved == parent.dumps()
    assert storage_bytes(left, right)["shared"] == (
        (n // 64) * 64 * 16 + (((n - 1) // 64) * 64 * 20 if draft else 0)
    )
    fresh = session(draft)
    fresh.restore(Image.loads(saved, fresh, prefix), prefix)
    assert fresh.model.calls == 0
    assert torch.equal(fresh.logits, parent.logits)
    resumed = fresh.feed([81, 7])
    assert torch.equal(fresh.logits, actual)
    assert resumed.dumps() == left.dumps()
    control = session(draft)
    assert control.feed(prefix + [81, 7]).dumps() == resumed.dumps()


def test_reject_corrupt_or_unrelated_state():
    s = session()
    prefix = [21, 22, 23]
    checkpoint = s.feed(prefix)
    raw = checkpoint.dumps()
    for data in [
        raw[:-1],
        raw + b"x",
        bytes([raw[0] ^ 1]) + raw[1:],
        raw[:-1] + bytes([raw[-1] ^ 1]),
    ]:
        with pytest.raises(ValueError):
            Image.loads(data, s, prefix)
    for other, history in [
        (session(False), prefix),
        (session(profile="b" * 64), prefix),
        (s, [21, 22, 24]),
        (s, prefix[:-1]),
    ]:
        with pytest.raises(ValueError):
            other.restore(checkpoint, history)
        with pytest.raises(ValueError):
            Image.loads(raw, other, history)
    assert s.current.dumps() == raw


def test_failed_append_is_not_published():
    s = session()
    p = s.feed([1, 5])
    raw = p.dumps()
    s.model.fail = True
    with pytest.raises(RuntimeError):
        s.feed([7])
    s.model.fail = False
    assert s.current.dumps() == raw
    assert s.feed([9]).dumps() == session().feed([1, 5, 9]).dumps()


def test_external_edits_do_not_change_snapshot():
    s = session()
    p = s.feed([7, 8, 9])
    raw = p.dumps()
    s.logits.zero_()
    p.logits.zero_()
    assert p.dumps() == raw
    for ids in ([], [-1], [True], [256], [0] * 138):
        with pytest.raises(ValueError):
            s.feed(ids)


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("cut", [1, 3, 4, 7])
def test_generation_split_and_cold_reload(draft, cut):
    prefix = [41, 82, 13]
    s = session(draft)
    initial = s.feed(prefix)
    expected = s.generate(17)
    end = s.current.dumps()
    s.restore(initial, prefix)
    a = s.generate(cut)
    fork = s.current.dumps()
    other = session(draft)
    history = prefix + a
    other.restore(Image.loads(fork, other, history), history)
    assert a + other.generate(17 - cut) == expected
    assert end == other.current.dumps()
    assert other.model.position == len(prefix) + len(expected)
    if draft:
        assert other.draft.position == other.model.position - 1
    oracle = session(False)
    oracle.feed(prefix + expected)
    assert torch.equal(oracle.logits, other.logits)


def test_eos_is_consumed():
    s = session()
    # A sum of 36*i modulo 251 is the first fixture logit maximum.
    i = (2 * pow(36, -1, 251)) % 251
    s.feed([i])
    assert s.generate(3) == [2]
    assert s.current.dumps() == session().feed([i, 2]).dumps()


@pytest.mark.parametrize("accept", [0, 1, 2, 3])
def test_controlled_acceptance(accept):
    from continuation import verify_window

    s = session()
    p = s.feed([3, 5])
    oracle = session(False)
    oracle.feed([3, 5])
    tokens = oracle.generate(4)
    assert len(tokens) == 4
    trial = tokens.copy()
    if accept != 3:
        trial[accept + 1] = (trial[accept + 1] + 1) % 256
    keep, predicted, frontier = verify_window(s.model, s.draft.slots, trial)
    assert keep == accept + 1
    s.restore(p, [3, 5])
    expected = s.feed(tokens[:keep])
    assert torch.equal(frontier, expected.logits)
    assert predicted[keep - 1] == expected.logits.argmax().item()


@pytest.mark.parametrize("draft", [False, True])
def test_abort_generation(draft):
    s = session(draft)
    prior = s.feed([1, 5])
    s.model.fail = True
    with pytest.raises(RuntimeError):
        s.generate(8)
    assert s.model.staging is None and s.current is prior
    s.model.fail = False
    control = session(draft)
    control.feed([1, 5])
    assert s.generate(8) == control.generate(8)
    assert s.current.dumps() == control.current.dumps()


def test_immutable_file_and_restart(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    s = session()
    image = s.feed([7, 3, 9])
    path = tmp_path / "image"
    image.save(path)
    assert path.read_bytes() == image.dumps()
    with pytest.raises(FileExistsError):
        s.feed([3]).save(path)
    assert path.read_bytes() == image.dumps()
    expected = s.generate(9)
    cmd = """import sys
from test_continuation import session, Image
s=session()
prefix=[7,3,9]
s.restore(Image.load(sys.argv[1],s,prefix),prefix)
assert s.model.calls==0
s.feed([3])
print(s.generate(9))"""
    result = subprocess.check_output(
        [sys.executable, "-c", cmd, str(path)],
        cwd=Path(__file__).parent,
        env=dict(os.environ),
        text=True,
    )
    assert result.strip() == str(expected)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        Image.load(path, s, [7, 3, 9])


def test_failed_save_leaves_no_artifact(tmp_path, monkeypatch):
    import os

    def fail(fd):
        raise OSError("no space")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError):
        session().feed([1]).save(tmp_path / "bad")
    assert not list(tmp_path.iterdir())


def test_skip_unused_prefill_outputs(monkeypatch):
    s = session(True)
    forwards = []
    drafts = []
    forward = s.model.forward
    predict = s.draft.predict

    def record_forward(ids, *, need_logits=True):
        forwards.append((len(ids), need_logits))
        return forward(ids, need_logits=need_logits)

    def record_predict(ids, hidden, *, cache_only=False):
        drafts.append((len(ids), cache_only))
        return predict(ids, hidden, cache_only=cache_only)

    monkeypatch.setattr(s.model, "forward", record_forward)
    monkeypatch.setattr(s.draft, "predict", record_predict)
    s.feed(list(range(10)))
    assert forwards == [(4, False), (4, False), (2, True)]
    assert drafts == [(3, True), (4, True), (2, True)]
    assert s.model.position == 10 and s.draft.position == 9


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("suffix", [1, 2, 3, 4])
def test_wide_prefill_frontier_and_draft_alignment(monkeypatch, draft, suffix):
    narrow = session(draft)
    wide = session(draft)
    wide.model.prefill_width = 128
    forward = wide.model.forward
    calls = []

    def record(ids, *, need_logits=True, frontier_only=False):
        calls.append((len(ids), need_logits, frontier_only))
        output = forward(ids, need_logits=need_logits)
        return output[-1:] if need_logits and frontier_only else output

    monkeypatch.setattr(wide.model, "forward", record)
    tokens = list(range(128 + suffix))
    expected = narrow.feed(tokens)
    wide.feed(tokens, defer=True)
    assert calls == [(128, False, True), (suffix, True, True)]
    assert wide.publish().dumps() == expected.dumps()
    assert wide.generate(4) == narrow.generate(4)
    assert wide.current.dumps() == narrow.current.dumps()


@pytest.mark.parametrize("length", [1, 2, 3, 4, 9])
@pytest.mark.parametrize("accepted", [False, True])
def test_accepted_tokens_only_update_draft_cache(length, accepted):
    def trace(compact):
        s = session(True)
        s.model.cache_accepted = compact
        calls = []
        predict = s.draft.predict
        forward = s.model.forward

        def logits(ids, *, need_logits=True):
            rows = forward(ids, need_logits=need_logits)
            if need_logits:
                rows[:, 7 if accepted else 9] = 1000
            return rows

        def step(ids, hidden, *, cache_only=False):
            calls.append((len(ids), cache_only))
            answer = predict(ids, hidden, cache_only=cache_only)
            return None if cache_only else answer

        s.model.forward = logits
        s.draft.predict = step
        prefix = [17, 23, 41]
        s.feed(prefix)
        calls.clear()
        ids = s.generate(length)
        saved = s.current.dumps()
        actual = calls.copy()
        future = s.generate(4)
        s.restore(Image.loads(saved, s, prefix + ids), prefix + ids)
        assert s.generate(4) == future
        return ids, saved, actual

    old_ids, old_image, old = trace(False)
    ids, image, calls = trace(True)
    assert (ids, image) == (old_ids, old_image)
    assert [n for n, _ in old] == [n for n, _ in calls]
    assert not any(skip for _, skip in old)
    if length == 1:
        assert calls == [(1, True)]
    elif accepted:
        assert calls[0] == (1, False)
        assert (min(3, length - 1), True) in calls
    else:
        assert calls[-1] == (1, True)
        assert all(not skip for _, skip in calls[:-1])
