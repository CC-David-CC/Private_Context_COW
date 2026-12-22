from types import SimpleNamespace

import pytest
import torch

import nano_index as index


class Ops:
    @staticmethod
    def unpack_index(x):
        return x[:, :128].float()

    @staticmethod
    def select_prefix(x):
        return x

    def rank_index(self, q, w, p, active, show):
        answer = ((q @ self.unpack_index(p).T).relu_() * w[..., None]).sum(1)
        return answer if show else answer[:active]


def setup(monkeypatch):
    monkeypatch.setattr(index, "START", 8)
    packed = torch.arange(25 * 132, dtype=torch.uint8).view(25, 132)
    r = index.Ranking(Ops(), packed)
    return packed, r


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_rollback_and_fresh_owner(monkeypatch, width):
    p, r = setup(monkeypatch)
    view = index.Canonical({1: (None, p)}, {1: r})
    q, w = torch.ones(4, 4, 128), torch.ones(4, 4)

    def compare(n, live):
        args = q, w, p[:n], live, False
        assert torch.equal(r.rank_index(*args), r.ops.rank_index(*args))

    compare(7, 1)
    assert r.calls == 0
    compare(12, 4)
    assert r.refilled == 12
    p[9 : 9 + width].zero_()
    compare(9 + width, width)
    assert r.valid == 9 + width and r.refilled == 12 + width
    # Restoring a different branch at the same length must invalidate the prefix.
    view[1][1][:5].fill_(33)
    assert r.valid == 0
    compare(9 + width, width)
    r.enabled = False
    compare(12, 2)
    assert r.calls == 3
    with pytest.raises(ValueError):
        r.rank_index(q, w, p.clone(), 1, False)


def test_draft_known_token_overwrite(monkeypatch):
    p, r = setup(monkeypatch)

    class Block:
        layer = -1

        def sparse(self, x, runtime, cache_only=False):
            assert cache_only
            pos = runtime.position
            runtime.cache[-1][1][pos : pos + runtime.active].copy_(x)

    cache = index.Canonical({-1: (None, p)}, {-1: r})
    b = index.Sparse(Block(), cache, r)
    q, w = torch.ones(4, 4, 128), torch.ones(4, 4)
    r.rank_index(q, w, p[:14], 1, False)
    runtime = SimpleNamespace(active=2, position=10, cache=cache)
    b.sparse(torch.zeros_like(p[:2]), runtime, cache_only=True)
    assert r.valid == 10
    args = q, w, p[:13], 1, False
    assert torch.equal(r.rank_index(*args), r.ops.rank_index(*args))
    assert r.refilled == 17
    runtime.cache = {}
    with pytest.raises(ValueError, match="foreign"):
        b.sparse(None, runtime)


def test_same_length_branch_restore_and_abort(monkeypatch):
    from continuation import Session
    from test_continuation import Drafter, Target

    monkeypatch.setattr(index, "START", 8)
    model = Target()
    draft = Drafter(model)
    banks = []
    for runtime, key in ((model, 5), (draft, -1)):
        packed = torch.zeros((140, 132), dtype=torch.uint8)
        runtime.cache[key] = runtime.cache[key][0], packed
        rank = index.Ranking(Ops(), packed)
        runtime.cache = index.Canonical(runtime.cache, {key: rank})
        banks.append((rank, packed))
    profile = "a" * 64
    session = Session(model, draft, profile)
    session.feed([1] * 13, defer=True)
    for _, p in banks:
        p[:12].fill_(3)
    first = session.publish()
    original = first.dumps()
    session = Session(model, draft, profile)
    session.feed([2] * 13, defer=True)
    for _, p in banks:
        p[:12].fill_(42)
    second = session.publish()
    q, w = torch.ones(4, 4, 128), torch.ones(4, 4)

    def verify(expected):
        for rank, p in banks:
            assert rank.valid == 0
            out = rank.rank_index(q, w, p[:12], 1, False)
            assert (out == expected * 4 * 128).all()

    verify(42)
    session.restore(first, [1] * 13)
    verify(3)
    session.restore(second, [2] * 13)
    verify(42)
    session.feed([7], defer=True)
    session.abort()
    verify(42)
    assert first.dumps() == original
