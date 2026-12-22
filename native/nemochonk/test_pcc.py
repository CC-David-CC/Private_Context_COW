"""BranchingModel storage tests using the deterministic CPU test transition."""

import sys
from pathlib import Path

import pytest

from test_continuation import session

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experimental/branching_context/src")
)
from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError, InvalidOperation

from pcc_backend import Backend, server_execution


def test_branching(tmp_path):
    s = session()
    profile = {
        "model_contract_id": "c" * 64,
        "execution_profile_id": s.profile,
        "model_weights_sha256": "d" * 64,
        "execution": {"capacity": 140},
    }
    backend = Backend(s.model, s.draft, profile, tuple(bytes([i]) for i in range(256)))
    api = BranchingModel(tmp_path, backend, profile)
    prefix = api.create([1, 6, 7])
    left = api.feed(prefix, [3, 9])
    right = api.feed(prefix, [21, 25])
    assert api.history(left) == (1, 6, 7, 3, 9)
    assert api.history(right) == (1, 6, 7, 21, 25)
    assert api.next_logits(left) != api.next_logits(right)
    api.checkpoint(left)
    before = api.next_logits(left)
    calls = s.model.calls
    api.cache.clear()
    assert api.next_logits(left) == before
    assert s.model.calls == calls
    with backend.lease() as lease:
        with pytest.raises(IntegrityError):
            backend.restore(
                lease, api.cache[left].blob, history=api.history(right), frontier=before
            )
        with pytest.raises(IntegrityError):
            backend.restore(
                lease,
                api.cache[left].blob,
                history=api.history(left),
                frontier=tuple(reversed(before)),
            )
        with pytest.raises(InvalidOperation), backend.lease():
            pass
    with pytest.raises(InvalidOperation):
        backend.position(lease)
    api.evict_all()
    assert api.next_logits(left) == before
    assert s.model.calls > calls


def test_controller_checkpoint_and_stream(tmp_path):
    s = session()
    profile = {
        "model_contract_id": "c" * 64,
        "execution_profile_id": s.profile,
        "model_weights_sha256": "d" * 64,
        "execution": {"capacity": 140},
    }
    backend = Backend(s.model, s.draft, profile, tuple(bytes([i]) for i in range(256)))
    api = BranchingModel(tmp_path, backend, profile)
    first = api.create([7, 8, 9])
    sid = api.start_generation(
        first, {"temperature": 0.9, "allowed": [17, 18, 19, 20]}, "sample-test"
    )
    mid = api.generate(sid, 3).snapshot_id
    api.checkpoint(mid)
    controller = api.controller(mid)
    assert controller["next_draw"] == 3
    uninterrupted = api.generate(mid, 4)
    assert api.controller(uninterrupted.snapshot_id)["next_draw"] == 7
    api.cache.clear()
    restored = list(api.stream(mid, 4))
    assert tuple(tok for _, tok in restored) == uninterrupted.accepted_tokens
    assert tuple(s for s, _ in restored) == uninterrupted.boundaries
    assert api.controller(mid) == controller


@pytest.mark.parametrize("mtp", [False, True])
def test_http(tmp_path, mtp):
    from qualify_http import check
    from server import service

    def worker(gpu):
        s = session()
        profile = {
            "backend": "nemochonk-sm120",
            "model_contract_id": "c" * 64,
            "execution_profile_id": s.profile,
            "model_weights_sha256": "d" * 64,
            "execution": {
                "capacity": 140,
                "GPU": [gpu],
                **server_execution(mtp),
                "embedding_width": 4,
                "eos_tokens": [2],
            },
        }
        backend = Backend(
            s.model,
            s.draft if mtp else None,
            profile,
            tuple(bytes([i]) for i in range(256)),
        )
        return BranchingModel(tmp_path, backend, profile)

    check(service, tmp_path, worker, [1, 6, 7])


@pytest.mark.parametrize("mtp", [False, True])
def test_resident_resume_and_cancel(tmp_path, mtp):
    from concurrent.futures import CancelledError

    s = session(mtp)
    profile = {
        "backend": "nemochonk-sm120",
        "model_contract_id": "c" * 64,
        "execution_profile_id": s.profile,
        "model_weights_sha256": "d" * 64,
        "execution": {"capacity": 140, "eos_tokens": [2], **server_execution(mtp)},
    }
    backend = Backend(s.model, s.draft, profile, tuple(bytes([i]) for i in range(256)))
    api = BranchingModel(tmp_path, backend, profile)
    root = api.create([1, 6, 7, 4, 8, 20])
    observed = []
    with pytest.raises(CancelledError):
        api.run_greedy_request(
            root,
            [12],
            16,
            stream="test",
            on_token=observed.append,
            cancelled=lambda: bool(observed),
        )
    assert len(observed) == 1
    full = api.run_greedy_request(root, [12], 16, stream="test")
    assert observed == full["tokens"][:1]
    prefix = api.run_greedy_request(root, [12], 5, stream="test")
    mid = prefix["snapshot"]
    api.checkpoint(mid)
    frontier = api.next_logits(full["snapshot"])
    api.cache.clear()
    before = backend.stats["consumed_tokens"]
    resumed = api.run_greedy_request(mid, [], 11, stream="test")
    assert backend.stats["consumed_tokens"] - before == 11
    assert prefix["tokens"] + resumed["tokens"] == full["tokens"]
    assert api.next_logits(resumed["snapshot"]) == frontier
    assert backend.stats["contexts_created"] == backend.stats["contexts_freed"]


@pytest.mark.parametrize("capacity", [0, -1, None, False, 4.5, 409601])
def test_reject_capacity_before_loading_weights(tmp_path, capacity):
    from pcc_backend import open_model

    with pytest.raises(InvalidOperation, match="capacity"):
        open_model(tmp_path, "triton", tmp_path, capacity=capacity)


def test_long_server_requires_tiled_profile(tmp_path):
    from pcc_backend import open_model

    with pytest.raises(InvalidOperation, match="tiled"):
        open_model(tmp_path, tmp_path / "lib.so", tmp_path, capacity=400000)


@pytest.mark.parametrize("draft", [False, True])
def test_graph_requires_sm120_before_loading(tmp_path, monkeypatch, draft):
    import torch

    from pcc_backend import open_model

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.raises(InvalidOperation, match="SM120"):
        open_model(tmp_path, "graph", tmp_path, draft=draft)


def test_verifier_requires_bound_rollback_buffers():
    from types import SimpleNamespace

    from nano_graph import DecodeGraphs

    verifier = DecodeGraphs.__new__(DecodeGraphs)
    verifier.width = 4
    verifier.slots = {}
    model = SimpleNamespace(staging={})
    with pytest.raises(ValueError, match="rollback"):
        verifier.step(model, [1, 2, 3, 4])
    model.staging = verifier.slots
    with pytest.raises(ValueError, match="window"):
        verifier.step(model, [1, 2, 3])


@pytest.mark.parametrize("mtp", [False, True])
def test_capture_on_request_end_only(monkeypatch, mtp):
    from continuation import Session

    s = session(mtp)
    profile = {"execution_profile_id": s.profile, "execution": {"capacity": 140}}
    backend = Backend(s.model, s.draft, profile, tuple(bytes([i]) for i in range(256)))
    calls = []
    original = Session._capture

    def capture(self, ids, logits):
        calls.append(len(ids))
        return original(self, ids, logits)

    monkeypatch.setattr(Session, "_capture", capture)
    prefix = [1, 6, 7, 4, 8, 20]
    with backend.lease() as lease:
        backend.consume(lease, prefix)
        root = backend.export(lease)
        assert calls == [len(prefix)]
        backend.consume(lease, [12])
        with backend.generate_request(lease, 16) as tokens:
            first = next(tokens)
        assert calls == [len(prefix)]
        assert backend.export(lease) is root
        assert lease.model.position == len(prefix)
        backend.consume(lease, [12])
        with backend.generate_request(lease, 16) as tokens:
            generated = list(tokens)
        assert generated[0] == first and len(generated) > 4
        assert calls == [len(prefix)]
        child = backend.export(lease)
        assert calls == [len(prefix), len(prefix) + 1 + len(generated)]
        assert child.fork() is child
        checkpoint = backend.serialize(lease, child)
        assert calls == [len(prefix), child.position]
    expected = session(mtp)
    expected.feed(prefix)
    expected.feed([12])
    assert expected.generate(16) == generated
    assert expected.current.dumps() == checkpoint


@pytest.mark.parametrize(
    ("library", "capacity"),
    [
        ("graph", 409601),
        ("strata", 1048577),
        ("wide", 1048577),
        ("strata-humming", 1048577),
    ],
)
def test_wide_capacity_limits(tmp_path, library, capacity):
    from pcc_backend import open_model

    with pytest.raises(InvalidOperation, match="capacity"):
        open_model(tmp_path, library, tmp_path, capacity=capacity)
