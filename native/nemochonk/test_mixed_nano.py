"""Canonical Nano history and checkpoint binding with CPU test transitions."""

import hashlib
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experimental/branching_context/src")
)
from context_time_travel.input_spans import InputHistory
from context_time_travel.store import IntegrityError, InvalidOperation
from context_time_travel.vision_embeddings import parse_sve
from context_time_travel.vision_execution import RESUME_CONTRACT

from mixed_nano import MixedBackend, MixedModel, validate
from pcc_backend import server_execution
from test_continuation import session


def fixture():
    payload = struct.pack("<5i", 0x31455653, 2, 2, 1, 3072) + bytes(3072 * 2 * 4)
    sha = hashlib.sha256(payload).hexdigest()
    item = parse_sve(payload, expected_sha256=sha, expected_width=3072)
    span = {
        "kind": "image",
        "original_sha256": "1" * 64,
        "normalized_sha256": "2" * 64,
        "encoder_profile_id": "3" * 64,
        "embedding_sha256": sha,
        "rows": 2,
        "width": 3072,
        "grid_height": 1,
        "grid_width": 2,
        "embedding_bytes": len(payload),
        "pad_token_id": 10,
    }
    return span, {sha: item}


@pytest.mark.parametrize("draft", [False, True])
def test_mixed_history_binding(tmp_path, draft):
    target = session(draft)
    profile = {
        "model_contract_id": "c" * 64,
        "execution_profile_id": target.profile,
        "model_weights_sha256": "d" * 64,
        "execution": dict(
            server_execution(draft),
            capacity=140,
            resume_contract=RESUME_CONTRACT,
            embedding_width=3072,
            eos_tokens=[2],
        ),
    }
    backend = MixedBackend(
        target.model, target.draft, profile, tuple(bytes([i]) for i in range(256))
    )
    api = MixedModel(tmp_path, backend, profile)
    root = api.create([1])
    api.checkpoint(root)
    api.cache.clear()
    span, embeddings = fixture()
    delta = [
        {"kind": "text", "tokens": [3]},
        span,
        {"kind": "text", "tokens": [13, 77, 4]},
    ]
    with api.materialize(root) as (lease, _):
        backend.consume_inputs(lease, delta, embeddings=embeddings)
        history = lease.history
        assert history.native_tokens == (1, 3, 10, 10, 13, 77, 4)
        schedule = api._completed_schedule(api.cache[root].execution_schedule, history)
        image = backend.export(lease)
        frontier = backend.logits(lease)
        blob = backend.serialize(lease, image)
    wrong = InputHistory(
        [
            {"kind": "text", "tokens": [1, 3]},
            dict(span, original_sha256="4" * 64),
            delta[-1],
        ]
    )
    with pytest.raises(ValueError):
        validate(schedule, wrong, 4, depth=3 if draft else 0)
    with backend.lease() as lease, pytest.raises(IntegrityError):
        backend.restore(lease, blob, history=wrong, frontier=frontier)
    with backend.lease() as lease:
        backend.restore(lease, blob, history=history, frontier=frontier)
        assert lease.history == history and lease.model.visual is None


def test_image_count_uses_whole_grids_and_validates_row_breaks():
    span, _ = fixture()

    def grid(height):
        return [
            s
            for n in range(height)
            for s in (span, {"kind": "text", "tokens": [12 if n + 1 < height else 13]})
        ]

    count = MixedBackend.input_image_count
    assert count(InputHistory(grid(55) * 8)) == 8
    assert count(InputHistory(grid(1) * 9)) == 9
    broken = grid(2)
    broken[2] = dict(span, original_sha256="8" * 64)
    for spans in (broken, grid(56), grid(2)[:-1], grid(2)[:2], grid(1) + [span, span]):
        with pytest.raises(InvalidOperation):
            count(InputHistory(spans))
