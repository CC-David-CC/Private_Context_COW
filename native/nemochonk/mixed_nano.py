"""PCC mixed history with absolute Nano positions and interleaved Tekken row breaks."""

import hashlib
import struct
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import torch
from context_time_travel.execution_receipt import (
    schedule_digest,
    validate_direct_schedule,
)
from context_time_travel.input_spans import InputHistory
from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError, InvalidOperation
from context_time_travel.vision_embeddings import parse_sve
from context_time_travel.vision_execution import RESUME_CONTRACT

from nano_vision import VisualPrefix
from pcc_backend import Backend, open_model
from profile_nano import digest

POSITION = "nano-absolute-cells-v1"


def binding(history):
    if not isinstance(history, InputHistory):
        raise TypeError("expected a mixed Nano history")
    # Every projected row cell and every Tekken separator consumes one absolute
    # position. The interval [0, length) fully determines those positions.
    return {
        "inputs_sha256": history.digest,
        "positions": POSITION,
        "consumed": len(history),
    }


def validate(schedule, history, width, *, depth):
    if not isinstance(schedule, (list, tuple)) or not isinstance(history, InputHistory):
        raise TypeError("missing Nano mixed execution history")
    plain = []
    for event in schedule:
        if not isinstance(event, dict):
            raise TypeError("invalid Nano event")
        item = dict(event)
        proof = item.pop("mixed", None)
        start = item.get("position")
        size = item.get("count")
        if (
            type(start) != int
            or type(size) != int
            or size <= 0
            or not 0 <= start < start + size <= len(history)
        ):
            raise ValueError("invalid Nano execution boundary")
        end = start + size
        prefix = history.prefix(end)
        if (
            not isinstance(proof, dict)
            or type(proof.get("consumed")) != int
            or proof != binding(prefix)
            or prefix.spans[-1]["kind"] != "text"
        ):
            raise ValueError("Nano image history or position mismatch")
        if item.get("operator") != "layer-prefill" and any(
            s["kind"] == "image" for s in history.segment(start, end).spans
        ):
            raise ValueError("decode cannot contain image embeddings")
        plain.append(item)
    validate_direct_schedule(
        plain,
        history.native_tokens,
        width,
        prefill="layer-prefill",
        speculative_depth=depth,
    )
    return schedule_digest(schedule)


class MixedModel(BranchingModel):
    def _schedule_contract(self):
        return 4, partial(
            validate, depth=self.profile["execution"]["speculative_depth"]
        )

    @staticmethod
    def _checkpoint_position_binding(history):
        return {
            "positions": POSITION,
            # Schema 4 calls this field rotary_cursor. Nano consumes one absolute cell per position.
            "rotary_cursor": len(history),
            "native_input_sha256": hashlib.sha256(
                b"nano-input-v1"
                + bytes.fromhex(history.digest)
                + np.asarray(history.native_tokens, dtype="<i4").tobytes()
            ).hexdigest(),
            "position_sha256": hashlib.sha256(
                POSITION.encode() + struct.pack("<Q", len(history))
            ).hexdigest(),
        }


class MixedBackend(Backend):
    @staticmethod
    def input_image_count(delta):
        """Count Tekken grids, rejecting broken or spliced row sequences."""
        count = height = 0
        previous = None
        spans = delta.spans
        for i, span in enumerate(spans):
            if span["kind"] == "text":
                continue
            grid = (
                span["original_sha256"],
                span["encoder_profile_id"],
                span["grid_width"],
            )
            if (
                span["grid_height"] != 1
                or span["grid_width"] > 55
                or span["pad_token_id"] != 10
                or (previous is not None and previous != grid)
            ):
                raise InvalidOperation("inconsistent Nano image row")
            height += 1
            if height > 55 or i + 1 >= len(spans) or spans[i + 1]["kind"] != "text":
                raise InvalidOperation("invalid Nano image height or separator")
            tail = spans[i + 1]["tokens"]
            if tail[0] == 13:
                count += 1
                height = 0
                previous = None
            elif (
                tail == [12] and i + 2 < len(spans) and spans[i + 2]["kind"] == "image"
            ):
                previous = grid
            else:
                raise InvalidOperation("missing Nano image end marker")
        return count

    def contract_fields(self):
        return dict(
            super().contract_fields(),
            positions=POSITION,
            input_kind="canonical-mixed-spans-v1",
        )

    @contextmanager
    def lease(self):
        with super().lease() as lease:
            lease.history = InputHistory([])
            yield lease

    def _bind(self, lease, history):
        lease.history = history
        # The resident/disk image must reject even a same-ID, different-pixel
        # history when checked independently of the outer PCC manifest.
        lease.profile = hashlib.sha256(
            bytes.fromhex(self.profile["execution_profile_id"] + history.digest)
        ).hexdigest()

    def restore(self, lease, blob, *, history, frontier):
        self._check(lease)
        self._bind(lease, history)
        return super().restore(
            lease, blob, history=history.native_tokens, frontier=frontier
        )

    def _record(self, lease, ids, operator, width):
        super()._record(lease, ids, operator, width)
        delta = getattr(lease, "delta", None)
        history = lease.history + (delta if delta is not None else tuple(ids))
        if len(history) != lease.model.position:
            raise IntegrityError("Nano mixed boundary drift")
        self._bind(lease, history)
        self.last_execution_receipt["mixed"] = binding(history)

    @torch.inference_mode()
    def consume_inputs(self, lease, spans, *, embeddings):
        self._check(lease)
        delta = InputHistory(spans)
        self.input_image_count(delta)  # validate complete row groups and separators
        if len(delta) > lease.model.capacity - lease.model.position:
            raise InvalidOperation("mixed input exceeds the remaining context")
        positions, rows = [], []
        start = lease.model.position
        pos = start
        for span in delta.spans:
            if span["kind"] == "text":
                if 10 in span["tokens"]:
                    raise InvalidOperation("unbound image placeholder")
                pos += len(span["tokens"])
                continue
            value = embeddings.get(span["embedding_sha256"])
            if value is None or span["pad_token_id"] != 10 or span["grid_height"] != 1:
                raise IntegrityError("invalid Nano visual row")
            item = parse_sve(
                value.payload,
                expected_sha256=span["embedding_sha256"],
                expected_width=3072,
                max_rows=55,
            )
            if (item.rows, item.grid_width, item.grid_height, item.nbytes) != (
                span["rows"],
                span["grid_width"],
                1,
                span["embedding_bytes"],
            ):
                raise IntegrityError("Nano visual geometry mismatch")
            array = np.frombuffer(item.data, dtype="<f4").reshape(-1, 3072).copy()
            rows.append(torch.from_numpy(array))
            positions.extend(range(pos, pos + item.rows))
            pos += item.rows
        if rows:
            features = torch.cat(rows).to(lease.model.embed)
            lease.model.visual = VisualPrefix(
                delta.native_tokens, positions, features, bytes.fromhex(delta.digest)
            )
        lease.delta = delta
        try:
            self.consume(lease, delta.native_tokens)
        finally:
            lease.model.visual = None
            lease.delta = None


def mixed_model(args):
    base = open_model(
        args.root,
        args.library,
        args.store,
        draft=args.mtp,
        serving=True,
        capacity=args.capacity,
    ).backend
    profile = dict(base.profile)
    profile["execution"] = dict(
        profile["execution"],
        resume_contract=RESUME_CONTRACT,
        vision_protocol="nano-tekken-row-spans-v1",
    )
    folder = Path(__file__).parent
    source = "".join(
        digest(folder / f)
        for f in ("mixed_nano.py", "nano_vision.py", "conversation.py")
    )
    for key in ("model_contract_id", "execution_profile_id"):
        profile[key] = hashlib.sha256(
            ("nano-mixed-v1:" + profile[key] + source).encode()
        ).hexdigest()
    backend = MixedBackend(base.model, base.draft, profile, base._pieces)
    return MixedModel(args.store, backend, profile)
