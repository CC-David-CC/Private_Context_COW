"""Adapter for the PCC BranchingModel text and materialization interfaces."""

import base64
import json
import math
import os
import threading
from contextlib import contextmanager
from pathlib import Path

from context_time_travel.execution_receipt import (
    DIRECT_RESUME_CONTRACT,
    MTP_VERIFIED_DECODE,
    tokens_digest,
)
from context_time_travel.store import IntegrityError, InvalidOperation

from continuation import Image, Session


def token_pieces(root):
    tekken = json.loads((Path(root) / "tekken.json").read_text())
    controls, vocab = tekken["special_tokens"], tekken["vocab"]
    if tekken["config"]["version"] != "v15" or len(controls) != 1000:
        raise IntegrityError("expected Tekken v15")
    for rows in (controls, vocab):
        if any(v["rank"] != i for i, v in enumerate(rows)):
            raise IntegrityError("noncanonical token ordering")
    return tuple(x["token_str"].encode() for x in controls) + tuple(
        base64.b64decode(x["token_bytes"], validate=True) for x in vocab
    )


def server_execution(draft=False, width=4):
    return {
        "resume_contract": DIRECT_RESUME_CONTRACT,
        "generated_operator": "direct-decode",
        "speculative_depth": 3 if draft else 0,
        "speculative_operator": MTP_VERIFIED_DECODE if draft else None,
        "prefill_operator": "layer-prefill",
        "prefill_chunk": width,
        "native_request_protocol": "consumed-greedy-ack-v1",
    }


class Backend:
    def __init__(self, model, draft, profile, pieces):
        self.model, self.draft, self.profile = model, draft, profile
        self.vocab_size = len(model.embed)
        if (
            len(pieces) != self.vocab_size
            or profile["execution"]["capacity"] != model.capacity
        ):
            raise IntegrityError("incompatible Nano workspace")
        self._pieces = pieces
        self._lock = threading.RLock()
        self._owner = self._active = None
        self.rejected = 0
        self.stats = {"consumed_tokens": 0, "contexts_created": 0, "contexts_freed": 0}

    def work_counters(self):
        return dict(
            self.stats, forward_tokens=self.stats["consumed_tokens"] + self.rejected
        )

    def metadata(self, key):
        return "nemochonk" if key == "general.architecture" else None

    def contract_fields(self):
        return {
            "attention": "causal-gdp-sparse-mqa-nope",
            "state_kind": "nano-hybrid-v2",
        }

    def new_cache(self):
        return {}

    def piece(self, token):
        if type(token) is not int or not 0 <= token < self.vocab_size:
            raise InvalidOperation("invalid Nano token")
        return self._pieces[token]

    def is_eog(self, token):
        return token == 2

    @contextmanager
    def lease(self):
        with self._lock:
            if self._active is not None or self.model is None:
                raise InvalidOperation("nested or closed Nano workspace")
            session_type = Session
            if getattr(self.draft, "pipeline", None) is not None:
                from nano_device import Session as session_type
            session = session_type(
                self.model, self.draft, self.profile["execution_profile_id"]
            )
            self._owner, self._active = threading.get_ident(), session
            self.stats["contexts_created"] += 1
            try:
                yield session
            finally:
                self._owner = self._active = None
                self.stats["contexts_freed"] += 1

    def _check(self, lease):
        if self._owner != threading.get_ident() or lease is not self._active:
            raise InvalidOperation("inactive or foreign Nano lease")

    def position(self, lease):
        self._check(lease)
        return lease.model.position - 1

    def consume(self, lease, ids):
        self._check(lease)
        ids = tuple(ids)
        try:
            lease.feed(ids, defer=True)
        except ValueError as exc:
            raise InvalidOperation(str(exc)) from exc
        self.stats["consumed_tokens"] += len(ids)

        self._record(
            lease,
            ids,
            "layer-prefill",
            self.profile["execution"].get("prefill_chunk", 4),
        )

    def _record(self, lease, ids, operator, width):
        start = lease.model.position - len(ids)
        self.last_execution_receipt = {
            "operator": operator,
            "position": start,
            "count": len(ids),
            "tokens_sha256": tokens_digest(ids),
            "chunks": [
                [start + i, min(width, len(ids) - i)] for i in range(0, len(ids), width)
            ],
        }

    @contextmanager
    def generate_request(self, lease, limit):
        self._check(lease)

        exhausted = False

        def steps():
            nonlocal exhausted
            emitted = []
            chunks = []
            verified = 0
            while len(emitted) < limit:
                self._check(lease)
                start = lease.model.position
                tokens = lease.generate(
                    limit - len(emitted), one_window=True, defer=True
                )
                chunks.append([start, len(tokens)])
                verified += lease.last_target_rows
                self.rejected += lease.last_target_rows - len(tokens)
                emitted.extend(tokens)
                self.stats["consumed_tokens"] += len(tokens)
                yield from tokens
                if self.is_eog(tokens[-1]):
                    break
            operator = (
                MTP_VERIFIED_DECODE if lease.draft is not None else "direct-decode"
            )
            self._record(lease, emitted, operator, 1)
            self.last_execution_receipt["chunks"] = chunks
            self.last_native_request = {"verified_target_tokens": verified}
            exhausted = True

        iterator = steps()
        try:
            yield iterator
        finally:
            iterator.close()
            if not exhausted:
                lease.abort()

    def logits(self, lease):
        self._check(lease)
        values = tuple(lease.logits.tolist())
        if not all(map(math.isfinite, values)):
            raise IntegrityError("non-finite Nano frontier")
        return values

    def export(self, lease):
        self._check(lease)
        image = lease.publish()
        if image is None:
            raise InvalidOperation("no consumed input")
        return image

    def restore(self, lease, blob, *, history, frontier):
        self._check(lease)
        try:
            image = Image.loads(blob, lease, history) if type(blob) is bytes else blob
            if not isinstance(image, Image) or tuple(image.logits.tolist()) != tuple(
                frontier
            ):
                raise IntegrityError("Nano checkpoint frontier mismatch")
            lease.restore(image, history)
        except ValueError as exc:
            raise IntegrityError("invalid Nano checkpoint") from exc
        return image

    def serialize(self, lease, image):
        if self.export(lease) is not image:
            raise IntegrityError("lease is not bound to this Nano image")
        return image.dumps()

    def park(self, lease):
        self._check(lease)

    def restore_cached(self, lease, history):
        self._check(lease)
        return False

    def clear_cached_histories(self):
        return 0

    def release_checkpoints(self):
        # Only PCC's snapshot cache owns images between leases.
        pass

    def close(self):
        with self._lock:
            if self._active is not None:
                raise InvalidOperation("cannot close an active lease")
            self.model = self.draft = None


def open_model(
    root,
    library,
    directory,
    *,
    draft=False,
    serving=False,
    capacity=32768,
    visual_prompt=None,
):
    """Opt-in registration scoped to this instance. No changes to default profiles."""
    limit = 1048576 if str(library) in ("wide", "strata", "strata-humming") else 409600
    if type(capacity) is not int or not 1 <= capacity <= limit:
        raise InvalidOperation(f"Nano capacity must be between 1 and {limit} tokens")
    if capacity > 32768 and str(library) not in (
        "triton",
        "graph",
        "wide",
        "strata",
        "strata-humming",
    ):
        raise InvalidOperation("long contexts require the tiled Nano profile")

    import hashlib

    import torch
    from context_time_travel.backend_registry import BackendDefinition, BackendRegistry
    from context_time_travel.real import BranchingModel

    if type(serving) is not bool:
        raise ValueError("expected boolean serving flag")
    if type(draft) is not bool:
        raise ValueError("expected boolean draft flag")

    if not draft and "PCC_NANO_DRAFT_HEAD" in os.environ:
        raise InvalidOperation("PCC_NANO_DRAFT_HEAD requires MTP")
    if torch.cuda.get_device_capability() != (12, 0):
        raise InvalidOperation("Nano requires SM120")
    if (
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or torch.get_float32_matmul_precision() != "highest"
    ):
        raise InvalidOperation("set full-precision reductions before loading Nano")

    from mtp import Draft
    from nano import Nano
    from profile_nano import digest, identities

    release, numerical = identities(root, library, capacity)
    name = "nemochonk-sm120"
    semantic = hashlib.sha256(f"nano-text-v1:{release}".encode()).hexdigest()
    visual = None
    if visual_prompt is not None:
        if str(library) != "strata":
            raise InvalidOperation("Nano vision requires the Strata profile")
        from nano_vision import VisualPrefix

        visual = VisualPrefix.load(root, visual_prompt, capacity)
        semantic = hashlib.sha256(
            f"nano-vision-v1:{release}:{visual.identity}".encode()
        ).hexdigest()
    identity = hashlib.sha256(
        f"{semantic}:{numerical}:{digest(__file__)}:{draft}:{serving}".encode()
    ).hexdigest()
    width = 256 if str(library) in ("wide", "strata", "strata-humming") else 4
    profile = {
        "backend": name,
        "model_contract_id": semantic,
        "execution_profile_id": identity,
        "model_weights_sha256": release,
        "execution": {
            "capacity": capacity,
            "GPU": [torch.cuda.current_device()],
            "embedding_width": 3072,
            "eos_tokens": [2],
            "prefill_chunk": width,
            "state_format": "nano-hybrid-v2",
            "draft_state": draft,
            **(server_execution(draft, width) if serving else {}),
        },
    }

    def construct(binding, gpu_id):
        if gpu_id is not None and gpu_id != torch.cuda.current_device():
            raise InvalidOperation("Nano worker GPU mismatch")
        pieces = token_pieces(root)
        model = Nano(root, library, capacity, visual=visual)
        proposer = Draft(model, root) if draft else None
        if "PCC_NANO_DRAFT_HEAD" in os.environ:
            from profile_nano import install_draft

            install_draft(proposer)
        return Backend(model, proposer, binding, pieces)

    registry = BackendRegistry((BackendDefinition(name, construct),))
    return BranchingModel(directory, registry.construct(profile), profile)
