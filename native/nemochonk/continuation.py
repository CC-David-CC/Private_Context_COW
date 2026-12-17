"""Strict single-sequence materializations. PCC owns history and controller state."""

import hashlib
import json
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch

PAGE = 64
MAGIC = b"NanoCOW\x01"


def _inputs(ids, model):
    ids = tuple(ids)
    if (
        not ids
        or len(ids) > model.capacity
        or any(type(i) is not int or not 0 <= i < len(model.embed) for i in ids)
    ):
        raise ValueError("invalid token prefix")
    return ids


def _binding(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def _descriptors(session, position):
    """Order, shapes and types come from the trusted live model, never the file."""
    model = session.model
    yield "logits", (len(model.out),), torch.float32
    yield "hidden", (1, model.embed.shape[1]), model.embed.dtype
    for name, tensor, rows in session.components(position):
        if rows is None:
            yield name, tuple(tensor.shape), tensor.dtype
        else:
            for i in range(0, rows, PAGE):
                yield (
                    f"{name}/{i}",
                    (min(PAGE, rows - i), *tensor.shape[1:]),
                    tensor.dtype,
                )


def _header(session, ids):
    layout = [(k, shape, str(dt)) for k, shape, dt in _descriptors(session, len(ids))]
    fields = [
        session.profile,
        _binding(ids),
        len(ids),
        session.draft is not None,
        "causal-absolute",
        PAGE,
        layout,
    ]
    return (
        MAGIC
        + hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).digest()
    )


@dataclass(frozen=True, slots=True, eq=False)
class Image:
    """Immutable by ownership. Writable tensors are never returned by the public API."""

    _header: bytes
    _parts: MappingProxyType
    position: int

    @property
    def identity(self):
        """PCC rechecks the live payload when validating a resident checkpoint."""
        return self.dumps()[-32:]

    def __len__(self):
        return len(self._header) + 32 + sum(t.nbytes for t in self._parts.values())

    @property
    def logits(self):
        return self._parts["logits"].clone()

    def fork(self):
        return self

    def save(self, path):
        """Durably install a complete image without replacing an existing file."""
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            pending = Path(f.name)
            try:
                f.write(self.dumps())
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.link(pending, path)
            finally:
                pending.unlink(missing_ok=True)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    @classmethod
    def load(cls, path, session, history):
        ids = _inputs(history, session.model)
        size = (
            len(MAGIC)
            + 64
            + sum(
                torch.Size(shape).numel() * dtype.itemsize
                for _, shape, dtype in _descriptors(session, len(ids))
            )
        )
        with open(path, "rb") as file:
            if os.fstat(file.fileno()).st_size != size:
                raise ValueError("incorrect checkpoint length")
            return cls.loads(file.read(size + 1), session, ids)

    def dumps(self):
        if sys.byteorder != "little":
            raise ValueError("only little endian checkpoint storage is supported")
        body = bytearray(self._header)
        for tensor in self._parts.values():
            body.extend(memoryview(tensor.cpu().view(torch.uint8).numpy()).cast("B"))
        body.extend(hashlib.sha256(body).digest())
        return bytes(body)

    @classmethod
    def loads(cls, data, session, history):
        if type(data) is not bytes or sys.byteorder != "little":
            raise ValueError("expected immutable little endian checkpoint bytes")
        ids = _inputs(history, session.model)
        header = _header(session, ids)
        if (
            not data.startswith(header)
            or hashlib.sha256(memoryview(data)[:-32]).digest() != data[-32:]
        ):
            raise ValueError(
                "invalid checkpoint digest or incompatible prefix, layout or execution"
            )
        sizes = []
        for key, shape, dtype in _descriptors(session, len(ids)):
            n = torch.Size(shape).numel() * dtype.itemsize
            sizes.append((key, shape, dtype, n))
        if len(data) != len(header) + sum(row[3] for row in sizes) + 32:
            raise ValueError("incorrect checkpoint length")
        offset = len(header)
        parts = {}
        for key, shape, dtype, n in sizes:
            buf = bytearray(memoryview(data)[offset : offset + n])
            parts[key] = (
                torch.frombuffer(buf, dtype=dtype)
                .view(shape)
                .to(session.model.embed.device)
            )
            offset += n
        return cls(header, MappingProxyType(parts), len(ids))


def storage_bytes(*images):
    """Live tensor storage only. No allocator slack, model workspace or Python overhead."""
    refs = {}
    for image in images:
        for tensor in image._parts.values():
            mem = tensor.untyped_storage()
            key = (tensor.device, mem.data_ptr(), mem.nbytes())
            refs[key] = refs.get(key, 0) + 1
    return {
        "shared": sum(k[2] for k, n in refs.items() if n > 1),
        "private": sum(k[2] for k, n in refs.items() if n == 1),
    }


class Session:
    """One exclusive target workspace. An image is published only at a consumed frontier."""

    def __init__(self, model, draft, profile):
        if draft is not None and draft.target is not model:
            raise ValueError("draft belongs to another target")
        if (
            type(profile) is not str
            or len(profile) != 64
            or len(bytes.fromhex(profile)) != 32
        ):
            raise ValueError("expected a SHA256 execution identity")
        self.model, self.draft, self.profile = model, draft, profile
        self.current = None
        self._ids = ()
        self._reset()

    def _reset(self):
        self.model.reset()
        if self.draft is not None:
            self.draft.position = 0

    @property
    def logits(self):
        if self.current is None:
            raise ValueError("no consumed input")
        return self.current.logits

    def components(self, position):
        for block in self.model.blocks:
            layer = block.layer
            recurrent = block.kind == "M"
            names = ("conv", "state") if recurrent else ("kv", "index")
            for label, t in zip(names, self.model.cache[layer], strict=True):
                yield f"{layer}/{label}", t, None if recurrent else position
        if self.draft is not None:
            for label, t in zip(("kv", "index"), self.draft.cache[-1], strict=True):
                yield f"draft/{label}", t, position - 1

    def _capture(self, ids, logits):
        pos = len(ids)
        if (
            self.model.position != pos
            or self.model.staging is not None
            or (self.draft is not None and self.draft.position != pos - 1)
        ):
            raise ValueError("uncommitted or inconsistent model boundary")
        old = self.current
        parts = {
            "logits": logits.detach().contiguous().clone(),
            "hidden": self.model.hidden[-1:].detach().contiguous().clone(),
        }
        for name, t, rows in self.components(pos):
            if rows is None:
                parts[name] = t.contiguous().clone()
                continue
            for i in range(0, rows, PAGE):
                key = f"{name}/{i}"
                prior = old._parts.get(key) if old is not None else None
                if prior is not None and len(prior) == PAGE:
                    parts[key] = prior
                else:
                    parts[key] = t[i : min(rows, i + PAGE)].contiguous().clone()
        for key, shape, dtype in _descriptors(self, pos):
            if parts[key].shape != shape or parts[key].dtype != dtype:
                raise ValueError(f"invalid checkpoint tensor {key}")
        if self.model.embed.is_cuda:
            torch.cuda.current_stream(self.model.embed.device).synchronize()
        return Image(_header(self, ids), MappingProxyType(parts), pos)

    @torch.inference_mode()
    def restore(self, image, history):
        ids = _inputs(history, self.model)
        if (
            not isinstance(image, Image)
            or image.position != len(ids)
            or image._header != _header(self, ids)
        ):
            raise ValueError("incompatible checkpoint")
        previous = self.current
        try:
            self._materialize(image)
        except Exception:
            if previous is not None:
                self._materialize(previous)
            else:
                self._reset()
            raise
        self.current, self._ids = image, ids

    def _materialize(self, image):
        parts = image._parts
        for name, dest, rows in self.components(image.position):
            if rows is None:
                dest.copy_(parts[name])
            else:
                for i in range(0, rows, PAGE):
                    dest[i : min(i + PAGE, rows)].copy_(parts[f"{name}/{i}"])
        self.model.hidden = parts["hidden"].clone()
        self.model.position = image.position
        if self.draft is not None:
            self.draft.position = image.position - 1
        if self.model.embed.is_cuda:
            torch.cuda.current_stream(self.model.embed.device).synchronize()

    @torch.inference_mode()
    def feed(self, inputs):
        tokens = _inputs(inputs, self.model)
        ids = self._ids + tokens
        if len(ids) > self.model.capacity:
            raise ValueError("sequence capacity exceeded")
        try:
            prior = self.model.hidden if self.current is not None else None
            # Match the width used by the verified decoder, including for forced
            # input. Each subwindow advances the live prefix by its actual length.
            for start in range(0, len(tokens), 4):
                window = tokens[start : start + 4]
                last = start + len(window) == len(tokens)
                outputs = self.model.forward(list(window), need_logits=last)
                if last:
                    logits = outputs[-1]
                if self.draft is not None:
                    # Draft row i pairs target hidden i with the token at i+1.
                    context = self.model.hidden[:-1]
                    shifted = window[1:]
                    if prior is not None:
                        context = torch.cat((prior[-1:], context))
                        shifted = window
                    if shifted:
                        self.draft.predict(list(shifted), context, cache_only=True)
                prior = self.model.hidden
            image = self._capture(ids, logits)
        except Exception:
            if self.current is not None:
                self._materialize(self.current)
            else:
                self._reset()
            raise
        self.current, self._ids = image, ids
        return image

    @torch.inference_mode()
    def generate(self, limit, *, one_window=False):
        """Consume up to limit greedy tokens, atomically publishing the final boundary."""
        if self.current is None or type(limit) is not int or limit < 1:
            raise ValueError(
                "generation requires a nonempty prefix and a positive limit"
            )
        if len(self._ids) + limit > self.model.capacity:
            raise ValueError("sequence capacity exceeded")
        emitted = []
        logits = self.current._parts["logits"]
        pending = logits.argmax().item()
        target_rows = 0
        try:
            while len(emitted) < limit:
                width = min(3, limit - len(emitted) - 1)
                if self.draft is None or width == 0 or pending == 2:
                    prior = self.model.hidden[-1:]
                    logits = self.model.forward([pending])[-1]
                    if self.draft is not None:
                        self.draft.predict([pending], prior)
                    target_rows += 1
                    emitted.append(pending)
                    if one_window or pending == 2:
                        break
                    pending = logits.argmax().item()
                    continue

                # The first draft input uses the last committed target hidden row.
                # All subsequent candidate rows are tentative.
                trial = [pending]
                h = self.model.hidden[-1:]
                base = self.model.position
                for _ in range(width):
                    proposal, h = self.draft.predict(trial[-1:], h)
                    trial.append(proposal)
                    if proposal == 2:
                        break
                keep, predictions, logits = verify_window(
                    self.model, self.draft.slots, trial
                )
                self.draft.position = base
                if keep > 1:
                    self.draft.predict(trial[1:keep], self.model.hidden[: keep - 1])
                target_rows += len(trial)
                emitted.extend(trial[:keep])
                if one_window or emitted[-1] == 2:
                    break
                pending = predictions[keep - 1]
            ids = self._ids + tuple(emitted)
            image = self._capture(ids, logits)
        except Exception:
            self._materialize(self.current)
            raise
        self.current, self._ids = image, ids
        self.last_target_rows = target_rows
        return emitted


def verify_window(model, slots, tokens):
    """Consume one target token and the longest matching proposal prefix."""
    if not 1 <= len(tokens) <= 4 or model.staging is not None:
        raise ValueError("invalid verification window")
    start = model.position
    model.staging = slots
    try:
        logits = model.forward(tokens)
    finally:
        model.staging = None
    predictions = logits.argmax(-1).tolist()
    keep = 1
    while (
        keep < len(tokens)
        and tokens[keep - 1] != 2
        and tokens[keep] == predictions[keep - 1]
    ):
        keep += 1
    if keep < len(tokens):
        for layer, saved in slots.items():
            for dest, src in zip(model.cache[layer], saved, strict=True):
                dest.copy_(src[keep - 1])
        # All sparse suffix rows are overwritten before they are visible again.
        model.position = start + keep
        model.hidden = model.hidden[:keep]
    return keep, predictions, logits[keep - 1]
