"""Strict single-sequence materializations. PCC owns history and controller state."""

import hashlib
import json
import os
import struct
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import torch

PAGE = 64
MAGIC = b"NanoCOW\x02"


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


def _layout(session, position):
    """Bind each cache's valid length and page geometry without listing every page."""
    model = session.model
    yield "logits", (len(model.out),), torch.float32, False
    yield "hidden", (1, model.embed.shape[1]), model.embed.dtype, False
    for name, tensor, rows in session.components(position):
        if rows is None:
            yield name, tuple(tensor.shape), tensor.dtype, False
        else:
            yield name, (rows, *tensor.shape[1:]), tensor.dtype, True


def _descriptors(session, position):
    for key, shape, dtype, paged in _layout(session, position):
        if not paged:
            yield key, shape, dtype
        else:
            for i in range(0, shape[0], PAGE):
                yield f"{key}/{i}", (min(PAGE, shape[0] - i), *shape[1:]), dtype


def _header(session, ids):
    layout = [
        (k, shape, str(dt), paged) for k, shape, dt, paged in _layout(session, len(ids))
    ]
    fields = [
        session.profile,
        _binding(ids),
        len(ids),
        session.draft is not None,
        "causal-absolute",
        PAGE,
        layout,
    ]
    header = MAGIC + hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).digest()
    if session.constraint is not None:
        # The canonical history already contains the accepted output. Bind
        # its boundary and the exact parser, language and tokenizer to it.
        header += session._constraint_header
    return header


def _runs(start, stop):
    """Group complete pages, keeping the copy-on-write tail independent."""
    full = stop - stop % PAGE
    if start < full:
        yield start, full
    if full < stop:
        yield full, stop


def _host_view(tensor):
    return memoryview(tensor.cpu().view(torch.uint8).numpy()).cast("B")


def _component_hash(buffers):
    digest = hashlib.sha256()
    for buf in buffers:
        digest.update(buf)
    return digest.digest()


@dataclass(frozen=True, slots=True, eq=False)
class Image:
    """Immutable by ownership. Writable tensors are never returned by the public API."""

    _header: bytes
    _parts: MappingProxyType
    position: int

    @property
    def identity(self):
        """Hash current contents on every PCC resident-state integrity check."""
        if len(self) < 16 << 20:
            return self._checksum()
        # The header binds names, order, shapes and dtypes. A component
        # digest is invariant to how many append operations built its pages.
        # Only the owner thread touches CUDA. Bound live host copies and
        # consume results in layout order regardless of worker completion.
        root = hashlib.sha256(b"NanoResident\x01" + self._header)
        pending = deque()
        with ThreadPoolExecutor(max_workers=8) as pool:
            for part in self._parts.values():
                if len(pending) >= 8:
                    root.update(pending.popleft().result())
                pieces = part if isinstance(part, tuple) else (part,)
                views = tuple(_host_view(t) for t in pieces)
                pending.append(pool.submit(_component_hash, views))
            for task in pending:
                root.update(task.result())
        return root.digest()

    def _blocks(self):
        for part in self._parts.values():
            if isinstance(part, tuple):
                yield from part
            else:
                yield part

    def _items(self):
        for name, part in self._parts.items():
            if isinstance(part, tuple):
                offset = 0
                for run in part:
                    for page in run.split(PAGE):
                        yield f"{name}/{offset}", page
                        offset += len(page)
            else:
                yield name, part

    def __len__(self):
        return len(self._header) + 32 + sum(t.nbytes for t in self._blocks())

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
            len(_header(session, ids))
            + 32
            + sum(
                torch.Size(shape).numel() * dtype.itemsize
                for _, shape, dtype, _ in _layout(session, len(ids))
            )
        )
        with open(path, "rb") as file:
            if os.fstat(file.fileno()).st_size != size:
                raise ValueError("incorrect checkpoint length")
            return cls.loads(file.read(size + 1), session, ids)

    def _checksum(self, parts=None):
        digest = hashlib.sha256(self._header)
        for tensor in self._blocks():
            view = _host_view(tensor)
            digest.update(view)
            if parts is not None:
                parts.append(view)
        return digest.digest()

    def dumps(self):
        if sys.byteorder != "little":
            raise ValueError("only little endian checkpoint storage is supported")
        parts = [self._header]
        checksum = self._checksum(parts)
        parts.append(checksum)
        return b"".join(parts)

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
        layout = list(_layout(session, len(ids)))
        size = sum(
            torch.Size(shape).numel() * dtype.itemsize for _, shape, dtype, _ in layout
        )
        if len(data) != len(header) + size + 32:
            raise ValueError("incorrect checkpoint length")
        offset = len(header)
        parts = {}

        def read_tensor(shape, dtype):
            nonlocal offset
            n = torch.Size(shape).numel() * dtype.itemsize
            buf = bytearray(memoryview(data)[offset : offset + n])
            offset += n
            return (
                torch.frombuffer(buf, dtype=dtype)
                .view(shape)
                .to(session.model.embed.device)
            )

        for key, shape, dtype, paged in layout:
            if paged:
                parts[key] = tuple(
                    read_tensor((end - start, *shape[1:]), dtype)
                    for start, end in _runs(0, shape[0])
                )
            else:
                parts[key] = read_tensor(shape, dtype)
        return cls(header, MappingProxyType(parts), len(ids))


def storage_bytes(*images):
    """Live tensor storage only. No allocator slack, model workspace or Python overhead."""
    refs = {}
    for image in images:
        for tensor in image._blocks():
            mem = tensor.untyped_storage()
            key = (tensor.device, mem.data_ptr(), mem.nbytes())
            refs[key] = refs.get(key, 0) + 1
    return {
        "shared": sum(k[2] for k, n in refs.items() if n > 1),
        "private": sum(k[2] for k, n in refs.items() if n == 1),
    }


class Session:
    """One exclusive target workspace. An image is published only at a consumed frontier."""

    def __init__(self, model, draft, profile, *, constraint=None, output_start=None):
        self.constraint = constraint
        self.output_start = output_start
        if constraint is not None:
            if (type(output_start) is not int or not 0 < output_start < model.capacity
                    or constraint.history or constraint.alphabet.eos_token_id != 2):
                raise ValueError("expected a fresh Nano grammar and a prompt boundary")
            self.constraint = constraint.fork()
            self._empty = constraint.fork()
            record = constraint.snapshot()
            self._constraint_header = (b"GRAM1" + output_start.to_bytes(8, "little")
                                       + len(record).to_bytes(4, "little") + record)
        elif output_start is not None:
            raise ValueError("output boundary requires a grammar")
        if draft is not None and draft.target is not model:
            raise ValueError("draft belongs to another target")
        if (
            type(profile) is not str
            or len(profile) != 64
            or len(bytes.fromhex(profile)) != 32
        ):
            raise ValueError("expected a SHA256 execution identity")
        self.visual = getattr(model, "visual", None)
        if self.visual is not None:
            profile = hashlib.sha256(
                bytes.fromhex(profile + self.visual.identity)
            ).hexdigest()
        self.model, self.draft, self.profile = model, draft, profile
        self.current = None
        self._ids = ()
        self._pending = []
        self._frontier = None
        self._adaptive = bool(getattr(model, "math", None) and draft is not None
                              and constraint is None and self.visual is None)
        self._depth = 2
        self._reset()

    def _reset(self):
        self.model.reset()
        if self.draft is not None:
            self.draft.position = 0

    def _replay_constraint(self, ids):
        if self.constraint is None:
            return None
        cursor = self._empty.fork()
        for token in ids[self.output_start:]:
            cursor.consume(token)
        return cursor

    @torch.inference_mode()
    def abort(self):
        self.constraint = self._replay_constraint(self._ids)
        self._depth = 2
        self._pending.clear()
        self._frontier = None
        if self.current is None:
            self._reset()
        else:
            self._materialize(self.current)

    @torch.inference_mode()
    def publish(self):
        """Materialize the consumed frontier once when the controller saves it."""
        if self._pending:
            ids = self._ids + tuple(self._pending)
            if (self.constraint is not None and
                    tuple(self.constraint.history) != ids[self.output_start:]):
                raise ValueError("grammar cursor does not match committed history")
            image = self._capture(ids, self._frontier)
            self.current, self._ids = image, ids
            self._pending.clear()
            self._frontier = None
        return self.current

    @property
    def logits(self):
        if self._frontier is not None:
            return self._frontier.clone()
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
            # Every complete page in the parent is immutable and already
            # validated. Only the partial tail and appended rows need copies.
            prior = old._parts[name] if old is not None else ()
            if prior and len(prior[-1]) < PAGE:
                prior = prior[:-1]
            start = sum(map(len, prior))
            if start > rows or rows > len(t):
                raise ValueError("invalid append boundary")
            parts[name] = prior + tuple(
                t[i:end].contiguous().clone() for i, end in _runs(start, rows)
            )
        for key, shape, dtype, paged in _layout(self, pos):
            item = parts[key]
            if paged:
                if sum(map(len, item)) != shape[0]:
                    raise ValueError(f"invalid page count for {key}")
                for i, run in enumerate(item):
                    if (
                        not len(run)
                        or run.shape[1:] != shape[1:]
                        or run.dtype != dtype
                        or (
                            len(run) % PAGE and (i != len(item) - 1 or len(run) >= PAGE)
                        )
                    ):
                        raise ValueError(f"invalid checkpoint pages for {key}")
                continue
            if item.shape != shape or item.dtype != dtype:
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
        cursor = self._replay_constraint(ids)
        try:
            self._materialize(image)
            self._depth = 2
        except Exception:
            self.abort()
            raise
        self.current, self._ids = image, ids
        self.constraint = cursor
        self._pending.clear()
        self._frontier = None

    def _materialize(self, image):
        parts = image._parts
        for name, dest, rows in self.components(image.position):
            if rows is None:
                dest.copy_(parts[name])
            else:
                start = 0
                for run in parts[name]:
                    dest[start : start + len(run)].copy_(run)
                    start += len(run)
        self.model.hidden = parts["hidden"].clone()
        self.model.position = image.position
        if self.draft is not None:
            self.draft.position = image.position - 1
        if self.model.embed.is_cuda:
            torch.cuda.current_stream(self.model.embed.device).synchronize()

    @torch.inference_mode()
    def feed(self, inputs, *, defer=False):
        tokens = _inputs(inputs, self.model)
        self._depth = 2
        if self.visual is not None:
            self.visual.check(self.model.position, tokens)
        if (self.constraint is not None and
                len(self._ids) + len(self._pending) + len(tokens) > self.output_start):
            raise ValueError("cannot feed past a grammar boundary")
        if len(self._ids) + len(self._pending) + len(tokens) > self.model.capacity:
            raise ValueError("sequence capacity exceeded")
        try:
            prior = self.model.hidden if self._ids or self._pending else None
            width = getattr(self.model, "prefill_width", 4)
            for start in range(0, len(tokens), width):
                window = tokens[start : start + width]
                last = start + len(window) == len(tokens)
                if width > 4:
                    outputs = self.model.forward(
                        list(window), need_logits=last, frontier_only=True
                    )
                else:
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
            self._pending.extend(tokens)
            self._frontier = logits
            return None if defer else self.publish()
        except Exception:
            self.abort()
            raise

    @torch.inference_mode()
    def generate(self, limit, *, one_window=False, defer=False):
        """Consume up to limit greedy tokens, atomically publishing the final boundary."""
        if (
            (self.current is None and not self._pending)
            or type(limit) is not int
            or limit < 1
        ):
            raise ValueError(
                "generation requires a nonempty prefix and a positive limit"
            )
        if len(self._ids) + len(self._pending) + limit > self.model.capacity:
            raise ValueError("sequence capacity exceeded")
        if (
            self.visual is not None
            and self.model.position < self.visual.positions[-1] + 2
        ):
            raise ValueError("consume the bound images before generation")
        emitted = []
        logits = self._frontier if self._pending else self.current._parts["logits"]
        cursor = self.constraint
        if cursor is not None:
            if len(self._ids) + len(self._pending) < self.output_start:
                raise ValueError("incomplete grammar prompt")
            if cursor.done:
                return []
        def choose(row):
            return row.argmax().item() if cursor is None else cursor.choose(row)
        pending = choose(logits)
        target_rows = 0
        try:
            while len(emitted) < limit:
                width = min(self._depth if self._adaptive else 3, limit - len(emitted) - 1)
                if self.draft is None or width == 0 or pending == 2:
                    prior = self.model.hidden[-1:]
                    logits = self.model.forward([pending])[-1]
                    if self.draft is not None:
                        self.draft.predict(
                            [pending], prior,
                            cache_only=getattr(self.model, "cache_accepted", False),
                        )
                    target_rows += 1
                    if cursor is not None:
                        cursor.consume(pending)
                    emitted.append(pending)
                    if one_window or pending == 2:
                        break
                    pending = choose(logits)
                    continue

                # The first draft input uses the last committed target hidden row.
                # All subsequent candidate rows are tentative.
                trial = [pending]
                h = self.model.hidden[-1:]
                base = self.model.position
                # Proposals advance only the private tentative matcher. The
                # target cursor below observes exactly the committed prefix.
                trial_cursor = cursor.fork(tentative=True) if cursor is not None else None
                for _ in range(width):
                    if trial_cursor is not None:
                        trial_cursor.consume(trial[-1])
                        proposal, h = self.draft.predict(trial[-1:], h, constraint=trial_cursor)
                    else:
                        proposal, h = self.draft.predict(trial[-1:], h)
                    trial.append(proposal)
                    if proposal == 2:
                        break
                keep, predictions, logits = verify_window(
                    self.model, self.draft.slots, trial, constraint=cursor
                )
                if self._adaptive:
                    self._depth = min(3, self._depth + 1) if keep > self._depth else max(1, self._depth - 1)
                self.draft.position = base
                if keep > 1:
                    # The target has already chosen these tokens. Only the
                    # draft cache is needed to start the next window.
                    self.draft.predict(
                        trial[1:keep], self.model.hidden[: keep - 1],
                        cache_only=getattr(self.model, "cache_accepted", False),
                    )
                target_rows += len(trial)
                emitted.extend(trial[:keep])
                if one_window or emitted[-1] == 2:
                    break
                pending = predictions[keep - 1]
            self._pending.extend(emitted)
            self._frontier = logits
            if not defer:
                self.publish()
        except Exception:
            self.abort()
            raise
        self.last_target_rows = target_rows
        return emitted


def verify_window(model, slots, tokens, *, constraint=None):
    """Consume one target token and the longest matching proposal prefix."""
    if not 1 <= len(tokens) <= 4 or model.staging is not None:
        raise ValueError("invalid verification window")
    start = model.position
    model.staging = slots
    try:
        logits = model.forward(tokens)
    finally:
        model.staging = None
    if constraint is None:
        predictions = logits.argmax(-1).tolist()
        keep = 1
        while (
            keep < len(tokens)
            and tokens[keep - 1] != 2
            and tokens[keep] == predictions[keep - 1]
        ):
            keep += 1
    else:
        predictions = []
        for keep, token in enumerate(tokens, 1):
            constraint.consume(token)
            if token == 2:
                predictions.append(2)
                break
            predicted = constraint.choose(logits[keep - 1])
            predictions.append(predicted)
            if keep < len(tokens) and tokens[keep] != predicted:
                break
    if keep < len(tokens):
        if getattr(model, "rollbacks", None) and slots is model.verifier.slots:
            model.rollbacks[keep].replay()
        else:
            for layer, saved in slots.items():
                for dest, src in zip(model.cache[layer], saved, strict=True):
                    dest.copy_(src[keep - 1])
        # All sparse suffix rows are overwritten before they are visible again.
        model.position = start + keep
        model.hidden = model.hidden[:keep]
    return keep, predictions, logits[keep - 1]
