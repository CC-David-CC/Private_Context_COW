"""Persist a native export relative to one immutable PCC root. No chained references."""

import hashlib
import json
import struct

if __package__:
    from .stream_state import plan, rebuild, segments
else:
    from stream_state import plan, rebuild, segments

CHUNK = 1 << 20
HEADER = struct.Struct("<8sQI32s")
TAG = b"PCCRNG01"


def save(root, full, dest):
    # The engine can update earlier state. Only reference byte-identical spans.
    candidates = plan(root, full, share_ancestors=False)
    keep = []
    h = hashlib.sha256()
    total = full.stat().st_size
    with full.open("rb") as child, root.open("rb") as parent:
        for pos, src, n in segments(candidates, total):
            if src is not None:
                parent.seek(src)
            remaining = n
            same = src is not None
            while remaining:
                block = child.read(min(remaining, CHUNK))
                if not block:
                    raise ValueError("Short checkpoint")
                h.update(block)
                if same and parent.read(len(block)) != block:
                    same = False
                remaining -= len(block)
            if same:
                keep.append([pos, src, n])
    table = json.dumps(keep, separators=(",", ":")).encode()
    with dest.open("xb") as out, full.open("rb") as child:
        out.write(HEADER.pack(TAG, total, len(table), h.digest()))
        out.write(table)
        for pos, src, n in segments(keep, total):
            if src is not None:
                continue
            child.seek(pos)
            while n:
                block = child.read(min(n, CHUNK))
                if not block:
                    raise ValueError("Short export")
                out.write(block)
                n -= len(block)


def restore(root, part, dest):
    with part.open("rb") as f:
        header = f.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("Incomplete header")
        tag, total, size, expected = HEADER.unpack(header)
        if tag != TAG or not 0 < total <= 6144 << 20 or not 0 < size <= 8192:
            raise ValueError("Invalid extension")
        keep = json.loads(f.read(size))
        if not isinstance(keep, list) or len(keep) > 80:
            raise ValueError("Invalid ranges")
        limit = root.stat().st_size
        for region in keep:
            if (
                not isinstance(region, list)
                or len(region) != 3
                or any(type(x) != int or x < 0 for x in region)
                or region[1] + region[2] > limit
            ):
                raise ValueError("Invalid range")
        need = sum(n for _, src, n in segments(keep, total) if src is None)
        if part.stat().st_size != HEADER.size + size + need:
            raise ValueError("Incomplete data")
        with dest.open("xb") as out:
            count = rebuild(f, out, root, keep, total)
    with dest.open("rb") as check:
        if count != need or hashlib.file_digest(check, "sha256").digest() != expected:
            raise ValueError("Incorrect reconstruction")
