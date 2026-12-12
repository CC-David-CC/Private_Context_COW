"""Stream changed STRSESS-1 regions. Both files must have a trusted, common parent."""

import struct


def regions(path):
    with path.open("rb") as f:

        def count():
            return struct.unpack("<Q", f.read(8))[0]

        def span(size):
            start = f.tell()
            f.seek(size, 1)
            return start, size

        if f.read(16) != b"STRSESS\x01" + struct.pack("<II", 1, 64):
            raise ValueError("Unsupported format")
        key = f.read(16)
        f.seek(64 + 21 * 8)

        def checkpoint():
            start = f.tell()
            ids = span(count() * 4)
            if count():
                raise ValueError("Only plain text is supported")
            for _ in range(5):
                span(count())
            count()
            return ids, (start, f.tell() - start)

        ids, _ = checkpoint()
        n = count()
        if n > 4:
            raise ValueError("Too many ancestors")
        saved = [checkpoint()[1] for _ in range(n)]
        if count() != 15:
            raise ValueError("Unexpected layer count")
        pages = []
        for _ in range(15):
            fmt, _, heads, dim, page, _, idx = struct.unpack("<7Q", f.read(56))
            if (fmt, heads, dim, page, idx) != (1, 2, 256, 4, 128):
                raise ValueError("Unexpected layout")
            pages.append([span(count()) for _ in range(5)])
        if f.tell() + 32 != path.stat().st_size:
            raise ValueError("Unexpected file size")
        key += f.read(16)
        return key, ids, saved, pages


def plan(parent, child, *, share_ancestors=True):
    """Return [destination offset, parent offset, bytes] for unchanged regions."""
    key, ids, saved, pages = regions(parent)
    key2, ids2, saved2, pages2 = regions(child)
    if not share_ancestors:
        saved = saved2 = []
    if key != key2 or len(saved) != len(saved2) or ids[1] >= ids2[1]:
        raise ValueError("Unrelated profiles")
    with parent.open("rb") as a, child.open("rb") as b:
        a.seek(ids[0])
        b.seek(ids2[0])
        if a.read(ids[1]) != b.read(ids[1]):
            raise ValueError("Unrelated tokens")
    keep = []
    for (old, n), (new, m) in zip(saved, saved2):
        if n != m:
            raise ValueError("Incompatible ancestor")
        keep.append([new, old, n])
    blocks = ids[1] // 16
    for old, new in zip(pages, pages2):
        for (src, n), (dst, m), unit in zip(old, new, (2048, 2048, 64, 64, 512)):
            if n:
                if blocks * unit > min(n, m):
                    raise ValueError("Truncated page")
                keep.append([dst, src, blocks * unit])
    return keep


def segments(keep, total):
    pos = 0
    for to, src, n in keep:
        if not pos <= to <= to + n <= total or src < 0:
            raise ValueError("Bad offsets")
        if to > pos:
            yield pos, None, to - pos
        yield to, src, n
        pos = to + n
    if total > pos:
        yield pos, None, total - pos


def transmit(stream, child, keep):
    with child.open("rb") as f:
        for pos, src, n in segments(keep, child.stat().st_size):
            if src is None:
                f.seek(pos)
                while n:
                    data = f.read(min(n, 1 << 20))
                    if not data:
                        raise ValueError("Truncated source")
                    stream.sendall(data)
                    n -= len(data)


def rebuild(stream, output, parent, keep, total):
    """Use private temporary output. Verify against the authenticated digest before publishing."""
    received = 0
    with parent.open("rb") as base:
        for pos, src, n in segments(keep, total):
            if src is not None:
                base.seek(src)
            while n:
                data = (base if src is not None else stream).read(min(n, 1 << 20))
                if not data:
                    raise ValueError("Short read")
                if src is None:
                    received += len(data)
                output.write(data)
                n -= len(data)
    return received
