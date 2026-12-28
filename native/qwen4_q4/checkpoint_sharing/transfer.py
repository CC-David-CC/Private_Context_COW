"""Pipe an uncompressed checkpoint extension between trusted hosts over authenticated SSH."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from stream_state import plan, transmit, rebuild

LIMIT = 6 << 30


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Sink:
    def __init__(self, writer):
        self.sendall = writer.write


def send(base, child, out):
    total = child.stat().st_size
    if not 0 < total <= LIMIT:
        raise ValueError("Bad length")
    keep = plan(base, child)
    description = dict(
        version=1, base=digest(base), sha=digest(child), keep=keep, total=total
    )
    out.write(json.dumps(description).encode() + b"\n")
    transmit(Sink(out), child, keep)
    out.flush()
    return total - sum(item[2] for item in keep)


def receive(base, dest, stream):
    header = stream.readline(16384)
    if not header.endswith(b"\n"):
        raise ValueError("Invalid header")
    job = json.loads(header)
    if job["version"] != 1 or job["base"] != digest(base):
        raise ValueError("Unmatched parent")
    if not 0 < job["total"] <= LIMIT or len(job["keep"]) > 79:
        raise ValueError("Invalid transfer")
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "session"
        with tmp.open("xb") as f:
            rebuild(stream, f, base, job["keep"], job["total"])
            f.flush()
            os.fsync(f.fileno())
        if digest(tmp) != job["sha"] or tmp.stat().st_size != job["total"]:
            raise ValueError("Incorrect reconstruction")
        os.link(tmp, dest)
        tmp.unlink()
    return job["total"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["send", "receive"])
    parser.add_argument("parent", type=Path)
    parser.add_argument("child", type=Path)
    a = parser.parse_args()
    os.umask(0o077)
    t = time.monotonic()
    if a.mode == "send":
        size = send(a.parent, a.child, sys.stdout.buffer)
    else:
        size = receive(a.parent, a.child, sys.stdin.buffer)
    print(
        a.mode,
        size,
        "bytes",
        round(time.monotonic() - t, 3),
        "seconds",
        file=sys.stderr,
    )
