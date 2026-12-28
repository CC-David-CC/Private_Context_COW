"""Opt-in local store for authenticated, text-only PCC side preparations.

Callers own the parent pin, independently derive Scope from the approved run,
and supply the model's native verifier. This module does not launch inference.
"""

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import struct
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__:
    from . import ranges, stream_state
else:
    import ranges
    import stream_state

MIB = 1 << 20
LIMIT = 6144 * MIB


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def private(path, directory=False):
    info = path.lstat()
    if (
        info.st_uid != os.getuid()
        or info.st_mode & 0o077
        or not (
            stat.S_ISDIR(info.st_mode)
            if directory
            else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
        )
    ):
        raise ValueError("Expected private checkpoint storage")
    return info


def tokens(path):
    _, (pos, n), _, _ = stream_state.regions(path)
    if not 16 <= n <= 321024 * 4 or n % 4:
        raise ValueError("Unsupported text length")
    with path.open("rb") as f:
        f.seek(pos)
        return f.read(n)


@dataclass(frozen=True)
class Scope:
    owner: str
    turn: str
    profile: str
    destination: str
    permissions: str
    parent_sha: str
    mode: str
    suffix_sha: str
    count: int

    @classmethod
    def for_request(
        cls, *, owner, turn, profile, destination, permissions, parent_sha, mode, suffix
    ):
        if (
            mode not in ("shared", "individual")
            or not 1 <= len(suffix) <= 1279
            or any(type(i) != int or not 0 <= i < 248320 for i in suffix)
            or not re.fullmatch("[0-9a-f]{64}", parent_sha)
            or not all(
                isinstance(v, str) and v.strip()
                for v in (owner, turn, profile, destination, permissions)
            )
        ):
            raise ValueError("Invalid side request")
        encoded = struct.pack("<%dI" % len(suffix), *suffix)
        return cls(
            owner,
            turn,
            profile,
            destination,
            permissions,
            parent_sha,
            mode,
            hashlib.sha256(encoded).hexdigest(),
            len(suffix),
        )

    def verify(self, base, child):
        if digest(base) != self.parent_sha:
            raise ValueError("Stale parent")
        before, after = tokens(base), tokens(child)
        if (
            not after.startswith(before)
            or len(after) != len(before) + 4 * self.count
            or hashlib.sha256(after[len(before) :]).hexdigest() != self.suffix_sha
        ):
            raise ValueError("Wrong side boundary or history")

    @property
    def key(self):
        return hashlib.sha256(canonical(asdict(self))).hexdigest()


def signature(body, key):
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("Use a private dispatch key")
    return hmac.new(key, b"pcc-side-v1\0" + canonical(body), "sha256").hexdigest()


def describe(base, child, delta, scope, key):
    for path in (base, child, delta):
        if not 0 < private(path).st_size <= LIMIT:
            raise ValueError("Invalid storage size")
    scope.verify(base, child)
    body = dict(
        schema=1,
        scope=scope.key,
        sha=digest(child),
        size=child.stat().st_size,
        payload=digest(delta),
        wire=delta.stat().st_size,
    )
    return dict(body, mac=signature(body, key))


def authenticate(offer, scope, key):
    body = dict(offer)
    mac = body.pop("mac", None)
    if (
        not isinstance(mac, str)
        or not hmac.compare_digest(signature(body, key), mac)
        or body.get("schema") != 1
        or body.get("scope") != scope.key
        or not all(
            type(body.get(k)) == int and 0 < body[k] <= LIMIT for k in ("wire", "size")
        )
    ):
        raise ValueError("Wrong prepared prefix or signature")
    return (body["wire"] + MIB - 1) // MIB


class PrefixPool:
    """A separate, bounded LRU. Readers share a pin while eviction needs exclusive access."""

    def __init__(self, root, key, verify, *, budget, floor):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, exist_ok=True)
        private(self.root, True)
        if budget <= 0 or floor < 0 or not callable(verify):
            raise ValueError("Invalid pool")
        self.budget, self.floor, self.key, self.verify = budget, floor, key, verify

    @contextlib.contextmanager
    def lock(self, mode):
        fd = os.open(self.root, os.O_NOFOLLOW | os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, mode)
            yield fd
        finally:
            os.close(fd)

    def candidate(self, scope):
        return self.root / (scope.key + ".side")

    def make_room(self, size):
        files = sorted(self.root.glob("*.side"), key=lambda f: private(f).st_mtime_ns)
        used = sum(private(f).st_size for f in files)
        if size > self.budget:
            raise ValueError("Insufficient prefix capacity")
        while (
            used + size > self.budget
            or shutil.disk_usage(self.root).free < self.floor + size
        ):
            if not files:
                raise ValueError("Insufficient disk headroom")
            oldest = files.pop(0)
            used -= private(oldest).st_size
            oldest.unlink()

    def install(self, base, delta, scope, offer, *, max_cc, cancelled):
        quote = authenticate(offer, scope, self.key)
        if type(max_cc) != int or max_cc < quote or cancelled():
            raise ValueError("Preparation transfer cancelled or over quote")
        with self.lock(fcntl.LOCK_EX) as fd:
            private(base)
            dest = self.candidate(scope)
            if dest.exists():
                private(dest)
                if digest(dest) != offer["sha"]:
                    raise ValueError("Conflicting side receipt")
                scope.verify(base, dest)
                return dict(scope=scope.key, sha=offer["sha"], bytes=0, transfer_cc=0)
            if (
                private(delta).st_size != offer["wire"]
                or digest(delta) != offer["payload"]
                or digest(base) != scope.parent_sha
                or cancelled()
            ):
                raise ValueError("Stale or corrupt delivery")
            self.make_room(offer["size"])
            with tempfile.TemporaryDirectory(dir=self.root) as tmp:
                path = Path(tmp) / "prepared"
                ranges.restore(base, delta, path)
                path.chmod(0o600)
                if (
                    private(path).st_size != offer["size"]
                    or digest(path) != offer["sha"]
                ):
                    raise ValueError("Rebuilt bytes differ")
                scope.verify(base, path)
                self.verify(path, scope.profile, len(tokens(path)) // 4)
                if cancelled():
                    raise ValueError("Delivery cancelled")
                with path.open("rb") as f:
                    os.fsync(f.fileno())
                os.replace(path, dest)
                os.fsync(fd)
            return dict(
                scope=scope.key,
                sha=offer["sha"],
                bytes=offer["wire"],
                transfer_cc=quote,
            )

    @contextlib.contextmanager
    def pin(self, base, scope, offer):
        authenticate(offer, scope, self.key)
        with self.lock(fcntl.LOCK_SH):
            path = self.candidate(scope)
            private(base)
            if private(path).st_size != offer["size"] or digest(path) != offer["sha"]:
                raise ValueError("Stale prepared file")
            scope.verify(base, path)
            now = time.time_ns()
            os.utime(path, ns=(now, now))
            yield path

    def clear(self):
        with self.lock(fcntl.LOCK_EX) as fd:
            for path in self.root.glob("*.side"):
                private(path)
                path.unlink()
            os.fsync(fd)
