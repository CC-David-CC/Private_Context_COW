"""Thread-local automatic snapshots. Worker secret and directory stay on the worker."""
import fcntl
import hmac
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
from contextlib import closing

from .worker_meter import configuration, sign

HEX = re.compile("[0-9a-f]{64}")


def catalog(folder):
    db = sqlite3.connect(folder / "cache-index.sqlite", timeout=1)
    db.execute("""CREATE TABLE IF NOT EXISTS copy(
        scope TEXT, kind TEXT, content TEXT, tokens INTEGER, PRIMARY KEY(scope,kind))""")
    return db


def remember(folder, scope, kind, content, tokens):
    with closing(catalog(folder)) as db, db:
        db.execute("INSERT OR REPLACE INTO copy VALUES (?,?,?,?)", (scope, kind, content, tokens))


def inspect(folder, directory, scope, expected):
    """Only delete an exact automatic file under the engine's own eviction lock."""
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        # Slot readers can share a pool. Only save, eviction and clear mutate files.
        lock = fcntl.LOCK_EX if expected else fcntl.LOCK_SH
        fcntl.flock(fd, lock | fcntl.LOCK_NB)
        with closing(catalog(folder)) as db, db:
            rows = dict((kind, (content, tokens)) for kind, content, tokens in
                        db.execute("SELECT kind,content,tokens FROM copy WHERE scope=?", (scope,)))
            result = {}
            for kind in ("named", "automatic"):
                content, tokens = rows.get(kind, (scope if kind == "automatic" else None, 0))
                if not content:
                    continue
                if not HEX.fullmatch(content) or (kind == "automatic") != (content == scope):
                    raise ValueError("Invalid cache index")
                name = content + ".slot"
                try:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    db.execute("DELETE FROM copy WHERE scope=? AND kind=?", (scope, kind))
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
                    raise ValueError("Not a private checkpoint")
                stamp = f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
                result[kind] = dict(bytes=info.st_size, tokens=tokens, version=stamp)
            if expected:
                if result.get("automatic", {}).get("version") != expected:
                    raise ValueError("Cache changed")
                os.unlink(scope + ".slot", dir_fd=fd)
                os.fsync(fd)
                db.execute("DELETE FROM copy WHERE scope=? AND kind='automatic'", (scope,))
                result["removed"] = result.pop("automatic")["bytes"]
            return result
    finally:
        os.close(fd)


def control(handler):
    handler.close_connection = True
    try:
        folder, _ = configuration()
        directory = os.environ.get("PCC_CHECKPOINT_DIRECTORY")
        if not folder or not directory:
            return handler._json(404, {})
        secret = (folder / "key").read_bytes()
        raw = handler.headers.get("PCC-Cache", "")
        mac = handler.headers.get("PCC-Signature", "")
        if len(raw) > 400 or not HEX.fullmatch(mac) or not hmac.compare_digest(
                mac, sign(secret, "cache-v1", raw)):
            return handler._json(403, {})
        timestamp, nonce, scope, expected = raw.split("/")
        if abs(int(timestamp) - time.time()) > 15 or not HEX.fullmatch(scope):
            return handler._json(403, {})
        row = inspect(folder, Path(directory), scope, expected)
        signature = sign(secret, "cache-reply-v1", [raw, row])
    except (OSError, ValueError, sqlite3.Error):
        return handler._json(409, {})
    return handler._json(200, {"result": row, "signature": signature})
