"""Host-local spending authorizations and signed delivery for an instrumented native worker."""

import argparse
from contextlib import closing
import errno
import fcntl
import http.client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
import socketserver
import stat
import struct
import sys
import threading
import time

import worker_meter as meter


def process_identity(pid):
    try:
        # comm can contain parentheses and spaces. starttime is field 22.
        start = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None
    return f"{Path('/proc/sys/kernel/random/boot_id').read_text().strip()}/{pid}/{start}"


def initialize(folder):
    with closing(meter.paid_db(folder)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS native_claim(
            attempt TEXT PRIMARY KEY, job TEXT NOT NULL, pid INTEGER NOT NULL, process TEXT NOT NULL)""")


def consume(folder, spool):
    with closing(meter.paid_db(folder)) as db:
        rows = db.execute("""SELECT n.attempt,n.job,n.pid,n.process,e.state,e.receipt
            FROM native_claim n LEFT JOIN execution e ON e.attempt=n.attempt AND e.job=n.job""").fetchall()
        for row in rows:
            try:
                consume_one(db, spool, *row)
            except (OSError, ValueError, KeyError, meter.sqlite3.Error) as err:
                print(f"Native receipt {row[0]}: {type(err).__name__}", file=sys.stderr, flush=True)


def consume_one(db, spool, attempt, job, pid, process, state, raw):
    file = spool / attempt
    alive = process_identity(pid) == process
    if state is None and alive:
        return
    if state != "active":
        # A denial removes its claim in the request handler. A crash
        # between the last commit and unlink is safe to finish here.
        with db:
            db.execute("DELETE FROM native_claim WHERE attempt=?", (attempt,))
        file.unlink(missing_ok=True)
        return
    receipt = json.loads(raw)
    terminal = False
    try:
        data = json.loads(file.read_bytes())
    except FileNotFoundError:
        if alive:
            return
    else:
        if data.get("execution") != attempt:
            raise ValueError("Native usage journal belongs to a different execution")
        counts = data["counters"]
        if set(counts) != {
            "resident",
            "host_ram",
            "local_disk",
            "evaluated",
            "accepted",
            "unknown",
        } or any(
            type(v) is not int or not 0 <= v <= (32768 if k == "accepted" else 400000)
            for k, v in counts.items()
        ):
            raise ValueError("Invalid native usage counters")
        receipt.update(counters=counts, outcome=data["outcome"])
        terminal = data["terminal"] is True
    if not alive and not terminal:
        receipt.update(outcome="interrupted", final_counts=False, execution_retired=True)
        terminal = True
    value = json.dumps(receipt)
    if not terminal and value == raw:
        return
    with db:
        db.execute(
            "UPDATE execution SET state=?,receipt=?,updated=? "
            "WHERE job=? AND attempt=? AND state='active'",
            ("ready" if terminal else "active", value, int(time.time()), job, attempt),
        )
    if terminal:
        file.unlink(missing_ok=True)
        meter._pump_wake.set()


class LocalServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class Authorize(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/authorize":
            return self.reply(404, {})
        phase = "read"
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 16384:
                raise ValueError("Invalid request length")
            data = json.loads(self.rfile.read(length))
            pid, uid, _ = struct.unpack(
                "3i", self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )
            if uid != os.getuid():
                return self.reply(403, {})
            identity = process_identity(pid)
            binding = data["binding"]
            if (
                not identity
                or not isinstance(data["native"], str)
                or not 1 <= len(data["native"]) <= 128
                or type(data["inputs"]) is not int
                or type(data["outputs"]) is not int
                or not isinstance(binding, str)
                or not binding.startswith(meter.PAID_PREFIX)
            ):
                raise ValueError("Invalid native request")
            phase = "binding"
            work = meter.attach({"prompt_cache_key": binding})
            work.native_request = data["native"]
            work.native_instance = identity
            with closing(meter.paid_db(work.folder)) as db, db:
                db.execute(
                    "INSERT INTO native_claim VALUES (?,?,?,?)",
                    (work.execution, work.job, pid, identity),
                )
            try:
                phase = "reserve"
                work.authorize(data["inputs"], data["outputs"])
            except (meter.InsufficientCredit, meter.DuplicateExecution, ValueError):
                with closing(meter.paid_db(work.folder)) as db, db:
                    db.execute("DELETE FROM native_claim WHERE attempt=?", (work.execution,))
                raise
            self.reply(200, {"execution": work.execution})
        except meter.InsufficientCredit:
            self.reply(402, {})
        except meter.DuplicateExecution:
            self.reply(409, {})
        except (KeyError, TypeError, ValueError) as error:
            print(
                f"Native authorization {phase}: {type(error).__name__}", file=sys.stderr, flush=True
            )
            self.reply(400, {})
        except (OSError, http.client.HTTPException, meter.sqlite3.Error) as error:
            print(
                f"Native authorization {phase}: {type(error).__name__}", file=sys.stderr, flush=True
            )
            self.reply(503, {})

    def reply(self, status, body):
        raw = json.dumps(body).encode()
        if status != 200:
            print(f"Native authorization status {status}", file=sys.stderr, flush=True)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    options = parser.parse_args()
    os.umask(0o077)
    folder, _ = meter.configuration()
    if not folder:
        parser.error(
            "Set PCC_METER_DIRECTORY, PCC_METER_TIER, PCC_METER_SLOT and PCC_METER_CONTROL_URL"
        )
    options.journal.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = options.socket.with_name(options.socket.name + ".lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if options.socket.exists():
        fields = options.socket.lstat()
        if not stat.S_ISSOCK(fields.st_mode) or fields.st_uid != os.getuid():
            raise ValueError("Expected an owned Unix socket")
        with socket.socket(socket.AF_UNIX) as conn:
            code = conn.connect_ex(str(options.socket))
        if code != errno.ECONNREFUSED:
            raise RuntimeError("Native usage socket is already serving")
        options.socket.unlink()
    initialize(folder)
    consume(folder, options.journal)
    meter.start_outbox(folder, (folder / "key").read_bytes(), recover_process=False)
    server = LocalServer(str(options.socket), Authorize)

    def follow():
        while True:
            try:
                consume(folder, options.journal)
            except (OSError, ValueError, meter.sqlite3.Error) as err:
                print(f"Native receipt scan: {type(err).__name__}", file=sys.stderr, flush=True)
            time.sleep(0.25)

    threading.Thread(target=follow, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        options.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
