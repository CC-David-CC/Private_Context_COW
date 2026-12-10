"""Check cancellation inside the patched Strata terminal's local worker queue."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terminal", type=Path, help="Terminal root with terminal-tip.patch applied")
    root = parser.parse_args().terminal.resolve()
    sys.path.insert(0, str(root))
    from serve import server, worker_meter

    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        tok = server.ByteTokenizer()
        engine = server.MockEngine(tok, "ok", max_context=8192)
        service = server.Service(engine, tok, server.ChatTemplate(root / "serve/chat_template.jinja"))
        meter = worker_meter.PaidMeter(folder, b"fixture", "fixture", "job")
        meter.slot, meter.execution, meter.last_snapshot = "slot", "attempt", 0
        cancel = threading.Event()
        cancel._pcc_meter = meter
        events, errors = [], []

        def request():
            try:
                events.extend(service.run([1, 2], False, None, 12, {}, cancel))
                meter.close("", "cancel", cancel.is_set())
            except Exception as exc:
                errors.append(exc)

        with closing(worker_meter.paid_db(folder)) as db, db:
            db.execute("INSERT INTO execution VALUES (?,?,?,?,?,?)",
                       ("job", "attempt", "fixture", "active", "{}", 0))
        with patch.object(server, "QUEUE_BEAT_S", 0.02), service.fifo:
            work = threading.Thread(target=request)
            work.start()
            try:
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    with service.status_lock:
                        if any(r["state"] == "queued" for r in service.terminal_requests.values()):
                            break
                    if errors:
                        raise errors[0]
                    time.sleep(0.01)
                else:
                    raise AssertionError("Request never entered the worker's queue")
            finally:
                cancel.set()
                work.join(5)
        if errors:
            raise errors[0]
        assert not work.is_alive() and any(k == "done" for k, _ in events)
        with closing(worker_meter.paid_db(folder)) as db:
            state, raw = db.execute("SELECT state,receipt FROM execution WHERE job='job'").fetchone()
        receipt = json.loads(raw)
        assert state == "ready" and receipt["outcome"] == "cancelled", receipt
        assert not any(receipt["counters"].values()), receipt
        assert receipt.get("final_counts", True) and not receipt["native_request"], receipt
        print("Cancellation while waiting for the native slot has complete zero usage.")


if __name__ == "__main__":
    os.umask(0o077)
    main()
