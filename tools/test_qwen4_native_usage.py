"""Native authorization, final counters, and recovery across a worker restart."""

from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/qwen4_q4"))
import native_usage_service as service
import worker_meter as meter


class NativeAccounting(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.journal = self.root / "journal"
        self.journal.mkdir()
        self.dispatch = b"d" * 32
        (self.root / "dispatch-key").write_bytes(self.dispatch)
        (self.root / "key").write_bytes(b"w" * 32)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "PCC_METER_DIRECTORY": str(self.root),
                    "PCC_METER_TIER": "example-cpu",
                    "PCC_METER_SLOT": "slot-1",
                },
            )
        )
        self.enterContext(patch.object(meter, "start_outbox"))
        self.control = self.enterContext(
            patch.object(meter, "control", return_value={"granted": True})
        )
        self.db = self.enterContext(closing(meter.paid_db(self.root)))
        service.initialize(self.root)
        self.socket = str(self.root / "service.sock")
        server = service.LocalServer(self.socket, service.Authorize)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def grant(self, inner=""):
        job = str(uuid4())
        signature = meter.sign(self.dispatch, "run-v2", [job, 8, inner])
        binding = f"{meter.PAID_PREFIX}{job}.8.{signature}.{inner}"
        with closing(HTTPConnection("localhost", timeout=2)) as client:
            client.sock = socket.socket(socket.AF_UNIX)
            client.sock.connect(self.socket)
            body = json.dumps(dict(binding=binding, native="native-1", inputs=15, outputs=8))
            client.request(
                "POST", "/authorize", body=body, headers={"Content-Type": "application/json"}
            )
            response = client.getresponse()
            data = json.load(response)
            return job, response.status, data

    def state(self, job):
        state, raw = self.db.execute(
            "SELECT state,receipt FROM execution WHERE job=?", (job,)
        ).fetchone()
        return state, json.loads(raw)

    def journal_entry(self, attempt, terminal):
        counts = dict(resident=3, host_ram=0, local_disk=0, evaluated=12, accepted=2, unknown=0)
        data = dict(
            execution=attempt,
            counters=counts,
            outcome="stop" if terminal else "interrupted",
            terminal=terminal,
        )
        (self.journal / attempt).write_text(json.dumps(data))

    def test_client_without_cache_key_and_final_delivery_after_restart(self):
        job, status, granted = self.grant()
        self.assertEqual(status, 200)
        self.journal_entry(granted["execution"], True)
        with patch.object(service, "process_identity", return_value=None):
            service.consume(self.root, self.journal)
            service.consume(self.root, self.journal)
        state, receipt = self.state(job)
        self.assertEqual(
            (state, receipt["outcome"], receipt["counters"]["accepted"]), ("ready", "stop", 2)
        )
        self.assertTrue(receipt.get("final_counts", True))
        self.assertEqual(receipt["native_instance"], service.process_identity(os.getpid()))
        self.assertEqual(self.db.execute("SELECT count(*) FROM native_claim").fetchone()[0], 0)

    def test_checkpoint_stays_active_until_native_death(self):
        job, status, granted = self.grant("conversation-tip")
        self.assertEqual(status, 200)
        self.journal_entry(granted["execution"], False)
        service.consume(self.root, self.journal)
        self.assertEqual(self.state(job)[0], "active")
        with patch.object(service, "process_identity", return_value=None):
            service.consume(self.root, self.journal)
        state, receipt = self.state(job)
        self.assertEqual(
            (state, receipt["outcome"], receipt["counters"]["accepted"]),
            ("ready", "interrupted", 2),
        )
        self.assertIs(receipt["final_counts"], False)

    def test_denied_grant_never_produces_an_execution(self):
        self.control.return_value = {"granted": False, "reason": "insufficient_cc"}
        _, status, _ = self.grant()
        self.assertEqual(status, 402)
        self.assertEqual(self.db.execute("SELECT count(*) FROM execution").fetchone()[0], 0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM native_claim").fetchone()[0], 0)

    def test_pcc_restart_preserves_final_receipt_and_flags_partial(self):
        a, _, _ = self.grant()
        b, _, _ = self.grant()
        with self.db:
            self.db.execute("UPDATE execution SET instance='previous-process'")
            self.db.execute("UPDATE execution SET state='ready' WHERE job=?", (b,))
            complete = self.state(b)
            meter.recover_active(self.db)
        self.assertEqual(self.state(b), complete)
        self.assertEqual(self.state(a)[0], "ready")
        self.assertIs(self.state(a)[1]["final_counts"], False)


if __name__ == "__main__":
    unittest.main()
