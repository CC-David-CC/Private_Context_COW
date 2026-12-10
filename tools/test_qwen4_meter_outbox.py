"""Offline regressions for the Q4 worker's durable usage outbox."""
from contextlib import closing
from http.client import RemoteDisconnected
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/qwen4_q4"))
import worker_meter


class ReceiptDelivery(unittest.TestCase):
    def test_restarts_after_the_gateway_commits_before_acknowledging(self):
        receipt = dict(request="request-1", execution="attempt-1", slot="cpu-1", outcome="stop",
                       native_instance="instance-1", native_request="native-1", single_leg=True,
                       counters=dict(resident=6, host_ram=5, local_disk=0, evaluated=9, accepted=2, unknown=0))
        deliveries = []

        def gateway(operation, payload, key):
            self.assertEqual(operation, "receipt")
            self.assertEqual(payload, receipt)
            deliveries.append(worker_meter.sign(key, operation, payload))
            if len(deliveries) == 1:
                raise RemoteDisconnected("Receipt accepted before the connection closed")
            return {"acknowledged": True}

        def stored(db):
            return db.execute("SELECT state,receipt FROM execution WHERE job=?", (receipt["request"],)).fetchone()

        raw = json.dumps(receipt)
        with tempfile.TemporaryDirectory() as root, patch.object(worker_meter, "control", gateway):
            folder = Path(root)
            with closing(worker_meter.paid_db(folder)) as db, patch.object(worker_meter.time, "time", return_value=1000):
                with db:
                    db.execute("INSERT INTO execution VALUES (?,?,?,?,?,?)",
                               (receipt['request'], receipt['execution'], receipt['native_instance'], 'ready', raw, 900))
                self.assertEqual(worker_meter.deliver_ready(db, b"test"), 1)
                self.assertEqual(stored(db), ("ready", raw))
            with closing(worker_meter.paid_db(folder)) as restarted, patch.object(worker_meter.time, "time", return_value=1010):
                worker_meter.recover_active(restarted)
                self.assertEqual(worker_meter.deliver_ready(restarted, b"test"), 1)
                self.assertEqual(stored(restarted), ("sent", raw))
                self.assertEqual(worker_meter.deliver_ready(restarted, b"test"), 0)
        self.assertEqual(len(deliveries), 2)
        self.assertEqual(deliveries[0], deliveries[1])

    def test_native_start_needs_a_measured_read_boundary(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            meter = worker_meter.PaidMeter(folder, b"test", "example-gpu", "request-1")
            meter.slot = "slot-1"
            meter.execution = "attempt-1"
            meter.last_snapshot = 0
            meter.begin_native("native-1")
            self.assertIs(meter.receipt("interrupted").get("final_counts"), False)
            meter.resume("cold", 0)
            meter.progress(12)
            receipt = meter.receipt("cancelled")
            self.assertTrue(receipt.get("final_counts", True))
            self.assertEqual(receipt["counters"]["evaluated"], 12)
            self.assertEqual(receipt["native_request"], "native-1")

    def test_delayed_batch_does_not_block_later_receipts(self):
        with tempfile.TemporaryDirectory() as root:
            db = worker_meter.paid_db(Path(root))
            self.addCleanup(db.close)
            for n in range(103):
                job = f"request-{n:03d}"
                db.execute("INSERT INTO execution VALUES (?,?,?,?,?,?)",
                           (job, job, "previous-process", "ready", json.dumps({"n": n}), 10+n))
            db.commit()
            def receive(operation, value, key):
                if value["n"] < 100:
                    raise OSError("Prior delivery is unavailable")
                return {"acknowledged": True}
            with patch.object(worker_meter, "control", receive), patch.object(worker_meter.time,"time",return_value=1000):
                self.assertEqual(worker_meter.deliver_ready(db, b"test"), 100)
                self.assertEqual(worker_meter.deliver_ready(db, b"test"), 3)
                self.assertEqual(worker_meter.deliver_ready(db, b"test"), 0)
            self.assertEqual(dict(db.execute("SELECT state,count(*) FROM execution GROUP BY state")),
                             {"ready": 100, "sent": 3})
            with patch.object(worker_meter, "control", return_value={"acknowledged":True}), \
                 patch.object(worker_meter.time, "time", return_value=1004):
                self.assertEqual(worker_meter.deliver_ready(db, b"test"), 100)
            self.assertEqual(db.execute("SELECT count(*) FROM execution WHERE state='sent'").fetchone()[0], 103)


if __name__ == "__main__":
    unittest.main()
