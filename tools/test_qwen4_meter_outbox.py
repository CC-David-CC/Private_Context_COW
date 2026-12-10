"""Offline regressions for the Q4 worker's durable usage outbox."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/qwen4_q4"))
import worker_meter


class ReceiptDelivery(unittest.TestCase):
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
