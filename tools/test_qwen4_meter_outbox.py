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


class ContinuationReceipts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def start(self):
        meter = worker_meter.PaidMeter(self.folder, b"fixture", "fixture", "job")
        meter.slot, meter.execution, meter.max_output, meter.last_snapshot = "slot", "attempt", 100, 0
        meter.begin_native("native")
        meter.begin_pass(1, 10, 0, None)
        meter.resume("resident", 2)
        for _ in range(4):
            meter.accepted_token(10)
        return meter

    def test_multiple_appends_exclude_inserted_tokens_and_a_discarded_stop(self):
        meter = self.start()
        meter.begin_pass(2, 16, 6, ("budget", 4, 2, 0))
        meter.resume("host_ram", 16)
        meter.progress(16)
        for _ in range(3):
            meter.accepted_token(10)
        meter.begin_pass(3, 23, 14, ("tool_choice", 2, 5, 1))
        meter.accepted_token(10)
        self.assertNotIn("append_only", meter.receipt("interrupted"))
        meter.seal_output(15)
        receipt = meter.receipt("stop")
        self.assertFalse(receipt["single_leg"])
        self.assertEqual(receipt["counters"], dict(resident=2, evaluated=8, accepted=7,
                                                    local_disk=0, host_ram=0, unknown=0))
        self.assertEqual(receipt["append_only"]["reported"], 15)
        self.assertEqual(receipt["append_only"]["tail"], 1)

    def test_missing_or_inconsistent_transition_stays_unverified(self):
        for number, prompt, used, transition in (
            (2, 16, 6, None),
            (2, 16, 6, ("retry", 4, 2, 0)),
            (2, 16, 6, ("budget", 3, 2, 1)),
            (3, 16, 6, ("budget", 4, 2, 0)),
            (2, 15, 6, ("tool_choice", 4, 2, 0)),
            (2, 16, 7, ("tool_choice", 4, 2, 0)),
            (2, 16, 6, ("tool_choice", 4, 2, 1)),
        ):
            with self.subTest(transition=transition, number=number, prompt=prompt, used=used):
                meter = self.start()
                meter.begin_pass(number, prompt, used, transition)
                meter.accepted_token(10)
                meter.seal_output(7)
                receipt = meter.receipt("stop")
                self.assertNotIn("append_only", receipt)
                self.assertFalse(receipt["single_leg"])
                self.assertEqual(receipt["counters"]["accepted"], 0)

    def test_terminal_count_mismatch_or_missing_input_stays_unverified(self):
        for reason in ("over", "under", "limit", "incomplete", "other"):
            meter = self.start()
            meter.begin_pass(2, 16, 6, ("tool_choice", 4, 2, 0))
            meter.accepted_token(10)
            if reason == "limit":
                meter.max_output = 6
            if reason == "incomplete":
                meter.prefix = None
            if reason == "other":
                meter.begin_pass(3, 20, 7, None)
            meter.seal_output({"over": 8, "under": 6}.get(reason, 7))
            self.assertNotIn("append_only", meter.receipt("stop"))

    def test_persisted_cancellation_survives_restart_with_exact_output(self):
        meter = self.start()
        with closing(worker_meter.paid_db(self.folder)) as db, db:
            db.execute("INSERT INTO execution VALUES (?,?,?,?,?,?)",
                       ("job", "attempt", "old", "active", "{}", 0))
        meter.begin_pass(2, 16, 6, ("budget", 4, 2, 0))
        meter.accepted_token(10)
        meter.seal_output(7)
        meter.close("native", "cancel", True)
        with closing(worker_meter.paid_db(self.folder)) as db:
            worker_meter.recover_active(db)
            state, raw = db.execute("SELECT state,receipt FROM execution").fetchone()
        self.assertEqual(state, "ready")
        observed = json.loads(raw)
        self.assertEqual(observed["outcome"], "cancelled")
        self.assertEqual(observed["counters"]["accepted"], 5)
        self.assertEqual(observed["append_only"]["reported"], 7)


class OutputAllowance(unittest.TestCase):
    def request(self, reply, requested=399990):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        meter = worker_meter.PaidMeter(Path(folder.name), b"fixture", "fixture", "job")
        meter.slot, meter.execution, meter.max_output = "slot", "attempt", requested
        meter.granted, meter.last_snapshot = False, 0
        with patch.object(worker_meter, "start_outbox"), patch.object(
                worker_meter, "control", return_value=dict(granted=True, **reply)) as control:
            meter.authorize(10, requested)
        self.assertEqual(control.call_count, 1)
        self.assertTrue(meter.granted)
        return meter

    def test_authorized_window_and_legacy_grants(self):
        self.assertEqual(self.request({"granted_outputs": 399990}).max_output, 399990)
        self.assertEqual(self.request({"granted_outputs": 6000}).max_output, 6000)
        self.assertEqual(self.request({}, 32768).max_output, 32768)
        with self.assertRaises(ValueError):
            self.request({}, 32769)

    def test_no_generation_on_an_invalid_allowance(self):
        for allowance in (True, 0, -1, None, "256", 399991):
            with self.subTest(allowance=allowance), self.assertRaises(ValueError):
                self.request({"granted_outputs": allowance})
        with self.assertRaises(ValueError):
            self.request({"granted_outputs": 16}, 399991)

    def test_an_append_cannot_claim_more_than_the_reduced_grant(self):
        for grant in (6, 7):
            with self.subTest(grant=grant):
                meter = self.request({"granted_outputs": grant})
                meter.begin_native("native")
                meter.begin_pass(1, 10, 0, None)
                meter.resume("resident", 0)
                for _ in range(4):
                    meter.accepted_token(10)
                meter.begin_pass(2, 16, 6, ("tool_choice", 4, 2, 0))
                meter.accepted_token(10)
                meter.seal_output(7)
                receipt = meter.receipt("stop")
                self.assertEqual("append_only" in receipt, grant == 7)
                self.assertEqual(receipt["counters"]["accepted"], 5 if grant == 7 else 0)


class ReceiptDelivery(unittest.TestCase):
    def test_live_owner_prevents_another_service_from_retiring_its_executions(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            with closing(worker_meter.sqlite3.connect(folder / "outbox-owner.sqlite")) as owner:
                owner.execute("BEGIN EXCLUSIVE")
                with patch.object(worker_meter, "recover_active") as recover:
                    with self.assertRaises(worker_meter.sqlite3.OperationalError):
                        worker_meter.start_outbox(folder, b"test")
                    recover.assert_not_called()

    def test_only_the_dead_generation_loses_its_incomplete_receipt(self):
        counts = dict(resident=13, evaluated=22, accepted=9, host_ram=0, local_disk=0, unknown=0)
        partial = dict(outcome="interrupted", counters=counts, single_leg=True)
        with tempfile.TemporaryDirectory() as root, closing(worker_meter.paid_db(Path(root))) as db:
            for job, instance, state in (("dead", "old", "active"), ("active", worker_meter._instance, "active"),
                                         ("finished", "old", "ready")):
                db.execute("INSERT INTO execution VALUES (?,?,?,?,?,?)",
                           (job, job, instance, state, json.dumps(partial), 100))
            worker_meter.recover_active(db)
            worker_meter.recover_active(db)
            rows = {job: (state, json.loads(raw)) for job, state, raw in
                    db.execute("SELECT job,state,receipt FROM execution")}
        self.assertEqual(rows["dead"], ("ready", dict(partial, execution_retired=True, final_counts=False)))
        self.assertEqual(rows["active"], ("active", partial))
        self.assertEqual(rows["finished"], ("ready", partial))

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
