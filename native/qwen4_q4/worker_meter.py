"""Request-bound Q4 usage receipts for a private gateway. Contains no conversation text."""
import hashlib
import hmac
import http.client
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

PREFIX = "pcc-meter-v1."
PAID_PREFIX = "pcc-meter-v2."
SOURCES = {"resident", "host_ram", "local_disk", "cold", "unknown"}


def sign(key, purpose, value):
    message = json.dumps([purpose, value], separators=(",", ":"), sort_keys=True).encode()
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def configuration():
    folder = os.environ.get("PCC_METER_DIRECTORY")
    return (Path(folder), os.environ["PCC_METER_TIER"]) if folder else (None, None)


def db_connection(folder):
    db = sqlite3.connect(folder/"usage.sqlite", timeout=4)
    db.execute("""CREATE TABLE IF NOT EXISTS receipts
        (request TEXT PRIMARY KEY, created INTEGER NOT NULL, value TEXT NOT NULL)""")
    return db


def attach(req):
    """Unwrap an authenticated gateway id while retaining its original cache key."""
    envelope = req.get("prompt_cache_key")
    if isinstance(envelope, str) and envelope.startswith(PAID_PREFIX):
        return PaidMeter.from_request(req, envelope[len(PAID_PREFIX):])
    if not isinstance(envelope, str) or not envelope.startswith(PREFIX):
        return None
    folder, tier = configuration()
    if not folder:
        raise ValueError("Metering is unavailable on this worker")
    fields = envelope[len(PREFIX):].split(".", 2)
    if len(fields) != 3:
        raise ValueError("Invalid meter binding")
    job, signature, inner = fields
    key = (folder/"key").read_bytes()
    if str(uuid.UUID(job)) != job or not hmac.compare_digest(signature, sign(key, "run", [tier, job, inner])):
        raise ValueError("Invalid meter binding")
    if inner:
        req["prompt_cache_key"] = inner
    else:
        req.pop("prompt_cache_key")
    return Meter(folder, key, tier, job)


def lookup(job, signature):
    folder, tier = configuration()
    if not folder or not re.fullmatch(r"[0-9a-f-]{36}", job):
        return None
    key = (folder/"key").read_bytes()
    if not hmac.compare_digest(signature, sign(key, "get", [tier, job])):
        return None
    db = db_connection(folder)
    try:
        found = db.execute("SELECT value FROM receipts WHERE request=?", (job,)).fetchone()
        return json.loads(found[0]) if found else None
    finally:
        db.close()


class Meter:
    def __init__(self, folder, key, tier, job):
        self.folder, self.key, self.tier, self.job = folder, key, tier, job
        self.prefix = None
        self.source = "unknown"
        self.restored = None
        self.fresh = self.accepted = 0
        self.first_pass = True
        self.finished = False

    def resume(self, source, count):
        if self.first_pass and source in SOURCES and count >= 0:
            self.source, self.prefix = source, count
            if self.restored is not None and source == "resident" and count:
                self.source = "local_disk" if count <= self.restored else "unknown"

    def progress(self, absolute):
        if self.first_pass and self.prefix is not None:
            self.fresh = max(self.fresh, absolute - self.prefix)

    def accepted_token(self, total):
        if self.first_pass:
            # A generated token establishes that the initial prefill finished.
            self.progress(total)
            self.accepted += 1

    def counts(self):
        counts = dict(resident=0, host_ram=0, local_disk=0, evaluated=self.fresh,
                      accepted=self.accepted, unknown=0)
        if self.prefix:
            counts[self.source if self.source != "cold" else "unknown"] = self.prefix
        # A multi-leg parser recovery can retract or replace its earlier text.
        # Its accepted-output total is unavailable from the single-leg witness.
        if not self.first_pass:
            counts["accepted"] = 0
        return counts

    def close(self, worker_id, finish, cancelled):
        if self.finished:
            return
        body = dict(v=1, request=self.job, worker=worker_id, tier=self.tier,
                    outcome="cancelled" if cancelled or finish in ("cancel","disconnect") else finish,
                    counters=self.counts(), single_leg=self.first_pass)
        envelope = dict(body=body, signature=sign(self.key, "receipt", body))
        db = db_connection(self.folder)
        try:
            with db:
                # A given gateway job can produce at most one final receipt.
                # The first execution owns it, including after a router retry.
                db.execute("INSERT INTO receipts VALUES (?,?,?) ON CONFLICT(request) DO NOTHING",
                           (self.job, int(time.time()), json.dumps(envelope, separators=(",", ":"))))
                db.execute("DELETE FROM receipts WHERE rowid IN (SELECT rowid FROM receipts WHERE created<? LIMIT 100)",
                           (int(time.time()) - 30*86400,))
        finally:
            db.close()
        self.finished = True


class InsufficientCredit(Exception):
    pass


class DuplicateExecution(Exception):
    pass


def control(operation, body, key):
    dest = urlsplit(os.environ["PCC_METER_CONTROL_URL"])
    if dest.scheme == "https":
        connect = http.client.HTTPSConnection
    elif dest.scheme == "http" and dest.hostname in ("127.0.0.1","::1"):
        connect = http.client.HTTPConnection
    else:
        raise ValueError("A remote worker meter requires TLS")
    connection = connect(dest.hostname,dest.port,timeout=4)
    try:
        connection.request("POST",dest.path.rstrip("/")+"/"+operation,
                           body=json.dumps(body,separators=(",",":")).encode(),
                           headers={"Content-Type":"application/json","X-Worker-Signature":sign(key,operation,body)})
        response = connection.getresponse()
        data = response.read(8193)
        if response.status == 409:
            raise DuplicateExecution("Meter grant is closed or has another owner")
        if response.status != 200 or len(data) > 8192:
            raise OSError(f"Meter service returned {response.status}")
        reply = json.loads(data)
        if not isinstance(reply, dict):
            raise ValueError("Invalid response from meter service")
        return reply
    finally:
        connection.close()


_instance = uuid.uuid4().hex
_pump_lock = threading.Lock()
_pump_wake = threading.Event()
_pump_started = False
_outbox_owner = None


def paid_db(folder):
    db = sqlite3.connect(folder/"paid.sqlite",timeout=4)
    db.execute("""CREATE TABLE IF NOT EXISTS execution(
        job TEXT PRIMARY KEY, attempt TEXT NOT NULL, instance TEXT NOT NULL, state TEXT NOT NULL,
        receipt TEXT NOT NULL, updated INTEGER NOT NULL)""")
    return db


def deliver_ready(db, key, *, batch=100):
    now = int(time.time())
    rows = db.execute("SELECT job,receipt FROM execution WHERE state='ready' AND updated<=? "
                      "ORDER BY updated,job LIMIT ?", (now, batch)).fetchall()
    for job, raw in rows:
        try:
            response = control("receipt", json.loads(raw), key)
            acknowledged = response.get("acknowledged") is True
        except (OSError, ValueError, http.client.HTTPException, DuplicateExecution):
            acknowledged = False
        # Move a delayed receipt behind other eligible jobs. It keeps its
        # original counters and survives a restart until the gateway takes it.
        when = int(time.time()) + (0 if acknowledged else 4)
        with db:
            db.execute("UPDATE execution SET state=?,updated=? WHERE job=? AND state='ready'",
                       ("sent" if acknowledged else "ready", when, job))
    with db:
        db.execute("DELETE FROM execution WHERE state='sent' AND updated<?", (now - 30*86400,))
    return len(rows)


def recover_active(db):
    # Only the previous process's periodic checkpoints survived. They are a
    # lower bound. A terminal receipt already waiting for delivery is exact.
    for job, raw in db.execute("SELECT job,receipt FROM execution WHERE instance<>? AND state='active'",
                               (_instance,)).fetchall():
        receipt = json.loads(raw)
        receipt.update(outcome="interrupted", final_counts=False, execution_retired=True)
        db.execute("UPDATE execution SET state='ready',receipt=? WHERE job=? AND state='active'",
                   (json.dumps(receipt),job))


def start_outbox(folder, key, *, recover_process=True):
    """Retry durable receipts independently of the model slot and HTTP client."""
    global _pump_started, _outbox_owner
    with _pump_lock:
        if _pump_started:
            return
        # Hold a process-lifetime lock on a separate local SQLite file. A
        # second service cannot declare the first service's executions dead.
        owner = sqlite3.connect(folder / "outbox-owner.sqlite", timeout=0)
        try:
            owner.execute("BEGIN EXCLUSIVE")
            db = paid_db(folder)
            try:
                with db:
                    db.execute("CREATE INDEX IF NOT EXISTS execution_by_state ON execution(state,updated,job)")
                    if recover_process:
                        recover_active(db)
            finally:
                db.close()
        except BaseException:
            owner.close()
            raise
        _outbox_owner = owner
        def deliver():
            while True:
                try:
                    db = paid_db(folder)
                    try:
                        deliver_ready(db, key)
                    finally:
                        db.close()
                except sqlite3.Error:
                    pass
                _pump_wake.wait(2)
                _pump_wake.clear()
        threading.Thread(target=deliver,name="pcc-usage-outbox",daemon=True).start()
        _pump_started = True


def recover_pending():
    folder, _ = configuration()
    if folder and os.environ.get("PCC_METER_CONTROL_URL"):
        start_outbox(folder,(folder/"key").read_bytes())


class AppendOnlyOutput:
    """Count engine tokens only across explicitly witnessed prompt extensions.

    The serving loop includes its own inserted tokens in its generation budget.
    A held stop can also be consumed without becoming part of the next prompt.
    Neither is accepted output. An unrelated retry invalidates the whole chain.
    """

    def __init__(self, inputs):
        self.inputs = inputs
        self.prompt = inputs
        self.emitted = 0
        self.inserted = 0
        self.steps = []

    def extend(self, number, prompt, reported, emitted, transition):
        if transition is None or number != len(self.steps) + 2 or number > 4:
            return False
        kind, kept, inserted, dropped = transition
        if (kind not in ("tool_choice", "budget") or kept < 0 or inserted < 1
                or dropped not in (0, 1) or (dropped and kind != "tool_choice")
                or emitted - self.emitted != kept + dropped
                or prompt != self.prompt + kept + inserted
                or reported != emitted + self.inserted + inserted):
            return False
        self.steps.append(dict(kind=kind, kept=kept, inserted=inserted, dropped=dropped))
        self.prompt = prompt
        self.emitted = emitted
        self.inserted += inserted
        return True

    def proof(self, reported, emitted):
        if not self.steps or emitted < self.emitted or reported != emitted + self.inserted:
            return None
        return dict(v=1, steps=self.steps.copy(), tail=emitted-self.emitted, reported=reported)


class PaidMeter(Meter):
    _chain = None
    _append_proof = None

    def begin_pass(self, number, prompt, reported, transition):
        if number == 1:
            if self.first_pass and reported == 0 and self.accepted == 0:
                self._chain = AppendOnlyOutput(prompt)
            return
        self.first_pass = False
        if (self._chain is not None and
                not self._chain.extend(number, prompt, reported, self.accepted, transition)):
            self._chain = None

    def seal_output(self, reported):
        # Publish this evidence only at native termination. Active outbox
        # checkpoints remain provisional and can never be used as a final.
        if (not self.first_pass and self._chain is not None and self.prefix is not None
                and self.prefix + self.fresh == self._chain.inputs and reported <= self.max_output):
            self._append_proof = self._chain.proof(reported, self.accepted)

    @classmethod
    def from_request(cls, req, envelope):
        folder, tier = configuration()
        if not folder:
            raise ValueError("Worker metering is not configured")
        fields = envelope.split(".",3)
        if len(fields) != 4:
            raise ValueError("Invalid spending authorization")
        job, amount, signature, inner = fields
        maximum = int(amount)
        if (str(uuid.UUID(job)) != job or str(maximum) != amount or not 1 <= maximum <= 400000
                or not hmac.compare_digest(signature,sign((folder/"dispatch-key").read_bytes(),
                                                         "run-v2",[job,maximum,inner]))):
            raise ValueError("Invalid spending authorization")
        if inner:
            req["prompt_cache_key"] = inner
        else:
            req.pop("prompt_cache_key")
        meter = cls(folder,(folder/"key").read_bytes(),tier,job)
        meter.slot = os.environ["PCC_METER_SLOT"]
        meter.execution = str(uuid.uuid4())
        meter.max_output = maximum
        meter.granted = False
        meter.last_snapshot = 0
        return meter

    def receipt(self, outcome):
        receipt = dict(request=self.job,execution=self.execution,slot=self.slot,
                    native_request=getattr(self, "native_request", None),
                    native_instance=getattr(self, "native_instance", None) or os.environ.get("INVOCATION_ID") or _instance,
                    outcome=outcome,counters=self.counts(),single_leg=self.first_pass)
        if getattr(self,"native_started",False) and self.prefix is None:
            receipt["final_counts"] = False
        if self._append_proof is not None:
            proof = self._append_proof
            receipt["append_only"] = proof
            receipt["counters"]["accepted"] = proof["tail"] + sum(s["kept"] for s in proof["steps"])
        if outcome in ("stop", "length") and hasattr(self, "side_proof"):
            receipt["side_proof"] = self.side_proof
        return receipt

    def authorize(self, inputs, outputs):
        if not 1 <= outputs <= self.max_output or inputs < 0 or inputs+outputs > 400000:
            raise ValueError("Worker token limits exceed the authorization")
        start_outbox(self.folder,self.key)
        db = paid_db(self.folder)
        try:
            with db:
                try:
                    db.execute("INSERT INTO execution VALUES (?,?,?,?,?,?)",
                               (self.job,self.execution,_instance,"active",json.dumps(self.receipt("interrupted")),int(time.time())))
                except sqlite3.IntegrityError:
                    raise DuplicateExecution("This worker already received that execution") from None
        finally:
            db.close()
        body = dict(request=self.job,execution=self.execution,slot=self.slot,inputs=inputs,outputs=outputs)
        try:
            try:
                response = control("authorize",body,self.key)
            except (OSError,http.client.HTTPException):
                # A lost reply can follow a committed hold. Repeating the same
                # attempt is safe. Never start on an ambiguous authorization.
                response = control("authorize",body,self.key)
        except (OSError,http.client.HTTPException):
            self.close("", "interrupted",False)
            raise
        except DuplicateExecution:
            self.retire()
            raise
        if response.get("granted") is not True:
            self.retire()
            if response.get("reason") == "insufficient_cc":
                raise InsufficientCredit()
            raise ValueError("Worker payment authorization was declined")
        scope = response.get("cache_scope")
        if isinstance(scope, str) and re.fullmatch("[a-f0-9]{64}", scope):
            self.cache_scope = scope
        # Legacy authorizations reserved the entire requested amount.
        # A budget-aware server may authorize fewer, never more.
        allowed = response.get("granted_outputs", outputs if outputs <= 32768 else None)
        if type(allowed) is not int or not 1 <= allowed <= outputs:
            self.close("", "interrupted", False)
            raise ValueError("Invalid output allowance")
        self.max_output = allowed
        self.granted = True

    def retire(self):
        db = paid_db(self.folder)
        try:
            with db:
                db.execute("DELETE FROM execution WHERE job=? AND attempt=? AND state='active'",(self.job,self.execution))
        finally:
            db.close()

    def begin_native(self, request_id):
        self.native_request = request_id
        self.native_started = True
        self.last_snapshot = 0
        self.snapshot()

    def snapshot(self, final=None):
        now = time.monotonic()
        if final is None and now - self.last_snapshot < 1:
            return
        db = paid_db(self.folder)
        try:
            with db:
                db.execute("UPDATE execution SET state=?,receipt=?,updated=? WHERE job=? AND attempt=? AND state='active'",
                           ("ready" if final else "active",json.dumps(self.receipt(final or "interrupted")),
                            int(time.time()),self.job,self.execution))
        finally:
            db.close()
        self.last_snapshot = now

    def progress(self, absolute):
        super().progress(absolute)
        self.snapshot()

    def accepted_token(self, total):
        if self.first_pass:
            super().accepted_token(total)
        elif self._chain is not None:
            # Re-reading the extended prompt is not new customer input.
            self.accepted += 1
        self.snapshot()

    def close(self, worker_id, finish, cancelled):
        if not self.finished:
            if worker_id:
                self.native_request = str(worker_id)
            outcome = "cancelled" if cancelled or finish in ("cancel","disconnect") else finish
            self.snapshot(outcome if outcome in ("stop","length","tool_calls","cancelled","interrupted") else "failed")
            self.finished = True
            _pump_wake.set()
