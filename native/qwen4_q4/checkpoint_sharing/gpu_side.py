"""An opt-in, single-slot PCC prefill. The signed plan selects the exact saved parent."""

import hashlib
import hmac
import os
from pathlib import Path
import re
import shutil
import struct
import secrets
import threading
import time
import uuid

if __package__:
    from . import ranges, stream_state
else:
    import ranges, stream_state

HEX = re.compile(r"[0-9a-f]{64}")
TTL = 1800


def require(ok):
    if not ok:
        raise ValueError("Incompatible shared prefix")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokens(path, n):
    _, (start, size), _, _ = stream_state.regions(path)
    require(4 <= n <= 321024 and size == 4 * n)
    with path.open("rb") as f:
        f.seek(start)
        return list(struct.unpack(f"<{n}I", f.read(size)))


def prefill(engine, meter, parent, path, original, shared, lookahead):
    """GEN prefill exports everything except its final lookahead token."""
    n, end = len(original), len(original) + len(shared)
    require(
        0 < len(shared) <= 1151 and end < 321024 and not getattr(engine, "batch", 0)
    )
    cancel = threading.Event()
    require(engine.session_file("restore", str(parent))["tokens"] == n)
    meter.restored = n
    cancel._pcc_meter = meter
    meter.begin_native(uuid.uuid4().hex)
    for item in engine.generate(
        original + shared + [lookahead], 0, {}, cancel, prefill_only=True
    ):
        require(item is None)
    stats = engine.last
    require(
        stats["generated"] == 0
        and stats["prompt_tokens"] == end + 1
        and stats["reused"] == n
    )
    require(engine.session_file("save", str(path))["tokens"] == end)
    require(tokens(path, end) == original + shared)
    # The native file is the witness for the last committed position.
    if meter.prefix not in (None, n) or meter.fresh > len(shared):
        print(
            "PCC prefill counts", n, len(shared), meter.prefix, meter.fresh, flush=True
        )
        raise ValueError("Native prefill counters disagree")
    meter.resume("local_disk", n)
    meter.progress(end)


def cleanup(path):
    path.unlink(missing_ok=True)


def spool(folder, job):
    require(str(uuid.UUID(job)) == job)
    return folder / (".pcc-side-" + job + ".delta")


def prepare(svc, request):
    from serve import worker_meter
    from .managed import private
    from .pcc_service import Service, terminal_branch, verify

    meter = worker_meter.attach(request)
    require(isinstance(meter, worker_meter.PaidMeter) and meter.max_output == 1)
    scope, kind = verify(request, meter.tier, 1)
    plan = request.pop("pcc_branch")
    target = plan.pop("gpu")
    require(
        kind == "automatic"
        and meter.slot == target["slot"]
        and not request.get("stream")
    )
    require(request["messages"][-1]["content"] == "Prepare the saved CPU branch.")
    require(
        not any(m["role"] == "assistant" for m in request["messages"][plan["side"] :])
    )
    renderer = Service.__new__(Service)
    renderer.tokenizer, renderer.template = svc.tok, svc.template
    ids, end, branch = terminal_branch(request, plan, renderer.render)
    n = branch.tokens
    shared = ids[: end - n]
    require(0 < len(shared) <= 1151)
    folder = Path(os.environ["PCC_CHECKPOINT_DIRECTORY"])
    private(folder.lstat(), directory=True)
    parent = folder / (scope + ".slot")
    info = parent.lstat()
    private(info)
    require(
        f"{info.st_dev}-{info.st_ino}-{info.st_ctime_ns}-{info.st_size}"
        == branch.version
    )
    require(
        shutil.disk_usage(folder).free >= (16 << 30) + 2 * (info.st_size + (256 << 20))
    )
    part = spool(folder, meter.job)
    # A worker restart loses expiry timers. Reclaim only expired private spools.
    for old in folder.glob(".pcc-side-*.delta"):
        if old.lstat().st_mtime < time.time() - TTL:
            cleanup(old)
    if not svc.fifo.acquire(blocking=False):
        raise BlockingIOError()
    finish = "failed"
    try:
        require(digest(parent) == target["base_sha"])
        original = tokens(parent, n)
        require(branch.matches(original))
        # Managed SAVE only accepts a private content key in the engine pool.
        child = folder / (secrets.token_hex(32) + ".slot")
        delta = part.with_suffix(".tmp")
        require(not child.exists() and not delta.exists())
        try:
            meter.authorize(end, 1)
            prefill(svc.engine, meter, parent, child, original, shared, ids[end - n])
            ranges.save(parent, child, delta)
            # Native RESTORE refreshes LRU timestamps. Bind bytes and inode.
            require(
                os.path.samestat(info, parent.lstat())
                and digest(parent) == target["base_sha"]
            )
            require(0 < delta.stat().st_size < child.stat().st_size)
            delta.chmod(0o600)
            os.replace(delta, part)
            timer = threading.Timer(TTL, cleanup, [part])
            timer.daemon = True
            timer.start()
            meter.side_proof = dict(
                mode="prepare",
                base=n,
                shared=end - n,
                question=0,
                base_job=target["base_job"],
                destination=target["destination"],
                sha=digest(part),
                size=part.stat().st_size,
                full=child.stat().st_size,
                prefix=digest(child),
            )
            finish = "stop"
            return end, meter.slot
        finally:
            cleanup(child)
            cleanup(delta)
    finally:
        if meter.granted:
            meter.close(getattr(meter, "native_request", ""), finish, False)
        svc.fifo.release()


def handle(handler, svc):
    """Reachable only via the private tunnel and an authenticated paid order."""
    from serve import worker_meter
    import json

    handler.close_connection = True
    try:
        if handler.path.endswith("/export"):
            folder, _ = worker_meter.configuration()
            raw = handler.headers["PCC-Export"]
            mac = worker_meter.sign(
                (folder / "key").read_bytes(), "side-export-v1", raw
            )
            require(hmac.compare_digest(mac, handler.headers.get("PCC-Signature", "")))
            timestamp, job, sha = json.loads(raw)
            require(abs(time.time() - timestamp) <= 30 and HEX.fullmatch(sha))
            path = spool(Path(os.environ["PCC_CHECKPOINT_DIRECTORY"]), job)
            require(digest(path) == sha)
            with path.open("rb") as f:
                handler.send_response(200)
                handler.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
                handler.send_header("X-PCC-Slot", os.environ["PCC_METER_SLOT"])
                handler.send_header("Content-Type", "application/octet-stream")
                handler.end_headers()
                shutil.copyfileobj(f, handler.wfile, 1 << 20)
            cleanup(path)
            return
        total, slot = prepare(svc, json.loads(handler._body()))
    except worker_meter.InsufficientCredit:
        return handler._json(402, {})
    except BlockingIOError:
        return handler._json(429, {})
    except Exception as exc:
        import traceback

        print(
            "PCC side preparation refused",
            type(exc).__name__,
            [(e.name, e.lineno) for e in traceback.extract_tb(exc.__traceback__)],
            flush=True,
        )
        return handler._json(409, {})
    return handler._json(
        200,
        dict(
            id="chatcmpl-" + uuid.uuid4().hex,
            created=int(time.time()),
            object="chat.completion",
            choices=[
                dict(
                    index=0,
                    finish_reason="stop",
                    message=dict(
                        role="assistant", content="PCC shared instructions prepared."
                    ),
                )
            ],
            usage=dict(prompt_tokens=total, completion_tokens=0, total_tokens=total),
        ),
        headers={"x-litellm-model-id": slot},
    )
