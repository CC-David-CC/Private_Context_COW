"""Q4 saved-tip checkpoints. Called only while the single generation slot is held."""
import json
import os
import re
import sqlite3
import time
from pathlib import Path

KEY = re.compile(r"pcc-tip-v1\.(save|use)\.([a-f0-9]{64})")
SAVED_TURN = re.compile(r"QCodex saved tip v1 [a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}\n")


def pin_replayed_tip(request, messages):
    """Keep the saved parent frontier when side questions first reach a different worker."""
    key = request.get("prompt_cache_key")
    match = KEY.fullmatch(key) if isinstance(key, str) else None
    if not match or match[1] != "use" or "strata_prefix" in request:
        return
    directory = os.environ.get("PCC_CHECKPOINT_DIRECTORY")
    # Strata persists evicted, unpinned conversations. Pinning a saved
    # parent on its RAM-only list would prevent that parent reaching disk.
    if not directory and os.environ.get("PCC_TIP_NATIVE_SPILL") == "1":
        return
    if directory and os.path.isfile(Path(directory) / (match[2] + ".slot")):
        return
    # The native template resolves this boundary against the actual prompt token IDs.
    # Include the saved parent marker and leave the side question outside the pin.
    for index in reversed(range(len(messages) - 1)):
        message = messages[index]
        content = message.get("content")
        if message.get("role") == "user" and isinstance(content, str) and SAVED_TURN.match(content):
            request["strata_prefix"] = {"messages": index + 1}
            return


def event(request_id, operation, key, **details):
    print("PCC_TIP " + json.dumps(dict(at=time.time(), request=request_id, operation=operation,
                                       key=key, **details)), flush=True)


def before(service, request, request_id, refused, engine_died, meter=None):
    # Every admitted generation may move the slot, including untagged requests.
    prior = getattr(service, "_pcc_tip_resident", None)
    service._pcc_tip_resident = None
    directory = os.environ.get("PCC_CHECKPOINT_DIRECTORY")
    marker = request.get("prompt_cache_key") if isinstance(request, dict) else None
    match = KEY.fullmatch(marker) if isinstance(marker, str) else None
    scope = getattr(meter, "cache_scope", None)
    if not match:
        if not scope or not directory:
            return
        # Keep the native hot path for a chat seen by this process. After a
        # restart the engine checks the restored prefix against the real tokens.
        path = Path(directory) / (scope + ".slot")
        if getattr(service, "_pcc_proc", None) is not service.engine.proc:
            service._pcc_proc = service.engine.proc
            service._pcc_seen = set()
        if scope not in service._pcc_seen and path.is_file():
            try:
                limit = int(os.environ.get("PCC_CHECKPOINT_MAX_IDLE_SECONDS", "0"))
                if not limit or time.time() - path.stat().st_mtime < limit:
                    meter.restored = service.engine.session_file("restore", str(path))["tokens"]
            except (refused, OSError, ValueError):
                pass
            except engine_died:
                service.ensure_loaded()
        if len(service._pcc_seen) >= 4096:
            service._pcc_seen.clear()
        service._pcc_seen.add(scope)
        return "automatic", scope, path, meter
    mode, key = match.groups()
    if not directory:
        if mode == "use":
            event(request_id, "replay", key, reason="disk_disabled")
        return
    path = Path(directory) / (key + ".slot")
    # The subprocess identity changes on unload/reload even if the server survives.
    if mode == "use":
        if prior == (key, service.engine.proc):
            event(request_id, "resident", key)
            try:
                os.utime(path, None, follow_symlinks=False)
            except OSError:
                pass
        else:
            try:
                accessed = path.stat().st_mtime
                limit = int(os.environ.get("PCC_CHECKPOINT_MAX_IDLE_SECONDS", "0"))
                if limit < 0:
                    raise ValueError("negative checkpoint expiry")
                if limit and time.time() - accessed >= limit:
                    event(request_id, "replay", key, reason="expired")
                else:
                    receipt = service.engine.session_file("restore", str(path))
                    if meter is not None:
                        meter.restored = receipt["tokens"]
                    event(request_id, "restore", key, **receipt)
            except FileNotFoundError:
                event(request_id, "replay", key, reason="absent")
            except (refused, OSError, ValueError) as exc:
                event(request_id, "replay", key, reason=getattr(exc, "kind", type(exc).__name__))
            except engine_died:
                event(request_id, "replay", key, reason="engine_restarted")
                service.ensure_loaded()
    return mode, key, path, meter


def completed(service, tip, request_id, refused, engine_died):
    if not tip:
        return
    mode, key, path, meter = tip
    if mode in ("save", "automatic"):
        try:
            receipt = service.engine.session_file("save", str(path))
        except (refused, OSError, ValueError) as exc:
            event(request_id, "save_declined", key, reason=str(exc))
        except engine_died:
            # Generation already finished. Leave the next request to reload the engine.
            service._pcc_tip_resident = None
            event(request_id, "save_declined", key, reason="engine_exited")
            return
        else:
            if getattr(meter, "cache_scope", None):
                from .chat_cache import remember
                try:
                    remember(meter.folder, meter.cache_scope,
                             "named" if mode == "save" else "automatic", key, receipt["tokens"])
                except (OSError, sqlite3.Error):
                    event(request_id, "index_unavailable", key)
            event(request_id, "save", key, **receipt)
    service._pcc_tip_resident = key, service.engine.proc
