"""Q4 saved-tip checkpoints. Called only while the single generation slot is held."""
import json
import os
import re
import time
from pathlib import Path

KEY = re.compile(r"pcc-tip-v1\.(save|use)\.([a-f0-9]{64})")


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
    if not match:
        return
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
    return mode, key, path


def completed(service, tip, request_id, refused, engine_died):
    if not tip:
        return
    mode, key, path = tip
    if mode == "save":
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
            event(request_id, "save", key, **receipt)
    service._pcc_tip_resident = key, service.engine.proc
