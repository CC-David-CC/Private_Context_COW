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


def before(service, request, request_id, refused):
    # Every admitted generation may move the slot, including untagged requests.
    prior = getattr(service, "_pcc_tip_resident", None)
    service._pcc_tip_resident = None
    directory = os.environ.get("PCC_CHECKPOINT_DIRECTORY")
    marker = request.get("prompt_cache_key") if isinstance(request, dict) else None
    match = KEY.fullmatch(marker) if isinstance(marker, str) else None
    if not match or not directory:
        return
    mode, key = match.groups()
    path = Path(directory) / (key + ".slot")
    # The subprocess identity changes on unload/reload even if the server survives.
    if mode == "use":
        if prior == (key, service.engine.proc):
            event(request_id, "resident", key)
            if path.is_file():
                try:
                    os.utime(path, None, follow_symlinks=False)
                except OSError:
                    pass
        elif path.is_file():
            try:
                receipt = service.engine.session_file("restore", str(path))
            except (refused, OSError, ValueError) as exc:
                event(request_id, "replay", key, reason=type(exc).__name__)
            else:
                event(request_id, "restore", key, **receipt)
        else:
            event(request_id, "replay", key, reason="absent")
    return mode, key, path


def completed(service, tip, request_id, refused):
    if not tip:
        return
    mode, key, path = tip
    if mode == "save":
        try:
            receipt = service.engine.session_file("save", str(path))
        except (refused, OSError, ValueError) as exc:
            event(request_id, "save_declined", key, reason=str(exc))
        else:
            event(request_id, "save", key, **receipt)
    service._pcc_tip_resident = key, service.engine.proc
