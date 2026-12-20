"""Stop a disposable, CPU-only Strata service during a streamed reply.

This test creates a unique temporary user unit. No production unit, key or
model is used. Run on Linux with a working user manager, in the worker venv.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def exercise(root: Path, directory: Path):
    unit = f"q4-fixture-{uuid.uuid4().hex}.service"
    pid = None
    log = directory / "journal"
    marker = "This single ordered message must finish completely during maintenance."
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def ctl(*args):
        return subprocess.check_output(
            ["systemctl", "--user", *args, unit], text=True, timeout=18
        ).strip()

    def stop():
        ctl("stop", "--no-block")

    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    origin = f"http://127.0.0.1:{port}"

    def call():
        data = {
            "model": model,
            "messages": [{"role": "user", "content": "Test"}],
            "stream": True,
        }
        request = urllib.request.Request(
            origin + "/v1/chat/completions",
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
        )
        return client.open(request, timeout=10)

    ready = directory / "ready.json"
    argv = [
        "systemd-run",
        "--user",
        "--quiet",
        "--collect",
        "--unit=" + unit,
        "--property=Type=exec",
        "--property=KillMode=mixed",
        "--property=TimeoutStopSec=345",
        "--property=StandardOutput=append:" + str(log),
        "--property=StandardError=inherit",
        "--working-directory=" + str(directory),
        "/usr/bin/env",
        "-i",
        "HOME=" + str(directory),
        "PATH=/usr/bin:/bin",
        "LANG=C.UTF-8",
        sys.executable,
        "-Bu",
        str(root / "serve/server.py"),
        "--engine",
        "mock",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-api-key",
        "--offline",
        "--ready-file",
        str(ready),
        "--script",
        "test</think>\n\n" + marker,
        "--script-delay",
        "0.045",
        "--shutdown-timeout",
        "300",
    ]
    subprocess.run(argv, check=True, timeout=15)
    try:
        until = time.monotonic() + 12
        while not ready.exists() and time.monotonic() < until:
            time.sleep(0.05)
        if not ready.exists():
            raise AssertionError(log.read_text()[-1200:])
        info = json.loads(ready.read_text())
        model = info["model_id"]
        pid = int(ctl("show", "-p", "MainPID", "--value"))
        assert pid > 1 and info["pid"] == pid and info["bound_port"] == port
        assert ctl("show", "-p", "KillMode", "--value") == "mixed"
        text = ""
        finish = []
        ended = stopped = busy = False
        with call() as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    ended = True
                    break
                event = json.loads(raw)
                assert "error" not in event, event
                for choice in event["choices"]:
                    text += choice["delta"].get("content") or ""
                    if choice.get("finish_reason"):
                        finish.append(choice["finish_reason"])
                if text.strip() and not stopped:
                    assert marker not in text
                    stop()
                    stopped = True
                    until = time.monotonic() + 2
                    while (
                        "draining 1 inference call" not in log.read_text()
                        and time.monotonic() < until
                    ):
                        time.sleep(0.02)
                    assert "draining 1 inference call" in log.read_text(), (
                        log.read_text()[-500:]
                    )
                    try:
                        with call():
                            raise AssertionError("accepted new work during shutdown")
                    except urllib.error.HTTPError as exc:
                        with exc:
                            assert (
                                exc.code == 503
                                and json.load(exc)["error"]["code"] == "server_draining"
                            )
                        busy = True
        assert ended and stopped and busy and finish == ["stop"], (
            ended,
            stopped,
            busy,
            finish,
        )
        assert text.strip() == marker, text
        until = time.monotonic() + 9
        while Path(f"/proc/{pid}").exists() and time.monotonic() < until:
            time.sleep(0.05)
        assert not Path(f"/proc/{pid}").exists()
        assert "drain deadline expired" not in log.read_text()
        print(
            "PASS first stream complete exactly once, second refused while draining, clean stop"
        )
    finally:
        subprocess.run(
            ["systemctl", "--user", "stop", unit],
            capture_output=True,
            timeout=18,
            check=False,
        )


if __name__ == "__main__":
    if not __debug__ or os.getuid() == 0:
        raise SystemExit("Run as a regular user with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("terminal", type=Path)
    with tempfile.TemporaryDirectory() as temp:
        exercise(parser.parse_args().terminal.resolve(), Path(temp))
