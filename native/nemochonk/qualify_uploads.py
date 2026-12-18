"""Switch visual stores, restart the launcher and replay a durable fork."""

import argparse
import ast
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from chat import post
from visual_wire import HEADER, encode, upload


@contextmanager
def launch(args, key, *, conversation=False, capacity=None):
    command = [
        sys.executable,
        "-u",
        Path(__file__).with_name("server.py"),
        args.model,
        getattr(args, "profile", "strata"),
        args.store,
        *(["--conversation"] if conversation else ["--visual-uploads", "3"]),
    ]
    if capacity is not None:
        command.extend(["--capacity", str(capacity), "--long-pool"])
    if args.mtp:
        command.append("--mtp")
    proc = subprocess.Popen(
        command,
        env=dict(os.environ, PCC_API_KEY=key),
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        for line in proc.stdout:
            if line.startswith("PCC ready "):
                yield ast.literal_eval(line[10:])[1]
                return
        raise RuntimeError("worker failed to start")
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
            raise
        if proc.returncode:
            raise RuntimeError(f"server exited with {proc.returncode}")


def fork(port, key, visual, snapshot):
    conn = HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request(
            "POST",
            "/cow/fork",
            json.dumps({"name": "replay", "snapshot": snapshot}),
            {
                "Authorization": "Bearer " + key,
                HEADER: visual,
                "Content-Type": "application/json",
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise AssertionError(response.read())
        return json.load(response)["revision"]
    finally:
        conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("store", type=Path)
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--chat", action="store_true")
    args = p.parse_args()
    args.store.mkdir(mode=0o700)
    key = secrets.token_hex()
    ids, red = encode(args.fixtures / "red.npz")
    other, blue = encode(args.fixtures / "blue.npz")
    if ids != other:
        raise AssertionError("requires matching token controls")

    def create(port, visual):
        return list(
            post(port, key, "same", "create", token_ids=ids[:-1], visual=visual)
        )[-1]["receipt"]

    def generate(port, visual, revision, branch="same"):
        events = list(
            post(
                port,
                key,
                branch,
                "generate",
                revision=revision,
                rendered_token_ids=ids,
                max_tokens=128,
                visual=visual,
            )
        )
        tokens = [e["token"] for e in events if e["event"] == "token"]
        if not tokens or tokens[-1] != 2 or tokens != events[-1]["answer"]["tokens"]:
            raise AssertionError("incomplete visual continuation")
        folder = args.store / visual / "checkpoints"
        snapshot = events[-1]["receipt"]["snapshot"]
        manifest = json.loads((folder / (snapshot + ".json")).read_text())["manifest"]
        checksum = manifest["payload_sha256"]
        with (folder / (checksum + ".state")).open("rb") as state:
            if hashlib.file_digest(state, "sha256").hexdigest() != checksum:
                raise AssertionError("checkpoint digest mismatch")
        return tokens, checksum

    with launch(args, key) as port:
        a = upload(port, key, red)
        b = upload(port, key, blue)
        if a == b or upload(port, key, red) != a:
            raise AssertionError("visual prompt identity mismatch")
        parent = create(port, a)
        rev = fork(port, key, a, parent["snapshot"])
        other = create(port, b)
        answer = generate(port, b, other["branch"]["revision"])
        expected = generate(port, a, parent["branch"]["revision"])
        if expected[0] == answer[0] or expected[1] == answer[1]:
            raise AssertionError("same response for different pixels")
        print(
            json.dumps(
                {"red": expected[0], "blue": answer[0], "red_state": expected[1]}
            ),
            flush=True,
        )
        if args.chat:
            command = [
                os.environ["TOKENIZER_PYTHON"],
                Path(__file__).with_name("chat.py"),
                args.model,
                str(port),
                "same",
                "--image",
                args.fixtures / "circles.png",
                "--question",
                "How many blue circles are in the picture? Answer with a single digit.",
            ]
            output = subprocess.check_output(
                command, env=dict(os.environ, PCC_API_KEY=key), text=True
            )
            events = [json.loads(line) for line in output.splitlines()]
            result = "".join(e.get("content", "") for e in events)
            _, raw = encode(args.fixtures / "circles.npz")
            if (
                result.strip() != "3"
                or events[-1]["finish"] != "eos"
                or events[-1]["visual"] != hashlib.sha256(raw).hexdigest()
            ):
                raise AssertionError("wrong image answer or receipt")
            print("circles client matched", flush=True)
    with launch(args, key) as port:
        if generate(port, a, rev, "replay") != expected:
            raise AssertionError("restored answer differs")
        print("visual replay matched after restart", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
