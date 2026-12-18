"""Fork through the PCC token API, restart, disturb one sibling and check another."""

import argparse
import hashlib
import json
import secrets
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import torch

from server import open_model, service


def request(http, key, path, **data):
    if path != "fork":
        data.update(operation_id="op" + secrets.token_hex(16), stream=True)
    connection = HTTPConnection(*http.server_address, timeout=3600)
    try:
        start = time.perf_counter()
        connection.request(
            "POST",
            "/cow/" + path,
            json.dumps(data),
            {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        events = [json.loads(line) for line in response]
        print(path, response.status, time.perf_counter() - start, flush=True)
        if response.status != 200 or not events:
            raise AssertionError(f"{path} failed with status {response.status}")
        if path == "fork":
            return events[0]
        if events[-1]["event"] != "complete":
            raise AssertionError(f"{path} did not commit")
        if path == "create":
            return events[-1]["receipt"]
        tokens = [e["token"] for e in events if e["event"] == "token"]
        if not tokens or tokens != events[-1]["answer"]["tokens"]:
            raise AssertionError("stream and committed tokens diverged")
        return tokens
    finally:
        connection.close()


def run(args, ids):
    key = secrets.token_hex()
    models = []
    hashes = {}

    def factory(gpu):
        torch.cuda.set_device(gpu)
        api = open_model(
            args.root,
            args.profile,
            args.store,
            draft=True,
            serving=True,
            capacity=409600,
            visual_prompt=args.visual_prompt,
        )
        models.append(api)
        serialize = api.backend.serialize

        def observed(lease, image):
            blob = serialize(lease, image)
            hashes[image.position] = hashlib.sha256(blob).hexdigest()
            return blob

        api.backend.serialize = observed
        return api

    with service(args.store, factory, 0, key, long_pool=True) as http:

        def generate(name, revision, history):
            hashes.clear()
            tokens = request(
                http,
                key,
                "generate",
                branch=name,
                revision=revision,
                rendered_token_ids=history,
                max_tokens=32,
                settings={"temperature": 0.0},
            )
            return {"tokens": tokens, "sha256": hashes[len(history) + len(tokens)]}

        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:
            if args.action == "write":
                created = request(
                    http, key, "create", branch="mainnano", token_ids=ids[:-1]
                )
                forks = [
                    request(http, key, "fork", name=name, snapshot=created["snapshot"])
                    for name in ("restart", "different")
                ]
                expected = generate("mainnano", created["branch"]["revision"], ids)
                with args.record.open("x") as out:
                    json.dump({"forks": forks, "expected": expected, "ids": ids}, out)
            else:
                record = json.loads(args.record.read_text())
                if record["ids"] != ids:
                    raise ValueError("history mismatch")
                restart, other = record["forks"]
                changed = generate(
                    "different", other["revision"], ids[:-1] + [7, 11, 23]
                )
                actual = generate("restart", restart["revision"], ids)
                if (
                    actual != record["expected"]
                    or changed["sha256"] == actual["sha256"]
                ):
                    raise AssertionError("restored branch mismatch")
                consumed = models[0].backend.stats["consumed_tokens"]
                if consumed != 4 + len(changed["tokens"]) + len(actual["tokens"]):
                    raise AssertionError("unexpected prefix replay")
                print("restored", len(ids), actual["sha256"], "consumed", consumed)
        finally:
            http.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "read"))
    parser.add_argument("root", type=Path)
    parser.add_argument("history", type=Path, help="JSON array of token IDs")
    parser.add_argument("store", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("--visual-prompt", type=Path)
    parser.add_argument(
        "--profile", choices=("wide", "strata", "strata-humming"), default="wide"
    )
    args = parser.parse_args()
    ids = json.loads(args.history.read_text())
    if not isinstance(ids, list) or not 2 <= len(ids) <= 409566:
        parser.error("supply a prefix with room for both continuations")
    if args.action == "write":
        if args.record.exists():
            parser.error("choose an unused record path")
        args.store.mkdir(mode=0o700)
    elif not args.store.is_dir() or not args.record.is_file():
        parser.error("missing store or record")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    run(args, ids)


if __name__ == "__main__":
    main()
