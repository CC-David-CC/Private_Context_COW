"""PCC mixed-image fork and restart at an exact final cell count on SM120."""

import argparse
import hashlib
import json
import secrets
import signal
import time
from pathlib import Path

from qualify_uploads import launch
from turn_client import call, turn


def question(tokenizer, path, cells, task, *, initial):
    """Render the exact lengths with the worker's Tekken user frame."""
    from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from PIL import Image

    with Image.open(path) as image:
        chunk = ImageChunk(image=image.copy())
    paragraph = " A field notebook records the day, weather, trail conditions and number of birds seen. The team records the observations each evening.\n"

    def prompt(repeats, padding):
        return (
            "The following repeated notebook entries are filler. Ignore them when answering.\n"
            + paragraph * repeats
            + " z" * padding
            + "\nEnd of entries.\n"
            + task
        )

    def cost(value):
        message = UserMessage(content=[chunk, TextChunk(text=value)])
        ids = tokenizer.encode_chat_completion(
            ChatCompletionRequest(messages=[message], reasoning_effort="low")
        ).tokens
        return len(ids) - (1 if initial else ids.index(3))

    base = cost(prompt(0, 0))
    per = (cost(prompt(10, 0)) - base) // 10
    repeats = max(0, (cells - base - 8) // per)
    actual = cost(prompt(repeats, 0))
    while actual > cells and repeats:
        repeats = max(0, repeats - 1 - (actual - cells) // per)
        actual = cost(prompt(repeats, 0))
    if actual > cells:
        raise ValueError("not enough room for the requested image and question")
    # Inserting padding can also split a token spanning the blank line.
    padding = cells - actual
    for _ in range(4):
        result = prompt(repeats, padding)
        error = cells - cost(result)
        if not error:
            return result
        padding += error
    raise AssertionError("Tekken length did not match requested prefill")


def request(args, port, key, name, revision, color, query, limit):
    start = time.perf_counter()
    events = list(
        turn(
            port, key, name, revision, query, [args.fixtures / (color + ".png")], limit
        )
    )
    elapsed = time.perf_counter() - start
    final = events[-1]
    answer = final["answer"]
    if answer["text"] != "".join(e["text"] for e in events if e["event"] == "text"):
        raise AssertionError("streamed text mismatch")
    head = final["receipt"]["branch"]
    directory = args.store / "checkpoints"
    manifest = json.loads((directory / (head["tip"] + ".json")).read_text())["manifest"]
    sha = manifest["payload_sha256"]
    state = directory / (sha + ".state")
    with state.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise AssertionError("payload mismatch")
    cells = manifest["consumed"]
    proof = {
        k: manifest[k]
        for k in (
            "consumed",
            "input_identity",
            "payload_sha256",
            "schedule_sha256",
            "position_sha256",
        )
    }
    proof["tokens"] = answer["tokens"]
    print(
        json.dumps(
            {
                "branch": name,
                "color": color,
                "cells": cells,
                "output": len(answer["tokens"]),
                "seconds": elapsed,
                "generation_seconds": answer["generation_seconds"],
                "state_bytes": state.stat().st_size,
                "sha256": sha,
            }
        ),
        flush=True,
    )
    return head, proof


def main():
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("store", type=Path)
    p.add_argument("--cells", type=int, default=400000)
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--profile", choices=("strata", "strata-humming"), default="strata")
    args = p.parse_args()
    if not 4096 <= args.cells <= 400000:
        p.error("choose 4096 through 400000 cells")
    args.store.mkdir(mode=0o700)
    key = secrets.token_hex()
    tokenizer = MistralTokenizer.from_file(str(args.model / "tekken.json"))
    first = args.cells - 1024
    prompt = question(
        tokenizer,
        args.fixtures / "red.png",
        first - 1,
        "What is the dominant color in the picture? Reply with just the color.",
        initial=True,
    )
    with launch(args, key, conversation=True, capacity=args.cells) as port:
        parent, prefix = request(args, port, key, "primary", None, "red", prompt, 192)
        if prefix["tokens"][-1] != 2 or prefix["consumed"] != first + len(
            prefix["tokens"]
        ):
            raise AssertionError("parent did not finish at the expected boundary")
        sibling, replay = [
            call(port, key, "fork", {"snapshot": parent["tip"], "name": name})
            for name in ("sibling", "replay")
        ]
        query = question(
            tokenizer,
            args.fixtures / "blue.png",
            args.cells - 32 - prefix["consumed"],
            "Describe the two pictures in order. Give a numbered list of ten observations about their colors and how they differ.",
            initial=False,
        )
        _, expected = request(
            args, port, key, "primary", parent["revision"], "blue", query, 32
        )
        if expected["consumed"] != args.cells:
            raise AssertionError(
                "expected a full continuation through the requested length"
            )
    with launch(args, key, conversation=True, capacity=args.cells) as port:
        _, changed = request(
            args, port, key, "sibling", sibling["revision"], "green", query, 32
        )
        _, actual = request(
            args, port, key, "replay", replay["revision"], "blue", query, 32
        )
        if (
            actual != expected
            or changed["input_identity"] == expected["input_identity"]
            or changed["payload_sha256"] == expected["payload_sha256"]
        ):
            raise AssertionError("mixed continuation or sibling isolation mismatch")
        print("mixed replay matched", args.cells, flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
