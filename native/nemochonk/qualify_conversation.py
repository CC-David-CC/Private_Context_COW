"""Append images to live PCC conversations, fork, restart and compare state bytes."""

import argparse
import hashlib
import json
import re
import secrets
import signal
from pathlib import Path

from qualify_uploads import launch
from turn_client import call, turn


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("fixtures", type=Path)
    p.add_argument("store", type=Path)
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--profile", choices=("strata", "strata-humming"), default="strata")
    args = p.parse_args()
    args.store.mkdir(mode=0o700)
    key = secrets.token_hex()

    def ask(port, branch, rev, prompt, expected, *images):
        files = [args.fixtures / (color + ".png") for color in images]
        events = list(turn(port, key, branch, rev, prompt, files, 192))
        final = events[-1]
        answer = final["answer"]
        value = answer["text"]
        if (
            answer["tokens"][-1] != 2
            or value != "".join(e["text"] for e in events if e["event"] == "text")
            or re.findall("[a-z]+", value.lower()) != expected.split()
        ):
            raise AssertionError((branch, expected, value))
        head = final["receipt"]["branch"]
        folder = args.store / "checkpoints"
        manifest = json.loads((folder / (head["tip"] + ".json")).read_text())[
            "manifest"
        ]
        checksum = manifest["payload_sha256"]
        with (folder / (checksum + ".state")).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
                raise AssertionError("durable state digest mismatch")
        print(
            branch, head["revision"], value, manifest["consumed"], checksum, flush=True
        )
        return head, (
            answer["tokens"],
            checksum,
            manifest["input_identity"],
            manifest["schedule_sha256"],
        )

    question = "Which two colors did I show you, in chronological order? Just the two color words."
    with launch(args, key, conversation=True) as port:
        head, _ = ask(
            port,
            "colors",
            None,
            "We will examine pictures in order. Say ready.",
            "ready",
        )
        parent, _ = ask(
            port,
            "colors",
            head["revision"],
            "What is the single dominant color in this first picture? One word.",
            "red",
            "red",
        )
        other, restart = [
            call(port, key, "fork", {"snapshot": parent["tip"], "name": name})
            for name in ("other", "restart")
        ]
        main, expected = ask(
            port, "colors", parent["revision"], question, "red blue", "blue"
        )
        sibling, changed = ask(
            port, "other", other["revision"], question, "red green", "green"
        )
        if changed[1] == expected[1] or changed[2] == expected[2]:
            raise AssertionError("distinct image histories collided")
        ask(
            port,
            "colors",
            main["revision"],
            "Repeat the two color names in the same order.",
            "red blue",
        )
    with launch(args, key, conversation=True) as port:
        ask(
            port,
            "other",
            sibling["revision"],
            "Repeat the two color names in the same order.",
            "red green",
        )
        _, actual = ask(
            port, "restart", restart["revision"], question, "red blue", "blue"
        )
        if actual != expected:
            raise AssertionError(
                "forked tokens, input history, schedule or payload differ after restart"
            )
        print("conversation replay matched", flush=True)
        short = list(
            turn(
                port,
                key,
                "short",
                None,
                "How many blue circles are in the picture? Answer with a single digit.",
                [args.fixtures / "circles.png"],
                1,
            )
        )[-1]
        if len(short["answer"]["tokens"]) != 1 or short["answer"]["tokens"][0] == 2:
            raise AssertionError("expected a partial answer")
        continued = list(
            turn(
                port,
                key,
                "short",
                short["receipt"]["branch"]["revision"],
                None,
                [],
                192,
            )
        )[-1]
        if (
            continued["answer"]["tokens"][-1] != 2
            or (short["answer"]["text"] + continued["answer"]["text"]).strip() != "3"
        ):
            raise AssertionError("visual resume result mismatch")
        print("partial answer resumed", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    main()
