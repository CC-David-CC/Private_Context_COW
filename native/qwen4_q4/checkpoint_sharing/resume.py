"""Compare GPU resumptions from the CPU extension and the prior GPU fixture."""

import os
import sys
from pathlib import Path
from engine import engine
from snapshot import load, array, lib, M
from tools.strata_tokenizer import Tokenizer


def ids(path):
    os.environ["SLOT"] = str(path)
    load()
    try:
        return array(-1, 0, "i").tolist()
    finally:
        lib.free_state()


def compare(parent, reply, args):
    tk = Tokenizer.from_gguf(M / "model/trunk40.gguf")
    before = ids(parent)
    after = ids(reply)
    if len(after) <= len(before) or before != after[: len(before)]:
        raise ValueError("Not a continuation")
    question = tk.encode(
        "<|im_end|>\n<|im_start|>user\nRepeat your last answer. Only four digits.<|im_end|>\n<|im_start|>assistant\n<think></think>",
        parse_special=True,
    )
    prompt = after + question
    with engine(args) as call:

        def run(path, n):
            _, saved = call("RESTORE " + str(path), "RESTORED ")
            result, counts = call("GEN 12 " + ",".join(map(str, prompt)), "DONE ")
            if (
                int(saved[1]) != n
                or int(counts[8]) != n
                or int(counts[14]) != len(prompt) - n
            ):
                raise RuntimeError("Incorrect reuse counters")
            return result

        out = run(reply, len(after))
        control = run(parent, len(before))
        if not out or out != control:
            raise RuntimeError("GPU continuations disagree")
        print(
            "Matched GPU continuations. Reused",
            len(after),
            "and evaluated",
            len(question),
        )


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3:])
