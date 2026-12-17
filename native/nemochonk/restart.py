"""Write and verify a strict continuation across separate process lifetimes."""

import argparse
import json
import time
from pathlib import Path

import torch

from continuation import Image, Session, storage_bytes
from mtp import Draft
from nano import Nano
from profile_nano import execution_id
from qualify import checksum


def run(args):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    capacity = max(32768, args.length + args.tokens)
    profile = execution_id(args.root, args.library, capacity)
    print("execution", profile, flush=True)
    model = Nano(args.root, args.library, capacity)
    draft = Draft(model, args.root)
    prompt = json.loads(args.prompts.read_text())[2]["ids"]
    if (
        not len(prompt) <= args.length <= model.capacity - args.tokens
        or args.tokens < 2
    ):
        raise ValueError("Invalid prefix or output length")
    # Repeat content tokens only, then append a complete chat prompt for timing.
    body = prompt[prompt.index(3) + 1 : -1]
    n = args.length - len(prompt)
    history = prompt[:1] + (body * (1 + n // len(body)))[:n] + prompt[1:]
    for mode in (None, draft):
        session = Session(model, mode, profile)
        name = "mtp" if mode else "base"
        state = args.folder / (name + ".state")
        record = args.folder / (name + ".json")
        if args.action == "write":
            # Untimed kernel warmup. Reset both models before installing the prefix.
            session.feed(prompt)
            session.generate(5)
            session = Session(model, mode, profile)
            start = time.perf_counter()
            image = session.feed(history)
            dt = time.perf_counter() - start
            image.save(state)
            print("prefill", name, len(history), dt, len(history) / dt, flush=True)
        else:
            start = time.perf_counter()
            image = Image.load(state, session, history)
            session.restore(image, history)
            print("reload", name, time.perf_counter() - start, flush=True)
        start = time.perf_counter()
        ids = session.generate(args.tokens, defer=True)
        torch.cuda.synchronize()
        end = time.perf_counter()
        dt = end - start
        session.publish()
        capture_ms = (time.perf_counter() - end) * 1000
        result = {
            "prefix": len(history),
            "tokens": ids,
            "sha256": checksum(session.current),
        }
        print(
            json.dumps(
                dict(
                    mode=name,
                    action=args.action,
                    decode_seconds=dt,
                    capture_ms=capture_ms,
                    tps=len(ids) / dt,
                    storage=storage_bytes(image, session.current),
                    serialized=state.stat().st_size,
                    peak_gpu=torch.cuda.max_memory_allocated(),
                    **result,
                )
            ),
            flush=True,
        )
        if args.action == "write":
            with record.open("x") as f:
                json.dump(result, f)
        elif result != json.loads(record.read_text()):
            raise AssertionError("Cold resume diverged from uninterrupted generation")
        if mode is None:
            baseline = ids
            frontier = session.logits
        else:
            print(
                "paired",
                baseline == ids,
                "max_logit_error",
                (frontier - session.logits).abs().max().item(),
            )
            assert baseline == ids and torch.equal(frontier, session.logits)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["write", "read"])
    p.add_argument("root")
    p.add_argument("library")
    p.add_argument("prompts", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--tokens", type=int, default=32)
    run(p.parse_args())
