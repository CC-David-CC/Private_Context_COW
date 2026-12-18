"""Compare graph prefill widths with the four-row schedule on one GPU."""

import argparse
import json
import time
from pathlib import Path

import torch

from continuation import Image, Session
from mtp import Draft
from nano import Nano
from profile_nano import execution_id
from qualify import checksum
from qualify_graph import digest, extension


def measure(session, ids, width, traced):
    model = session.model
    model.prefill_width = width
    routes = {}
    hidden = []
    forward = model.forward

    def record(*args, **kwargs):
        result = forward(*args, **kwargs)
        hidden.append(model.hidden)
        for layer, pair in model.trace.items():
            routes.setdefault(layer, []).append(pair)
        return result

    if traced:
        model.trace = {}
        model.forward = record
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        session.feed(ids, defer=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    finally:
        if traced:
            model.trace = None
            del model.forward
    state = checksum(session.publish())
    if not traced:
        return len(ids) / elapsed, state
    routing = {
        layer: tuple(digest(torch.cat(rows)) for rows in zip(*pairs, strict=True))
        for layer, pairs in routes.items()
    }
    return state, routing, digest(torch.cat(hidden))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("--length", type=int, default=4099)
    parser.add_argument(
        "--widths", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512]
    )
    parser.add_argument("--mtp", action="store_true")
    a = parser.parse_args()
    prompt = json.loads(a.prompts.read_text())[-1]["ids"]
    if not len(prompt) <= a.length <= 32768 or any(
        w < 4 or w % 4 or w > 512 for w in a.widths
    ):
        parser.error("use multiples of four through 512 and a prefix up to 32768")
    ids = extension(prompt, a.length)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    profile = execution_id(a.root, "wide", 32768)
    model = Nano(a.root, "wide", 32768)
    draft = Draft(model, a.root) if a.mtp else None
    reference = None
    for width in [4, *a.widths]:
        actual = measure(Session(model, draft, profile), ids, width, True)
        if reference is None:
            reference = actual

        tps, state = measure(Session(model, draft, profile), ids, width, False)
        if state != actual[0]:
            raise AssertionError(f"width {width} changed untraced state")
        # Match the uninterrupted chunk boundaries exactly. Move the same
        # workspace to a sibling before reading the parent back from bytes.
        split = (len(ids) // 2 // width) * width
        if split:
            session = Session(model, draft, profile)
            seed = session.feed(ids[:split])
            saved = seed.dumps()
            session.feed([11, 19, 7])
            restored = Image.loads(saved, session, ids[:split])
            session.restore(restored, ids[:split])
            if checksum(session.feed(ids[split:])) != state or seed.dumps() != saved:
                raise AssertionError(f"width {width} failed sibling restore")
        print(
            json.dumps(
                {
                    "width": width,
                    "restored_at": split,
                    "matches_four_rows": actual == reference,
                    "length": len(ids),
                    "mtp": a.mtp,
                    "tps": tps,
                    "state": state,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
