"""Prefill one long MTP sequence and verify saved branches in a new process."""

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


def synced():
    torch.cuda.synchronize()
    return time.perf_counter()


def extension(prompt, body, start, end):
    # A deterministic stream of tokenized content with a complete request at
    # each frontier. This measures computation and restore, not recall.
    n = end - start - len(prompt)
    if n < 0:
        raise ValueError("checkpoints too close together")
    return prompt[:1] + (body * (1 + n // len(body)))[:n] + prompt[1:]


def write(session, folder, prompts, lengths):
    prompt = prompts[-1]["ids"]
    body = [i for p in prompts for i in p["ids"][p["ids"].index(3) + 1 : -1]]
    ids = []
    for length in lengths:
        path = folder / str(length)
        path.mkdir()
        more = extension(prompt, body, len(ids), length)
        start = synced()
        for offset in range(0, len(more), 8192):
            segment = more[offset : offset + 8192]
            image = session.feed(segment)
            ids.extend(segment)
            elapsed = synced() - start
            print(
                "prefill",
                len(ids),
                offset + len(segment),
                elapsed,
                (offset + len(segment)) / elapsed,
                flush=True,
            )
        image.save(path / "prefix.state")
        (path / "history.json").write_text(json.dumps(ids))
        start = synced()
        generated = session.generate(32)
        elapsed = synced() - start
        ids.extend(generated)
        record = {
            "prefix": length,
            "tokens": generated,
            "sha256": checksum(session.current),
            "seconds": elapsed,
            "tps": len(generated) / elapsed,
            "serialized": len(image),
            "storage": storage_bytes(image, session.current),
            "peak_gpu": torch.cuda.max_memory_allocated(),
        }
        (path / "result.json").write_text(json.dumps(record))
        print("write", json.dumps(record), flush=True)
        del image


def read(session, folder, length):
    path = folder / str(length)
    ids = json.loads((path / "history.json").read_text())
    record = json.loads((path / "result.json").read_text())
    if len(ids) != length or record["prefix"] != length:
        raise ValueError("wrong history length")
    start = synced()
    image = Image.load(path / "prefix.state", session, ids)
    session.restore(image, ids)
    reload_seconds = synced() - start
    generated = session.generate(32)
    if generated != record["tokens"] or checksum(session.current) != record["sha256"]:
        raise AssertionError("fresh-process continuation diverged")
    frontier = session.logits
    session.restore(image, ids)
    session.feed([7, 11, 23])
    session.restore(image, ids)
    # Independently step the target alone from the same saved target prefix.
    model = session.model
    logits = image.logits
    tokens = []
    start = synced()
    for _ in range(32):
        token = logits.argmax().item()
        tokens.append(token)
        logits = model.forward([token])[-1]
        if token == 2:
            break
    elapsed = synced() - start
    if tokens != generated or not torch.equal(frontier, logits):
        raise AssertionError("ordinary and speculative continuation diverged")
    print(
        "read",
        json.dumps(
            {
                "prefix": length,
                "reload": reload_seconds,
                "tokens": tokens,
                "target_tps": len(tokens) / elapsed,
                "sha256": record["sha256"],
                "max_logit_error": 0,
            }
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["write", "read"])
    parser.add_argument("root", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("lengths", type=int, nargs="+")
    args = parser.parse_args()
    if not all(0 < n <= 409600 - 32 for n in args.lengths):
        parser.error("reserve 32 positions for decode")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    profile = execution_id(args.root, "triton", 409600)
    print("execution", profile, flush=True)
    model = Nano(args.root, "triton", 409600)
    draft = Draft(model, args.root)
    if args.action == "write":
        write(
            Session(model, draft, profile),
            args.folder,
            json.loads(args.prompts.read_text()),
            args.lengths,
        )
    else:
        for length in args.lengths:
            read(Session(model, draft, profile), args.folder, length)


if __name__ == "__main__":
    main()
