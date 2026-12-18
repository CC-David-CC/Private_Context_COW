"""Prefill one long sequence and verify saved branches in a new process."""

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


def write(session, folder, prompts, lengths, resume_from=None):
    prompt = prompts[-1]["ids"]
    body = [i for p in prompts for i in p["ids"][p["ids"].index(3) + 1 : -1]]
    ids = []
    if resume_from is not None:
        path = folder / str(resume_from)
        ids = json.loads((path / "history.json").read_text())
        record = json.loads((path / "result.json").read_text())
        if len(ids) != resume_from or record["prefix"] != resume_from:
            raise ValueError("wrong restart prefix")
        session.restore(Image.load(path / "prefix.state", session, ids), ids)
        generated = session.generate(32)
        if (
            generated != record["tokens"]
            or checksum(session.current) != record["sha256"]
        ):
            raise AssertionError("restart continuation diverged")
        ids.extend(generated)
        print("verified restart", resume_from, record["sha256"], flush=True)
    for length in lengths:
        path = folder / str(length)
        path.mkdir()
        more = extension(prompt, body, len(ids), length)
        start = synced()
        for offset in range(0, len(more), 8192):
            segment = more[offset : offset + 8192]
            session.feed(segment, defer=True)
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
        first_token = session.logits.argmax().item()
        ttft = synced() - start
        capture_start = synced()
        image = session.publish()
        prefix_capture_ms = (synced() - capture_start) * 1000
        fork_start = time.perf_counter_ns()
        child = image.fork()
        fork_ns = time.perf_counter_ns() - fork_start
        if child is not image:
            raise AssertionError("fork copied the immutable prefix")
        del child
        save_start = synced()
        image.save(path / "prefix.state")
        save_seconds = synced() - save_start
        (path / "history.json").write_text(json.dumps(ids))
        start = synced()
        generated = session.generate(32, defer=True)
        end = synced()
        elapsed = end - start
        if generated[0] != first_token:
            raise AssertionError("frontier prediction changed")
        session.publish()
        capture_ms = (synced() - end) * 1000
        ids.extend(generated)
        arenas = session.model.arena_bytes + getattr(session.draft, "arena_bytes", 0)
        record = {
            "prefix": length,
            "tokens": generated,
            "sha256": checksum(session.current),
            "decode_seconds": elapsed,
            "input_count": len(more),
            "prefill_seconds": ttft,
            "input_tps": len(more) / ttft,
            "resident_fork_ns": fork_ns,
            "save_seconds": save_seconds,
            "verified_rows": session.last_target_rows,
            "strata_bytes": arenas,
            "reserved_gpu": arenas + torch.cuda.max_memory_reserved(),
            "prefix_capture_ms": prefix_capture_ms,
            "capture_ms": capture_ms,
            "tps": len(generated) / elapsed,
            "serialized": len(image),
            "storage": storage_bytes(image, session.current),
            "peak_gpu": arenas + torch.cuda.max_memory_allocated(),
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
    start = synced()
    session.restore(image, ids)
    resident_restore_seconds = synced() - start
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
        raise AssertionError("target and restored continuation diverged")
    print(
        "read",
        json.dumps(
            {
                "prefix": length,
                "reload": reload_seconds,
                "resident_restore": resident_restore_seconds,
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
    parser.add_argument(
        "--graph", action="store_true", help="ordinary decode only, no draft weights"
    )
    parser.add_argument(
        "--resume-from",
        type=int,
        help="verify and continue a previously written prefix",
    )
    parser.add_argument(
        "--graph-mtp",
        action="store_true",
        help="capture ordinary and four-row verification graphs",
    )
    parser.add_argument(
        "--wide",
        action="store_true",
        help="use 256-row graph prefill with --graph or --graph-mtp",
    )
    parser.add_argument(
        "--strata",
        action="store_true",
        help="use native Strata weight placement with --wide",
    )
    parser.add_argument("--capacity", type=int, default=409600)
    args = parser.parse_args()
    limit = 1048576 if args.wide else 409600
    if not 1 <= args.capacity <= limit:
        parser.error(f"capacity must be in [1, {limit}]")
    if len(set(args.lengths)) != len(args.lengths) or args.lengths != sorted(
        args.lengths
    ):
        parser.error("supply strictly increasing prefix lengths")
    if args.strata and not args.wide:
        parser.error("--strata requires --wide")
    if args.wide and not (args.graph or args.graph_mtp):
        parser.error("--wide requires --graph or --graph-mtp")
    if args.graph and args.graph_mtp:
        parser.error("choose either --graph or --graph-mtp")
    if args.resume_from is not None and (
        args.action != "write" or not 0 < args.resume_from < args.lengths[0]
    ):
        parser.error("resume requires a smaller saved prefix in write mode")
    if not all(0 < n <= args.capacity - 32 for n in args.lengths):
        parser.error("reserve 32 positions for decode")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    mode = "graph" if args.graph or args.graph_mtp else "triton"
    if args.wide:
        mode = "strata" if args.strata else "wide"
    profile = execution_id(args.root, mode, args.capacity)
    print("execution", profile, flush=True)
    model = Nano(args.root, mode, args.capacity)
    draft = None if args.graph else Draft(model, args.root)
    if args.action == "write":
        write(
            Session(model, draft, profile),
            args.folder,
            json.loads(args.prompts.read_text()),
            args.lengths,
            args.resume_from,
        )
    else:
        for length in args.lengths:
            read(Session(model, draft, profile), args.folder, length)


if __name__ == "__main__":
    main()
