"""Run real single-GPU continuation checks with no external server."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch

from continuation import Image, Session, storage_bytes
from mtp import Draft
from nano import Nano
from profile_nano import execution_id


def checksum(image):
    return hashlib.sha256(image.dumps()).hexdigest()


def assert_same(actual, expected):
    if checksum(actual) != checksum(expected):
        wanted = dict(expected._items())
        changed = [
            k
            for k, v in actual._items()
            if not torch.equal(v.view(torch.uint8), wanted[k].view(torch.uint8))
        ]
        raise AssertionError(
            (changed[:10], (actual.logits - expected.logits).abs().max().item())
        )


def measure(s, ids, folder, arenas):
    root = s.feed(ids)
    pre = checksum(root)
    original = root.fork()
    start = time.perf_counter()
    child = root.fork()
    fork_us = (time.perf_counter() - start) * 1e6
    assert storage_bytes(root, child)["private"] == 0
    a = s.generate(18)
    expected = s.current
    s.restore(original, ids)
    prefix = s.generate(7)
    assert prefix == a[:7]
    mid = s.current
    b = s.feed([8, 21, 77])
    assert checksum(mid) != checksum(b) and checksum(root) == pre
    s.restore(child, ids)
    s.feed([1, 3, 6, 9])
    s.restore(mid, ids + prefix)
    tail = s.generate(len(a) - 7)
    assert prefix + tail == a
    assert_same(s.current, expected)
    path = folder / f"state-{int(s.draft is not None)}"
    mid.save(path)
    cold = Image.load(path, s, ids + prefix)
    assert_same(cold, mid)
    start = time.perf_counter()
    s.restore(cold, ids + prefix)
    restore_ms = (time.perf_counter() - start) * 1000
    assert s.generate(len(a) - 7) == tail
    assert_same(s.current, expected)
    s.restore(root, ids)
    s.feed(prefix)
    sibling = s.feed([8, 21, 77])
    assert_same(b, sibling)
    fresh = Session(s.model, s.draft, s.profile)
    independent = fresh.feed(ids + prefix + [8, 21, 77])
    assert_same(b, independent)
    print(
        "forced-feed vs decode max logit difference",
        (sibling.logits - b.logits).abs().max().item(),
    )
    print(
        json.dumps(
            {
                "mtp": s.draft is not None,
                "prompt": len(ids),
                "generated": a,
                "state_sha256": checksum(expected),
                "serialized": path.stat().st_size,
                "storage": storage_bytes(root, mid),
                "fork_us": fork_us,
                "restore_ms": restore_ms,
                "resume": "byte-identical",
                "live_gpu_bytes": arenas + torch.cuda.memory_allocated(),
                "strata_bytes": arenas,
            }
        )
    )
    return a, expected.logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("library")
    parser.add_argument("prompts", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    profile = execution_id(args.root, args.library, 32768)
    print("execution", profile)
    m = Nano(args.root, args.library)
    d = Draft(m, args.root)
    print("loaded")
    ids = json.loads(args.prompts.read_text())[1]["ids"]
    # Exercise partial pages after a full shared page.
    ids = ids[:1] + ids[1:] * 2
    with tempfile.TemporaryDirectory() as tmp:
        arenas = m.arena_bytes + d.arena_bytes
        ordinary, la = measure(Session(m, None, profile), ids, Path(tmp), arenas)
        speculative, lb = measure(Session(m, d, profile), ids, Path(tmp), arenas)
        print(
            "paired greedy IDs",
            ordinary == speculative,
            "final logit max",
            (la - lb).abs().max().item(),
        )
        assert ordinary == speculative and torch.equal(la, lb)


if __name__ == "__main__":
    main()
