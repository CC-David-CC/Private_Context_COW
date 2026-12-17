"""Exercise Nano through the repository's immutable history and checkpoint API."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experimental/branching_context/src")
)
from pcc_backend import open_model


def check(api, ids):
    root = api.create(ids)
    original = api.next_logits(root)
    left = api.feed(root, (45, 79))
    right = api.feed(root, (5, 90, 2))
    assert api.history(left) == tuple(ids) + (45, 79)
    assert api.history(right) == tuple(ids) + (5, 90, 2)
    assert api.next_logits(root) == original
    assert api.next_logits(left) != api.next_logits(right)
    api.checkpoint(left)
    expected = api.next_logits(left)
    before = api.backend.stats["consumed_tokens"]
    api.cache.clear()
    assert api.next_logits(left) == expected
    assert api.backend.stats["consumed_tokens"] == before
    print("siblings isolated, disk restore with zero consumed tokens")
    start = api.start_generation(
        root, {"temperature": 0.0, "eos_tokens": [2]}, "nano-greedy"
    )
    mid = api.generate(start, 3).snapshot_id
    api.checkpoint(mid)
    full = api.generate(mid, 4)
    api.cache.clear()
    streamed = list(api.stream(mid, 4))
    assert tuple(t for _, t in streamed) == full.accepted_tokens
    assert tuple(i for i, _ in streamed) == full.boundaries
    assert api.history(full.snapshot_id) == api.history(mid) + full.accepted_tokens
    print("stream and generate identical", full.accepted_tokens)
    api.evict_all()
    assert api.next_logits(left) == expected
    print("eviction and replay identical", api.backend.stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("library")
    parser.add_argument("prompts", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as temp:
        api = open_model(args.root, args.library, temp, draft=True)
        print("opened", api.profile)
        try:
            check(api, json.loads(args.prompts.read_text())[0]["ids"])
        finally:
            api.backend.close()
