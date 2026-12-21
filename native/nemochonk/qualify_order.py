"""Isolated Humming expert dispatch trial for one to four decode rows."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl

import fast_experts
import qualify_humming
from nano_speed import capture, reserve
from qualify_ops import native, same
from weights import Release


@triton.jit
def _active(
    ids,
    sorted_ids,
    experts,
    length,
    COUNT: tl.constexpr,
    TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    # Each active assignment examines its peers. Only the first occurrence
    # of an expert writes a tile. Each row has ten different assignments.
    j = tl.program_id(0)
    expert = tl.load(ids + j)
    offsets = tl.arange(0, WIDTH)
    matches = tl.load(ids + offsets, offsets < COUNT, other=-1) == expert
    if tl.min(tl.where(matches, offsets, COUNT), 0) == j:
        selected = matches.to(tl.int32)
        size = tl.sum(selected, 0)
        index = tl.cumsum(selected, 0) - 1
        base = tl.atomic_add(length, TILE)
        tl.store(sorted_ids + base + index, offsets, matches)
        pads = tl.arange(0, TILE)
        tl.store(sorted_ids + base + pads, COUNT, pads >= size)
        tl.store(experts + base // TILE, expert)


def active(ids, tile):
    if not (
        1 <= len(ids) <= 4
        and ids.shape[1:] == (10,)
        and ids.is_contiguous()
        and tile >= len(ids)
        and not tile & (tile - 1)
    ):
        raise ValueError("wrong route shape or tile")
    n = ids.numel()
    options = {"device": ids.device, "dtype": torch.int32}
    sorted_ids = torch.empty(n * tile, **options)
    experts = torch.empty(n, **options)
    length = torch.zeros((), **options)
    _active[(n,)](
        ids,
        sorted_ids,
        experts,
        length,
        n,
        tile,
        triton.next_power_of_2(n),
        num_warps=1,
    )
    return {
        "sorted_ids": sorted_ids,
        "expert_ids": experts,
        "num_tokens_padded": length,
    }


def elapsed(g):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(256):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 256


def compare(indexed, n, shared):
    x = torch.randn(n, 768, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(n, 512, device="cuda")
    if shared:
        logits[1:] = logits[0].clone()
    bias = torch.randn(512, device="cuda") * 0.01

    def run():
        return indexed.routed(x, logits, bias)

    control, expected = capture(run)
    with patch.object(qualify_humming, "order", active):
        for tile in {p["block_shape"][0] for _, p in indexed.layers}:
            qualify_humming.check_order(expected[1], tile)
    with patch.object(fast_experts, "order", active):
        candidate, observed = capture(run)
    trials = {"scan512": [], "active": []}
    for rep in range(8):
        order = [("scan512", control), ("active", candidate)]
        for name, graph in order if rep % 2 == 0 else reversed(order):
            trials[name].append(elapsed(graph))
        for a, b in zip(observed, expected, strict=True):
            same("expert output, IDs or scores", a, b)
    return {"rows": n, "shared": shared, "microseconds": trials}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(77)
    reserve()
    with Release(args.root) as release:
        indexed = fast_experts.Indexed(native, release.experts(5))
    results = [
        compare(indexed, n, shared) for n in range(1, 5) for shared in (True, False)
    ]
    reserve()
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)
    print("PASS", len(results))


if __name__ == "__main__":
    main()
