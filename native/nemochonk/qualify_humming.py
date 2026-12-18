"""Measure indexed experts against Strata on layer 5 of the original release."""

import argparse
from pathlib import Path

import torch

from fast_experts import Indexed, order
from qualify_ops import native, timing
from weights import Release


def check_order(ids, tile):
    schedule = order(ids, tile)
    count = schedule["num_tokens_padded"].item()
    rows = schedule["sorted_ids"][:count]
    experts = schedule["expert_ids"][: count // tile].repeat_interleave(tile)
    live = rows != ids.numel()
    slots = rows[live].long()
    if count % tile or not torch.equal(
        slots.sort().values, torch.arange(ids.numel(), device=ids.device)
    ):
        raise AssertionError("lost, duplicated or misaligned assignment")
    if not torch.equal(ids.flatten()[slots], experts[live].long()):
        raise AssertionError("wrong expert assigned")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(77)
    with Release(args.root) as release:
        packs = release.experts(5)
    cases = []
    for rows in (256, 4, 1, 21, 2, 3, 64, 255):
        x = torch.randn((rows, 768), device="cuda", dtype=torch.bfloat16)
        logits = torch.randn((rows, 512), device="cuda")
        bias = torch.randn(512, device="cuda") * 0.01
        if rows == 64:
            logits.zero_()
            bias.zero_()
        if rows == 255:
            logits.fill_(-100)
            logits.scatter_(
                1, torch.arange(rows * 10, device="cuda").reshape(rows, 10) % 512, 100
            )

        def baseline(x=x, logits=logits, bias=bias):
            return native.routed(x, logits, bias, *packs[0], *packs[1])

        cases.append((x, logits, bias, baseline(), timing(baseline)))
    fast = Indexed(native, packs)
    for x, logits, bias, (expected, ids, weights), micros in cases:
        for tile in {p["block_shape"][0] for _, p in fast.layers}:
            check_order(ids, tile)

        def candidate(x=x, logits=logits, bias=bias):
            return fast.routed(x, logits, bias)

        actual, routes, factors = candidate()
        if not torch.equal(ids, routes) or not torch.equal(weights, factors):
            raise AssertionError("routing changed")
        if not torch.isfinite(actual).all() or any(
            not torch.equal(actual, candidate()[0]) for _ in range(20)
        ):
            raise AssertionError("nonfinite or unstable output")
        delta = actual.float() - expected.float()
        print(
            len(x),
            "rows, microseconds",
            micros,
            timing(candidate),
            "max",
            delta.abs().max().item(),
            "relative L2",
            (delta.norm() / expected.float().norm()).item(),
            flush=True,
        )


if __name__ == "__main__":
    main()
