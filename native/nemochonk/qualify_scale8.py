"""Isolated comparison for compact projection scales with the same reduction."""

import argparse
import json
from collections import defaultdict
from copy import copy
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

import reconstruction as original
from nano_speed import capture, reserve


def compress(s):
    if s.dtype != torch.float32:
        raise ValueError("expected float32 scales")
    exponents = (s.view(torch.int32) >> 23).to(torch.uint8)
    restored = (exponents.int() << 23).view(torch.float32)
    if not bool(((s > 0) & torch.isfinite(s) & (s == restored)).all()):
        raise ValueError("positive finite powers of two required")
    return exponents


def elapsed(graph):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(40):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / 40


def tune(shape, items, n):
    choices = [(16, 1), (16, 2), (32, 1), (32, 2), (32, 4), (64, 2), (64, 4), (128, 4)]
    refs = [a(x[:n]) for x, a, _ in items]
    graphs = {}
    for bn, warps in choices:
        for arm in (1, 2):
            kernels = []
            for entry, ref in zip(items, refs, strict=True):
                candidate = copy(entry[arm])
                candidate.bn, candidate.warps = bn, warps
                if not torch.equal(
                    candidate(entry[0][:n]).view(torch.int16), ref.view(torch.int16)
                ):
                    raise ValueError("changed projection while tuning")
                kernels.append((candidate, entry[0][:n]))

            def run(kernels=kernels):
                for candidate, x in kernels:
                    candidate(x)

            graphs[arm, bn, warps] = capture(run)[0]
    times = {key: [] for key in graphs}
    for rep in range(10):
        keys = list(graphs)
        keys = keys[rep:] + keys[:rep]
        for k in keys if rep % 2 == 0 else reversed(keys):
            us = elapsed(graphs[k]) / len(items)
            if rep > 1:
                times[k].append(us)
    best = [
        min(
            (median(v), bn, warps)
            for (kind, bn, warps), v in times.items()
            if kind == arm
        )
        for arm in (1, 2)
    ]
    print(shape, n, len(items), best, flush=True)
    return {
        "shape": shape,
        "rows": n,
        "count": len(items),
        "variants": [
            {"scale_bits": 32 if arm == 1 else 8, "bn": bn, "warps": warps, "us": v}
            for (arm, bn, warps), v in times.items()
        ],
    }


@torch.inference_mode()
def main():
    import scale8

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tune", action="store_true")
    args = p.parse_args()
    reserve()
    torch.manual_seed(280)
    torch.set_num_threads(2)
    groups = defaultdict(list)
    sizes = {"total_scales": 0, "decode_scales": 0}
    with safe_open(original.location(), framework="pt", device="cpu") as source:
        for key, sk in original.names(source.keys()).items():
            codes = source.get_tensor(key)
            scales = source.get_tensor(sk)
            packed = compress(scales)
            sizes["total_scales"] += scales.numel()
            if tuple(codes.shape) not in original.TILES:
                continue
            sizes["decode_scales"] += scales.numel()
            c = codes.cuda()
            a = original.Projection(c, scales.cuda())
            b = scale8.Projection(c, packed.cuda())
            a.tile()
            b.tile()
            b.codes = a.codes
            x = torch.randn(4, c.shape[1], device="cuda", dtype=torch.bfloat16)
            for n in range(1, 5):
                if not torch.equal(
                    a(x[:n]).view(torch.int16), b(x[:n]).view(torch.int16)
                ):
                    raise ValueError("changed projection bits")
            groups[tuple(c.shape)].append((x, a, b))
    if set(groups) != set(original.TILES) or sum(map(len, groups.values())) != 80:
        raise ValueError("incomplete projection coverage")
    samples = []
    for shape, items in groups.items():
        for n in (1, 4):
            if args.tune:
                samples.append(tune(shape, items, n))
                continue
            graphs = []
            for arm in (1, 2):

                def run(items=items, arm=arm, n=n):
                    for entry in items:
                        entry[arm](entry[0][:n])

                graphs.append(capture(run)[0])
            timings = [[], []]
            for rep in range(10):
                for j in (rep % 2, 1 - rep % 2):
                    us = elapsed(graphs[j]) / len(items)
                    if rep > 1:
                        timings[j].append(us)
            print(
                shape,
                n,
                len(items),
                *[round(median(v), 3) for v in timings],
                flush=True,
            )
            samples.append(
                {"shape": shape, "rows": n, "count": len(items), "us": timings}
            )
    reserve()
    with args.out.open("x") as f:
        json.dump({"counts": sizes, "samples": samples}, f, indent=2)
    print("PASS 80 x 4")


if __name__ == "__main__":
    main()
