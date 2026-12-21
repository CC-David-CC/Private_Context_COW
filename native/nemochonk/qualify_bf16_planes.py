"""Test exact decoding and projection cost separately on the BF16 output head."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
import triton
import triton.language as tl

from nano_speed import capture, reserve
from roofline.bf16_planes import encode
from weights import Release


@triton.jit
def _plane_dot(
    x,
    start,
    low,
    pairs,
    offsets,
    exceptions,
    out,
    inspect,
    BN: tl.constexpr,
    DUMP: tl.constexpr,
):
    # One strip is 1024 rows. Each row has 24 independent blocks of 128.
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.arange(0, 16)
    k = tl.arange(0, 128)
    base = tl.load(start + tl.program_id(0) // (1024 // BN)).to(tl.int32)
    acc = tl.full((16, BN), 0.0, tl.float32)
    for i in range(24):
        group = n * 24 + i
        a = tl.load(
            x + rows[:, None] * 3072 + i * 128 + k[None, :], rows[:, None] < 4, 0.0
        )
        idx = group[:, None] * 128 + k[None, :]
        sf = tl.load(low + idx).to(tl.int32)
        p = tl.load(pairs + idx // 2).to(tl.int32)
        code = (p >> ((k[None, :] % 2) * 4)) & 15
        mask = code == 15
        at = tl.load(offsets + group).to(tl.int32)
        rank = tl.cumsum(mask.to(tl.int32), axis=1)
        extra = tl.load(exceptions + at[:, None] + rank - 1, mask, 0).to(tl.int32)
        exponent = tl.where(mask, extra, code + base)
        bits = ((sf & 127) | ((sf & 128) << 8) | (exponent << 7)).to(tl.uint16)
        if DUMP:
            tl.store(inspect + idx, bits)
        b = bits.to(tl.bfloat16, bitcast=True)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(out + rows[:, None] * 262144 + n[None, :], acc, rows[:, None] < 4)


def pack(w):
    planes = [[] for _ in range(5)]
    pos = 0
    for part in w.split(1024):
        data = encode(part.view(torch.uint16).numpy().reshape(-1))
        data[3][:] += pos
        pos += data[4].size
        for store, plane in zip(planes, data, strict=True):
            store.append(torch.from_numpy(np.atleast_1d(plane)).cuda())
    return tuple(torch.cat(items) for items in planes)


def elapsed(graph):
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(10):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 100


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    import _nano_strata as ops

    torch.manual_seed(276)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    reserve()
    with Release(args.root) as reader:
        weight = reader.read("output.weight")
        packed = pack(weight)
        dense = weight.cuda()
    x = torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16)
    ref = ops.dense(x, dense, True)
    recovered = torch.empty_like(dense, dtype=torch.uint16)

    def project(n, warps, dump=False):
        y = torch.empty_like(ref)
        _plane_dot[(len(dense) // n,)](
            x, *packed, y, recovered, n, dump, num_warps=warps
        )
        return y

    project(32, 2, True)
    if not torch.equal(recovered.view(torch.int16), dense.view(torch.int16)):
        raise ValueError("decoded weight mismatch")
    print("all BF16 output weights reproduced", flush=True)
    graphs = {"original": capture(lambda: ops.dense(x, dense, True))}
    for n, warps in [(16, 1), (32, 2), (64, 4), (32, 4)]:
        graphs[f"{n}x{warps}"] = capture(lambda n=n, w=warps: project(n, w))
    results = {}
    for key, (graph, y) in graphs.items():
        results[key] = {
            "us": [],
            "changed_logits": (y.view(torch.int32) != ref.view(torch.int32))
            .sum()
            .item(),
            "max_abs": (y - ref).abs().max().item(),
            "top1": (y.argmax(-1) == ref.argmax(-1)).sum().item(),
        }
    for rep in range(8):
        keys = list(graphs)
        for key in keys if rep % 2 == 0 else reversed(keys):
            t = elapsed(graphs[key][0])
            if rep:
                results[key]["us"].append(t)
    for k, row in results.items():
        print(k, median(row["us"]), row["changed_logits"], row["top1"], flush=True)
    reserve()
    with args.output.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print("PASS weight check and timing")


if __name__ == "__main__":
    main()
