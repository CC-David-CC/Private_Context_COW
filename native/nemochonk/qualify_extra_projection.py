"""Synthetic GPU screen of additional lookup matrices. Never selects runtime math."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
import triton
import triton.language as tl

from nano_lookup import _sum64
from nano_planes import _halves
from nano_speed import capture, reserve
from qualify_extra_weights import candidates, packed_strip
from weights import Release

GROUPS = {"recurrent-output": 32, "bridge-down": 28, "bridge-up": 28, "router": 28}


@triton.jit
def _project(
    x,
    start,
    low,
    pairs,
    tables,
    out,
    inspect,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    DUMP: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.arange(0, 16)
    k = tl.arange(0, 128)
    base = tl.load(start + tl.program_id(0) // (1024 // BN)).to(tl.int32)
    s0 = tl.full((16, BN), 0.0, tl.float32)
    s1 = tl.full((16, BN), 0.0, tl.float32)
    s2 = tl.full((16, BN), 0.0, tl.float32)
    for i in range(K // 128):
        group = n * (K // 128) + i
        a = tl.load(
            x + rows[:, None] * K + i * 128 + k[None, :], rows[:, None] < 4, 0.0
        )
        idx = group[:, None] * 128 + k[None, :]
        sf = tl.load(low + idx).to(tl.int32)
        p = tl.load(pairs + idx // 2).to(tl.int32)
        code = (p >> ((k[None, :] % 2) * 4)) & 15
        lut = tl.load(tables + group)
        extra = ((lut[:, None] >> ((code & 3) * 8)) & 255).to(tl.int32)
        exponent = tl.where(code >= 12, extra, code + base)
        bits = ((sf & 127) | ((sf & 128) << 8) | (exponent << 7)).to(tl.uint16)
        if DUMP:
            tl.store(inspect + idx, bits)
        lo, hi = _halves(bits.to(tl.bfloat16, bitcast=True), BN)
        left, right = _halves(a, 16)
        s0, s1, s2 = _sum64(left, lo, s0, s1, s2, BN)
        s0, s1, s2 = _sum64(right, hi, s0, s1, s2, BN)
    tl.store(out + rows[:, None] * N + n[None, :], (s0 + s1) + s2, rows[:, None] < 4)


def projected(x, w, packed, tile, inspect=None):
    width, inner = w.shape
    bn, warps = tile
    if x.shape != (4, inner) or width % bn or inner % 128 or not x.is_contiguous():
        raise ValueError("incorrect matrix extent")
    result = w.new_empty(4, width)
    _project[(width // bn,)](
        x,
        *packed,
        result,
        result if inspect is None else inspect,
        width,
        inner,
        bn,
        inspect is not None,
        num_warps=warps,
    )
    return result


def timing(graph, n):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(24):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / (24 * n)


def pack(cpu):
    planes = [[] for _ in range(4)]
    for strip in cpu.split(1024):
        encoded = packed_strip(strip.view(torch.uint16).numpy().reshape(-1))
        for parts, plane in zip(planes, encoded[:4], strict=True):
            parts.append(np.atleast_1d(plane))
    return [torch.from_numpy(np.concatenate(parts)).cuda() for parts in planes]


def bench(reader, group, names):
    import _nano_strata as ops

    router = group == "router"
    batch = []
    rejected = []
    settings = {
        "native": None,
        "16x1": (16, 1),
        "32x2": (32, 2),
        "32x4": (32, 4),
        "64x4": (64, 4),
    }
    if router:
        settings["bf16"] = None
    for name in names:
        cpu = reader.read(name)
        try:
            packed = pack(cpu)
        except ValueError as e:
            if "no shared range" not in str(e):
                raise
            rejected.append(name)
            continue
        w = cpu.cuda()
        x = torch.randn(4, w.shape[1], device="cuda", dtype=torch.bfloat16)
        restored = torch.empty_like(w, dtype=torch.uint16)
        dense = w.float() if router else w
        for tile in set(settings.values()) - {None}:
            restored.copy_(~w.view(torch.int16).to(torch.int32))
            projected(x, dense, packed, tile, restored)
            if not torch.equal(restored.view(torch.int16), w.view(torch.int16)):
                raise ValueError("lookup weight mismatch")
        batch.append((x, dense, w, packed))
    if len(rejected) != int(group == "recurrent-output"):
        raise ValueError("unexpected lookup coverage")
    reserve()
    graphs = {}
    for name, tile in settings.items():

        def run(name=name, tile=tile):
            if name == "native":
                return [
                    ops.dense(x.float() if router else x, dense, False)
                    for x, dense, w, p in batch
                ]
            if name == "bf16":
                return [ops.dense(x, w, True) for x, dense, w, p in batch]
            return [projected(x, dense, p, tile) for x, dense, w, p in batch]

        graphs[name] = capture(run)
    summary = {k: {"us": [], "changed": 0} for k in settings}
    for rep in range(10):
        for x, _, _, _ in batch:
            x.normal_()
        keys = list(graphs)
        order = keys[rep % len(keys) :] + keys[: rep % len(keys)]
        for key in order:
            dt = timing(graphs[key][0], len(batch))
            if rep >= 2:
                summary[key]["us"].append(dt)
        for key in keys[1:]:
            ref = graphs["native"][1]
            diffs = [
                (
                    a.view(torch.int32 if router else torch.int16)
                    != b.view(torch.int32 if router else torch.int16)
                ).sum()
                for a, b in zip(ref, graphs[key][1], strict=True)
            ]
            summary[key]["changed"] += int(torch.stack(diffs).sum().item())
    print(
        group,
        [(k, round(median(v["us"]), 3), v["changed"]) for k, v in summary.items()],
        flush=True,
    )
    return {
        "count": len(batch),
        "ineligible": rejected,
        "shape": list(w.shape),
        "per_arm": 10 * len(batch) * 4 * len(w),
        "trials": summary,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(313)
    reserve()
    results = {}
    with Release(args.root) as reader:
        for group, count in GROUPS.items():
            names = [n for g, n in candidates(reader) if g == group]
            if len(names) != count:
                raise ValueError("incorrect group size")
            results[group] = bench(reader, group, names)
    with args.out.open("x") as f:
        json.dump({"seed": 313, "results": results}, f, indent=2, allow_nan=False)
    print("PASS projection screen", flush=True)


if __name__ == "__main__":
    main()
