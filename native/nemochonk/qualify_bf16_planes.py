"""Test exact decoding and projection cost separately on the BF16 output head."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from nano_planes import _plane_dot, pack
from nano_speed import capture, reserve
from weights import Release


def column_order():
    order = torch.arange(3072).reshape(-1, 8, 16)
    src = torch.empty(24, 128, dtype=torch.long)
    src[:, ::2] = order[:, [0, 3, 4, 7]].reshape(24, 64)
    src[:, 1::4] = order[:, [1, 5]].reshape(24, 32)
    src[:, 3::4] = order[:, [2, 6]].reshape(24, 32)
    return src.flatten()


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
    method = p.add_mutually_exclusive_group()
    method.add_argument("--ordered", action="store_true")
    method.add_argument("--fragments", action="store_true")
    args = p.parse_args()
    import _nano_strata as ops

    torch.manual_seed(276)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    reserve()
    with Release(args.root) as reader:
        weight = reader.read("output.weight")
        order = column_order()
        packed = pack(weight.index_select(1, order) if args.ordered else weight)
        gpu_order = order.cuda()
        dense = weight.cuda()
    x = torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16)
    ref = ops.dense(x, dense, True)
    recovered = torch.empty_like(dense, dtype=torch.uint16)

    def project(n, warps, dump=False):
        y = torch.empty_like(ref)
        _plane_dot[(len(dense) // n,)](
            x.index_select(1, gpu_order) if args.ordered else x,
            *packed,
            y,
            recovered,
            n,
            dump,
            2 if args.fragments else int(args.ordered),
            num_warps=warps,
        )
        return y

    project(32, 2, True)
    expect = dense.index_select(1, gpu_order) if args.ordered else dense
    if not torch.equal(recovered.view(torch.int16), expect.view(torch.int16)):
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
    if args.ordered or args.fragments:
        for _ in range(7):
            x.normal_()
            reference = ops.dense(x, dense, True)
            for key, (g, y) in graphs.items():
                g.replay()
                extra = (
                    (y.view(torch.int32) != reference.view(torch.int32)).sum().item()
                )
                results[key]["extra_mismatches"] = (
                    results[key].get("extra_mismatches", 0) + extra
                )
        print(
            "extra mismatches",
            [v["extra_mismatches"] for v in results.values()],
            flush=True,
        )
    reserve()
    with args.output.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print("PASS weight check and timing")


if __name__ == "__main__":
    main()
