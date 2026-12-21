"""Time existing INT8 projection shapes on synthetic weights, independently of MTP."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from nano_head import _head
from nano_speed import capture, reserve

CONTROL = (64, 128, 4)
OPTIONS = [
    CONTROL,
    (64, 128, 2),
    (64, 64, 2),
    (64, 64, 4),
    (64, 256, 4),
    (32, 64, 1),
    (32, 64, 2),
    (32, 128, 1),
    (32, 128, 2),
    (32, 256, 2),
    (16, 128, 1),
    (16, 256, 1),
    (128, 64, 4),
    (128, 128, 4),
]


def screen(width, rows):
    # Eight distinct QKVG matrices avoid replaying 54 MiB out of L2.
    count = 8 if width == 18432 else 1
    x = torch.randn(count, rows, 3072, dtype=torch.bfloat16, device="cuda")
    weights = torch.randint(
        -127, 128, (count, width, 3072), device="cuda", dtype=torch.int8
    )
    scales = torch.rand(count, width, device="cuda") * 0.01
    graphs, records = {}, {}
    for tile in OPTIONS:
        n, k, w = tile

        def run(n=n, k=k, w=w):
            out = torch.empty(
                count,
                rows,
                width,
                device="cuda",
                dtype=torch.bfloat16 if width == 18432 else torch.float32,
            )
            for i in range(count):
                _head[(width // n, 1)](
                    x[i],
                    weights[i],
                    scales[i],
                    out[i],
                    rows,
                    width,
                    3072,
                    n,
                    k,
                    num_warps=w,
                )
            return out

        graph, result = capture(run)
        if tile == CONTROL:
            reference = result.clone()
        mismatches = (result != reference).sum().item()
        records[tile] = {"tile": tile, "mismatches": mismatches, "us": []}
        if not mismatches:
            graphs[tile] = (graph, result)
    for trial in range(8):
        order = list(graphs)
        order = order[trial:] + order[:trial]
        for tile in order if trial % 2 == 0 else reversed(order):
            graph, result = graphs[tile]
            graph.replay()
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(24):
                graph.replay()
            b.record()
            b.synchronize()
            if not torch.equal(result, reference):
                raise ValueError("inconsistent tile output")
            if trial:
                records[tile]["us"].append(a.elapsed_time(b) * 1000 / (24 * count))
    cost = {tile: median(records[tile]["us"]) for tile in graphs}
    best = min(cost, key=cost.get)
    print(width, rows, "control", cost[CONTROL], "best", best, cost[best], flush=True)
    return {
        "width": width,
        "rows": rows,
        "count": count,
        "records": list(records.values()),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.manual_seed(272)
    reserve()
    results = [screen(18432, 4), screen(262144, 4), screen(262144, 1)]
    reserve()
    with args.out.open("x") as output:
        json.dump(results, output, indent=2)
    print("PASS", len(results))


if __name__ == "__main__":
    main()
