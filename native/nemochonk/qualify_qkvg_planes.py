"""Test the three-accumulator schedule across all 32 recurrent projections."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from nano_planes import _plane_dot, pack
from nano_speed import capture, reserve
from weights import Release

WIDTH = 18432
SETTINGS = {"dense": None, "32x2": (32, 2), "64x4": (64, 4), "32x4": (32, 4)}


def read_matrix(reader, i):
    names = ["q", "k", "v", "o_gate"]
    rows = [reader.read(f"layers.{i}.attention.w{name}.weight") for name in names]
    matrix = torch.cat(rows)
    if matrix.shape != (WIDTH, 3072) or matrix.dtype != torch.bfloat16:
        raise ValueError("invalid recurrent projection")
    return matrix


def projected(x, w, data, setting, ops, restore=None):
    if not setting:
        return ops.dense(x, w, False)
    n, warps = setting
    # Match the prototype's output stride while writing only the live columns.
    out = torch.empty(4, 262144, dtype=torch.bfloat16, device=x.device)
    _plane_dot[(WIDTH // n,)](
        x,
        *data,
        out,
        restore if restore is not None else out,
        n,
        restore is not None,
        2,
        num_warps=warps,
    )
    return out[:, :WIDTH]


def elapsed(graph):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(8):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / (8 * 32)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    import _nano_strata as ops

    torch.manual_seed(286)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    reserve()
    group = []
    with Release(a.root) as reader:
        for i, kind in enumerate(reader.config["hybrid_layer_pattern"]):
            if kind != "M":
                continue
            w = read_matrix(reader, i)
            data = pack(w)
            dense = w.cuda()
            x = torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16)
            restore = torch.empty_like(dense, dtype=torch.uint16)
            projected(x, dense, data, (32, 4), ops, restore)
            if not torch.equal(restore.view(torch.int16), dense.view(torch.int16)):
                raise ValueError("weight recovery")
            group.append((x, dense, data))
    if len(group) != 32:
        raise ValueError("incomplete blocks")
    sizes = [sum(b.nbytes for b in item[2]) for item in group]
    print("checked", len(group), "packed bytes", sum(sizes), flush=True)
    graphs = {}
    for name, setting in SETTINGS.items():

        def run(setting=setting):
            return [projected(x, w, d, setting, ops) for x, w, d in group]

        graphs[name] = capture(run)
    summary = {name: {"changed": 0, "us": []} for name in SETTINGS}
    for trial in range(8):
        if trial:
            for x, _, _ in group:
                x.normal_()
        for name, (graph, results) in graphs.items():
            graph.replay()
            diffs = [
                (y.view(torch.int16) != ref.view(torch.int16)).sum()
                for y, ref in zip(results, graphs["dense"][1], strict=True)
            ]
            summary[name]["changed"] += sum(diffs).item()
    for rep in range(10):
        names = list(graphs)
        for key in names if rep % 2 == 0 else reversed(names):
            t = elapsed(graphs[key][0])
            if rep > 1:
                summary[key]["us"].append(t)
    reserve()
    for key, row in summary.items():
        print(key, round(median(row["us"]), 3), row["changed"], flush=True)
    with a.out.open("x") as f:
        json.dump({"packed_bytes": sum(sizes), "results": summary}, f, indent=2)
    print("PASS comparison")


if __name__ == "__main__":
    main()
