"""Isolated cost of keeping expanded FP32 sparse index keys for long decode."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from nano import pack_rows
from nano_speed import capture, reserve
from qualify_ops import native, same
from qualify_scores import scores


def time_graph(graph):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(16):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / 16


def screen(n, active):
    rows = 4

    def make(m):
        return pack_rows(
            torch.randn(m, 128, device="cuda", dtype=torch.bfloat16), 1e-10
        )

    packed = make(n)
    keys = native.unpack_index(packed)
    q = native.round_query(torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16))
    w = torch.randn(rows, 4, device="cuda")

    def baseline():
        return native.rank_index(q, w, packed, active, False)

    def updated():
        keys[-active:].copy_(native.unpack_index(packed[-active:]))
        return native.select_prefix(scores(q, w, keys)[:active])

    def check(step):
        same(("selections", step), baseline(), updated())
        same(
            ("scores", step),
            native.rank_index(q, w, packed, active, True),
            scores(q, w, keys),
        )

    check("initial")
    graphs = {"original": capture(baseline), "tail": capture(updated)}
    # Both the updated tail and a replaced earlier page must reach the scorer.
    packed[-active:].copy_(make(active))
    for graph, _ in graphs.values():
        graph.replay()
    same("captured tail change", graphs["original"][1], graphs["tail"][1])
    check("tail")
    packed[:128].copy_(make(128))
    # Deliberate negative control, then rebuild the private scratch copy.
    stale = native.rank_index(q, w, packed, active, True)
    if torch.equal(stale.view(torch.uint8), scores(q, w, keys).view(torch.uint8)):
        raise AssertionError("earlier page substitution was not detected")
    keys.copy_(native.unpack_index(packed))
    check("refreshed")
    samples = {k: [] for k in graphs}
    for rep in range(10):
        for name in graphs if rep % 2 == 0 else reversed(graphs):
            micros = time_graph(graphs[name][0])
            if rep > 1:
                samples[name].append(micros)
    same("replay", graphs["original"][1], graphs["tail"][1])
    reserve()
    print(
        n,
        active,
        round(median(samples["original"]), 3),
        round(median(samples["tail"]), 3),
        flush=True,
    )
    return {
        "prefix": n,
        "active": active,
        "us": samples,
        "bytes_per_layer": keys.nbytes,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(304)
    reserve()
    results = []
    for n in (2049, 4096, 32768, 131072, 262144, 399968, 400000):
        for count in range(1, 5):
            results.append(screen(n, count))
    with a.out.open("x") as f:
        json.dump({"seed": 304, "samples": results}, f, indent=2, allow_nan=False)
    print("PASS synthetic index")


if __name__ == "__main__":
    main()
