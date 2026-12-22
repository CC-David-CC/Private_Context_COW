"""Four scaled draft projections with native BF16 and two reconstruction layouts."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from nano_speed import capture, reserve
from pack_reconstruction import encode, expand
from qualify_extra_projection import timing
from qualify_extra_weights import candidates
from qualify_scale8 import compress
from reconstruction import TILES, Projection
from weights import Release


def build(reader, small):
    group = []
    for tag, key in candidates(reader):
        if tag != "draft-scaled" or tuple(reader.read(key).shape) not in TILES:
            continue
        scale = reader.read(key.removesuffix(".weight") + ".qscale_weight")
        codes = encode(reader.read(key), scale)
        dense = expand(codes, scale).cuda()
        wide = Projection(codes.cuda(), scale.cuda())
        thin = small(codes.cuda(), compress(scale).cuda())
        thin.tile()
        wide.tile()
        x = torch.randn(4, dense.shape[1], device="cuda", dtype=torch.bfloat16)
        group.append((x, dense, wide, thin))
    if len(group) != 4:
        raise ValueError("draft matrix count")
    return group


def run(group):
    import _nano_strata as ops

    variants = ("native", "reconstructed", "exponents")
    graphs = {}
    for i, k in enumerate(variants, 1):

        def replay(i=i):
            return [
                ops.dense(row[0], row[i], False) if i == 1 else row[i](row[0])
                for row in group
            ]

        graphs[k] = capture(replay)
    results = {k: {"us": [], "changed": 0} for k in variants}
    for rep in range(12):
        for x, *_ in group:
            x.normal_()
        j = rep % 3
        for k in variants[j:] + variants[:j]:
            dt = timing(graphs[k][0], len(group) // 4)
            if rep >= 3:
                results[k]["us"].append(dt)
        for k in variants[1:]:
            count = sum(
                (x.view(torch.int16) != y.view(torch.int16)).sum()
                for x, y in zip(graphs["native"][1], graphs[k][1], strict=True)
            )
            results[k]["changed"] += int(count.item())
    print(
        len(group),
        [(k, round(median(v["us"]), 3), v["changed"]) for k, v in results.items()],
        flush=True,
    )
    return results


@torch.inference_mode()
def main():
    import scale8

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(316)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    reserve()
    with Release(args.root) as reader:
        group = build(reader, scale8.Projection)
        hot = run(group)
        for _ in range(3):
            group.extend(build(reader, scale8.Projection))
        reserve()
        rotated = run(group)
    with args.out.open("x") as f:
        json.dump(
            {"seed": 316, "single": hot, "rotated": rotated},
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS draft screen", flush=True)


if __name__ == "__main__":
    main()
