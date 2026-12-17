"""Check paired and grouped-product kernels on the same original routed tensors."""

import argparse
from pathlib import Path

import torch

from experts import _project, mxfp8, project
from weights import Release


@torch.inference_mode()
def check(experts):
    cases = 0
    for first, (weights, scales) in zip((True, False), experts, strict=True):
        _, n, width = weights.shape
        k = 2 * width
        for rows in (1, 2, 3, 4, 16):
            for offset in range(0, 512, rows * 10):
                ids = (
                    (torch.arange(rows * 10, device="cuda") + offset)
                    .remainder(512)
                    .reshape(rows, 10)
                )
                x = torch.randn(
                    (rows if first else ids.numel(), k),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                if offset == 0:
                    # Stress cancellation with the two extreme nonzero E4M3
                    # magnitudes in each group. Include duplicate expert IDs.
                    x[0, ::4] = 448
                    x[0, 1::4] = -448
                    x[0, 2::4] = 2**-9
                    x[0, 3::4] = -(2**-9)
                    if rows > 1:
                        ids[-1] = ids[0]
                        x[-1].zero_()
                actual = project(x, weights, scales, ids, first, True)
                expected = torch.empty_like(actual)
                _project[(n, ids.numel())](
                    mxfp8(x).contiguous(),
                    weights,
                    scales,
                    ids,
                    expected,
                    n,
                    k,
                    first,
                    128 if first else 512,
                    True,
                )
                if not torch.equal(
                    actual.view(torch.uint8), expected.view(torch.uint8)
                ):
                    raise AssertionError(
                        (first, rows, offset, (actual != expected).sum().item())
                    )
                cases += 1
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.manual_seed(931)
    with Release(args.root) as release:
        for layer in (5, -1):
            print(
                layer, check(release.experts(layer)), "matched projections", flush=True
            )


if __name__ == "__main__":
    main()
