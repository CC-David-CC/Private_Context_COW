"""Bitwise CUDA vs Triton checks on SM120. Includes CUDA Graph replay timings."""

import argparse
from functools import partial
from pathlib import Path

import torch

import _nano_strata as native  # isort: skip
from experts import activation, fused_mxfp8, project, route, routed
from weights import Release


def same(name, a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        raise AssertionError((name, a.dtype, b.dtype, a.shape, b.shape))
    if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        delta = (a.float() - b.float()).abs()
        raise AssertionError((name, (a != b).sum().item(), delta.max().item()))


def check_inputs():
    # Every finite BF16 bit pattern in groups of 32, including denormals,
    # negative zero and values on power-of-two block boundaries.
    bits = torch.arange(65536, device="cuda").to(torch.uint16).view(torch.bfloat16)
    bits = bits.masked_fill(~bits.isfinite(), 0).view(-1, 32)
    same("bf16 sweep", native.quantize(bits), fused_mxfp8(bits))
    same("activation", native.activate(bits), activation(bits))
    for n in (1, 2, 3, 4, 16, 128, 256):
        values = torch.randn((n * 10, 768), device="cuda", dtype=torch.bfloat16)
        factors = torch.rand((n, 10), device="cuda")
        ref_sum = (
            (values.view(n, 10, 768).float() * factors.unsqueeze(-1)).sum(1).bfloat16()
        )
        same(("combine", n), native.combine(values, factors), ref_sum)
        x = torch.randn((n, 3072), dtype=torch.bfloat16, device="cuda")
        x[:, :32] = 448
        x[:, 1] = -0.0
        same(("quant", n), native.quantize(x), fused_mxfp8(x))
        for case in ("random", "ties", "large", "negative"):
            logits = torch.randn((n, 512), device="cuda")
            bias = torch.randn(512, device="cuda")
            if case == "ties":
                logits.zero_()
                bias.zero_()
            elif case == "large":
                logits.mul_(50)
                bias.zero_()
            elif case == "negative":
                bias.fill_(-2)
            weights, ids = native.route(logits, bias)
            ref, indices = route(logits, bias)
            same(("ids", n, case), ids, indices)
            same(("weights", n, case), weights, ref)
    print("quantization and routing matched", flush=True)


def timing(call):
    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(8):
            call()
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    for _ in range(10):
        graph.replay()
    stop.record()
    stop.synchronize()
    return round(start.elapsed_time(stop) * 1000 / 80, 3)


def cuda_projection(x, packed, scale, ids, first):
    return native.project(native.quantize(x), packed, scale, ids, first)


def check_routed(layer, tensors):
    for rows in (1, 2, 3, 4, 16, 256):
        x = torch.randn(rows, 768, device="cuda", dtype=torch.bfloat16)
        logits = torch.randn(rows, 512, device="cuda")
        bias = torch.randn(512, device="cuda")
        cuda = partial(native.routed, x, logits, bias, *tensors[0], *tensors[1])
        triton = partial(
            routed, x, tensors, logits, bias, precise=True, quantize=fused_mxfp8
        )
        for actual, expected in zip(cuda(), triton(), strict=True):
            same(("routed", layer, rows), actual, expected)
        if layer == 5 and rows in (1, 4, 256):
            print(
                "routed microseconds",
                rows,
                "Triton",
                timing(triton),
                "CUDA",
                timing(cuda),
                flush=True,
            )

    ids = torch.arange(10, device="cuda").view(1, 10)
    ids[0, 0] = -1
    ids[0, 1] = 512
    y = native.project(x[:1], *tensors[0], ids, True)
    if not y[:2].isnan().all() or not y[2:].isfinite().all():
        raise AssertionError("out-of-range experts")
    for call in (
        partial(native.quantize, x[:, :31].contiguous()),
        partial(native.quantize, x.float()),
        partial(native.route, logits, bias[:-1]),
        partial(native.project, x[:1], *tensors[1], ids, True),
        partial(native.combine, x, bias),
    ):
        try:
            call()
        except RuntimeError as error:
            if "invalid Nano" not in str(error):
                raise
        else:
            raise AssertionError("malformed input accepted")


def check_groups(tensors):
    # Replay a captured queue after changing every expert assignment.
    # Chunking into at most 63 rows forces the scalar projection for comparison.
    for first, (packed, scale) in zip((True, False), tensors, strict=True):
        for n in (64, 65, 256):
            x = native.quantize(
                torch.randn(
                    (n if first else n * 10, packed.size(-1) * 2),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
            )
            ids = torch.zeros((n, 10), device="cuda", dtype=torch.long)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = native.project(x, packed, scale, ids, first)
            for pattern in ("same", "spread", "invalid"):
                if pattern == "spread":
                    ids.copy_(torch.arange(n * 10, device="cuda").view(n, 10) % 512)
                elif pattern == "invalid":
                    ids[:, ::3] = -1
                    ids[-1, -1] = 512
                expected = torch.cat(
                    [
                        native.project(part, packed, scale, picks, first)
                        for part, picks in zip(
                            x.split(63 if first else 630), ids.split(63), strict=True
                        )
                    ]
                )
                for repeat in range(2):
                    actual.zero_()
                    graph.replay()
                    same(("group", first, n, pattern, repeat), actual, expected)
    print("36 grouped graph replays matched scalar projections", flush=True)


def check_projections(layer, tensors):
    cases = 0
    for first, (packed, scale) in zip((True, False), tensors, strict=True):
        k = packed.size(-1) * 2
        for n in (1, 2, 3, 4, 16, 256):
            for offset in range(0, 512, n * 10):
                ids = (
                    (torch.arange(n * 10, device="cuda") + offset)
                    .remainder(512)
                    .view(n, 10)
                )
                x = torch.randn(
                    (n if first else n * 10, k), dtype=torch.bfloat16, device="cuda"
                )
                if offset == 0:
                    x[0, ::4] = 448
                    x[0, 1::4] = -448
                    x[0, 2::4] = 2**-9
                    x[0, 3::4] = -(2**-9)
                    if n > 1:
                        ids[-1] = ids[0]
                        x[-1].zero_()

                cuda = partial(cuda_projection, x, packed, scale, ids, first)
                triton = partial(
                    project, x, packed, scale, ids, first, True, fused_mxfp8
                )
                same((layer, first, n, offset), cuda(), triton())
                if layer == 5 and offset == 0 and n in (1, 4, 256):
                    print(
                        "microseconds",
                        first,
                        n,
                        "Triton",
                        timing(triton),
                        "CUDA",
                        timing(cuda),
                        flush=True,
                    )
                cases += 1
    check_routed(layer, tensors)
    if layer == 5:
        check_groups(tensors)
    print("layer", layer, cases, "projections and 6 routed cases matched", flush=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.manual_seed(931)
    with torch.cuda.stream(torch.cuda.Stream()):
        check_inputs()
        with Release(args.root) as release:
            for layer in (5, -1):
                check_projections(layer, release.experts(layer))


if __name__ == "__main__":
    main()
