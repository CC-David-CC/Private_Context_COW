"""Find candidate addition orders for two BF16 shapes using synthetic matrices.

The reference runs on the full shape. Compare a subset of its rows with
several tiled reductions before spending time on a fused decoder.
"""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from nano_speed import reserve
from reconstruction import _quarters


@triton.jit
def _parts(x, w, src, step, streams: tl.constexpr):
    rows = tl.arange(0, 16)
    n = tl.program_id(0) * 32 + tl.arange(0, 32)
    part = tl.program_id(1)
    z0 = tl.full((16, 32), 0.0, tl.float32)
    z1 = tl.full((16, 32), 0.0, tl.float32)
    z2 = tl.full((16, 32), 0.0, tl.float32)
    z3 = tl.full((16, 32), 0.0, tl.float32)
    for i in range(part, 48, step):
        cols = i * 64 + tl.arange(0, 64)
        a = tl.load(x + rows[:, None] * 3072 + cols[None, :], rows[:, None] < 4, 0.0)
        b = tl.load(w + n[:, None] * 3072 + cols[None, :])
        x0, x1, x2, x3 = _quarters(a, 16)
        w0, w1, w2, w3 = _quarters(b, 32)
        if streams == 1:
            z0 = tl.dot(a, tl.trans(b), z0)
        else:
            z0 = tl.dot(x0, tl.trans(w0), z0)
            z1 = tl.dot(x1, tl.trans(w1), z1)
            if streams == 2:
                z0 = tl.dot(x2, tl.trans(w2), z0)
                z1 = tl.dot(x3, tl.trans(w3), z1)
            else:
                z2 = tl.dot(x2, tl.trans(w2), z2)
                if streams == 3:
                    z0 = tl.dot(x3, tl.trans(w3), z0)
                else:
                    z3 = tl.dot(x3, tl.trans(w3), z3)
    idx = part * 4 * 512 + rows[:, None] * 512 + n[None, :]
    tl.store(src + idx, (z0 + z1) + (z2 + z3), rows[:, None] < 4)
    tl.store(src + step * 4 * 512 + idx, (z0 + z2) + (z1 + z3), rows[:, None] < 4)
    tl.store(src + step * 8 * 512 + idx, (z1 + z2) + (z0 + z3), rows[:, None] < 4)


def scan(ops, width):
    x = torch.randn(4, 3072, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(width, 3072, device="cuda", dtype=torch.bfloat16)
    # Keep full cuBLAS output precision even when studying a BF16 endpoint.
    logits = width == 262144
    ref = ops.dense(x, w, logits)[:, :512].contiguous()
    raw = ops.dense(x, w, True)[:, :512].contiguous()
    results = []
    for streams in (1, 2, 3, 4):
        for step in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20, 24, 32, 48):
            buf = torch.empty(3, step, 4, 512, device="cuda")
            _parts[(16, step)](x, w, buf, step, streams, num_warps=2)
            s = buf[:, 0]
            for i in range(1, step):
                s = s + buf[:, i]
            mismatch = (s.view(torch.int32) != raw.view(torch.int32)).sum((1, 2))
            target = (s.to(ref.dtype) != ref).sum((1, 2))
            for order, (a, b) in enumerate(
                zip(mismatch.tolist(), target.tolist(), strict=True)
            ):
                results.append(
                    {
                        "splits": step,
                        "streams": streams,
                        "order": order,
                        "fp32_diff": a,
                        "output_diff": b,
                    }
                )
    results.sort(key=lambda r: (r["output_diff"], r["fp32_diff"]))
    print(width, results[:2], flush=True)
    # Identify which 16-value fragments contribute before or after cancellation.
    x.fill_(1)
    w.zero_()
    idx = torch.arange(3072, device=x.device)
    w[idx, idx] = 1.0
    probes = {}
    for a, b in [
        (0, 16),
        (0, 32),
        (0, 48),
        (0, 64),
        (0, 128),
        (0, 192),
        (0, 256),
        (0, 512),
        (0, 1024),
        (0, 3071),
    ]:
        w[:3072, a] = 2.0**40
        w[:3072, b] = -(2.0**40)
        scores = ops.dense(x, w, logits)[0, :3072].tolist()
        probes[str(b)] = [
            [i, int(v)] for i, v in enumerate(scores) if i == 0 or v != scores[i - 1]
        ]
        w[:3072, a] = 0
        w[:3072, b] = 0
        w[a, a] = w[b, b] = 1.0
    return {"candidates": results[:12], "transitions": probes}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    import _nano_strata as ops

    torch.manual_seed(279)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    reserve()
    results = {width: scan(ops, width) for width in (262144, 18432)}
    reserve()
    with a.out.open("x") as f:
        json.dump(results, f, indent=2)
    print("PASS comparison")


if __name__ == "__main__":
    main()
