"""Experimental row-scaled INT8 projections for approximate profiles only."""

import torch
import triton
import triton.language as tl


@triton.jit
def _head(
    x,
    weights,
    scales,
    out,
    rows: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    bn: tl.constexpr,
    bk: tl.constexpr,
):
    row = tl.program_id(1) * 16 + tl.arange(0, 16)
    col = tl.program_id(0) * bn + tl.arange(0, bn)
    acc = tl.full((16, bn), 0.0, tl.float32)
    for t in range(k // bk):
        p = t * bk + tl.arange(0, bk)
        a = tl.load(x + row[:, None] * k + p[None, :], row[:, None] < rows, 0.0)
        b = tl.load(weights + col[:, None] * k + p[None, :]).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(b), acc)
    factors = tl.load(scales + col)
    tl.store(
        out + row[:, None] * n + col[None, :],
        acc * factors[None, :],
        row[:, None] < rows,
    )


class RowInt8:
    def __init__(self, weight, *, logits):
        shape = (262144 if logits else 18432, 3072)
        if weight.shape != shape or weight.dtype != torch.bfloat16:
            raise ValueError("unexpected Nano projection")
        self.dtype = torch.float32 if logits else torch.bfloat16
        levels = 127
        self.codes = torch.empty_like(weight, dtype=torch.int8)
        self.scale = weight.new_empty(len(weight), dtype=torch.float32)
        for i in range(0, len(weight), 4096):
            w = weight[i : i + 4096].float()
            peak = w.abs().amax(1)
            scale = torch.where(peak == 0, 1.0, peak / levels)
            self.codes[i : i + 4096].copy_(
                (w / scale[:, None]).round().clamp(-levels, levels)
            )
            self.scale[i : i + 4096].copy_(scale)

    def __call__(self, x):
        if x.ndim != 2 or x.shape[1] != 3072 or x.dtype != torch.bfloat16:
            raise ValueError("invalid head input")
        out = x.new_empty((len(x), len(self.codes)), dtype=self.dtype)
        _head[(len(self.codes) // 64, triton.cdiv(len(x), 16))](
            x.contiguous(),
            self.codes,
            self.scale,
            out,
            len(x),
            len(self.codes),
            3072,
            64,
            128,
            num_warps=4,
        )
        return out
