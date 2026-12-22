"""Direct exponent lookup for Exact four-row vocabulary and recurrent projections."""

from copy import copy

import numpy as np
import torch
import triton
import triton.language as tl

from nano_planes import _halves
from nano_speed import Window, reserve
from reconstruction import _quarters
from roofline.lut_planes import encode

HEAD = 262144
RECURRENT = 18432


@triton.jit
def _sum64(a, b, x, y, z, BN: tl.constexpr):
    a0, a1, a2, a3 = _quarters(a, 16)
    b0, b1, b2, b3 = _quarters(b, BN)
    x = tl.dot(a0, tl.trans(b0), x)
    y = tl.dot(a1, tl.trans(b1), y)
    z = tl.dot(a2, tl.trans(b2), z)
    x = tl.dot(a3, tl.trans(b3), x)
    return x, y, z


@triton.jit
def _dot(
    x, start, low, pairs, tables, out, inspect, WIDTH: tl.constexpr, DUMP: tl.constexpr
):
    n = tl.program_id(0) * 32 + tl.arange(0, 32)
    rows = tl.arange(0, 16)
    k = tl.arange(0, 128)
    base = tl.load(start + tl.program_id(0) // 32).to(tl.int32)
    s0 = tl.full((16, 32), 0.0, tl.float32)
    s1 = tl.full((16, 32), 0.0, tl.float32)
    s2 = tl.full((16, 32), 0.0, tl.float32)
    for i in range(24):
        group = n * 24 + i
        a = tl.load(
            x + rows[:, None] * 3072 + i * 128 + k[None, :], rows[:, None] < 4, 0.0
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
        lo, hi = _halves(bits.to(tl.bfloat16, bitcast=True), 32)
        left, right = _halves(a, 16)
        s0, s1, s2 = _sum64(left, lo, s0, s1, s2, 32)
        s0, s1, s2 = _sum64(right, hi, s0, s1, s2, 32)
    tl.store(
        out + rows[:, None] * WIDTH + n[None, :], (s0 + s1) + s2, rows[:, None] < 4
    )


def pack(weight):
    planes = [[] for _ in range(4)]
    for part in weight.split(1024):
        data = encode(part.view(torch.uint16).numpy().reshape(-1))
        for store, plane in zip(planes, data[:4], strict=True):
            store.append(torch.from_numpy(np.atleast_1d(plane)).cuda())
    return tuple(torch.cat(items) for items in planes)


class Projection:
    def __init__(self, model, weight, width):
        if (
            width not in (HEAD, RECURRENT)
            or weight.shape != (width, 3072)
            or weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or not weight.is_contiguous()
        ):
            raise ValueError("invalid lookup projection")
        reserve()
        self.width = width
        self.data = pack(weight.cpu())
        self.dtype = torch.float32 if width == HEAD else torch.bfloat16
        x = model.embed[:4].contiguous()
        recovered = torch.empty_like(weight, dtype=torch.uint16)
        y = self._apply(x, recovered)
        if not torch.equal(recovered.view(torch.int16), weight.view(torch.int16)):
            raise ValueError("lookup weight mismatch")
        ref = model.ops.dense(x, weight, width == HEAD)
        for result in (y, self(x)):
            if not torch.equal(result.view(torch.uint8), ref.view(torch.uint8)):
                raise ValueError("lookup arithmetic mismatch")
        reserve()

    def _apply(self, x, recovered=None):
        if (
            x.shape != (4, 3072)
            or x.dtype != torch.bfloat16
            or x.device != self.data[0].device
            or not x.is_contiguous()
        ):
            raise ValueError("expected four contiguous BF16 rows")
        out = torch.empty((4, self.width), device=x.device, dtype=self.dtype)
        _dot[(self.width // 32,)](
            x,
            *self.data,
            out,
            recovered if recovered is not None else out,
            self.width,
            recovered is not None,
            num_warps=4,
        )
        return out

    def __call__(self, x):
        return self._apply(x)


@torch.inference_mode()
def install_windows(draft):
    model = draft.target
    recurrent = [b for b in model.blocks if b.kind == "M"]
    if (
        model.math != "exact"
        or model.fast_head is not None
        or not model.short_graphs
        or model.position
        or draft.position
        or len(recurrent) != 32
        or any(getattr(b, "fast_qkvg", None) is not None for b in recurrent)
    ):
        raise ValueError("configure lookup windows on a fresh Exact instance")
    # Share only existing state addresses. Long and visual paths keep dense inputs.
    view = copy(model)
    view.fast_head = Projection(model, model.out, HEAD)
    view.blocks = [copy(block) for block in model.blocks]
    projections = []
    for block in view.blocks:
        if block.kind == "M":
            block.fast_qkvg = Projection(model, block.qkvg, RECURRENT)
            projections.append(block.fast_qkvg)
    windows = {}
    for count, width in model.short_graphs:
        reserve()
        slots = None if count == 1 else draft.slots
        windows[count, width] = Window(view, slots, count, width)
    reserve()
    # Keep all captured weight addresses live, including the per-block tables.
    model.lookup_projections = (view.fast_head, *projections)
    model.short_graphs = windows
