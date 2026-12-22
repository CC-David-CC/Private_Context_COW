"""Lossless BF16 output weights with the measured SM120 fragment order."""

from copy import copy

import numpy as np
import torch
import triton
import triton.language as tl

from nano_speed import Window, reserve
from reconstruction import _quarters
from roofline.bf16_planes import encode


@triton.jit
def _halves(t, rows: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(t, (rows, 2, 64)), (0, 2, 1)))


@triton.jit
def _three(t, rows: tl.constexpr):
    first, rest = tl.split(tl.reshape(t, (rows, 64, 2)))
    second, third = tl.split(tl.reshape(rest, (rows, 32, 2)))
    return first, second, third


@triton.jit
def _plane_dot(
    x,
    start,
    low,
    pairs,
    offsets,
    exceptions,
    out,
    inspect,
    BN: tl.constexpr,
    DUMP: tl.constexpr,
    ORDERED: tl.constexpr,
):
    # One strip is 1024 rows. Each row has 24 independent blocks of 128.
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    rows = tl.arange(0, 16)
    k = tl.arange(0, 128)
    base = tl.load(start + tl.program_id(0) // (1024 // BN)).to(tl.int32)
    acc = tl.full((16, BN), 0.0, tl.float32)
    acc1 = tl.full((16, BN), 0.0, tl.float32)
    acc2 = tl.full((16, BN), 0.0, tl.float32)
    for i in range(24):
        group = n * 24 + i
        a = tl.load(
            x + rows[:, None] * 3072 + i * 128 + k[None, :], rows[:, None] < 4, 0.0
        )
        idx = group[:, None] * 128 + k[None, :]
        sf = tl.load(low + idx).to(tl.int32)
        p = tl.load(pairs + idx // 2).to(tl.int32)
        code = (p >> ((k[None, :] % 2) * 4)) & 15
        mask = code == 15
        at = tl.load(offsets + group).to(tl.int32)
        rank = tl.cumsum(mask.to(tl.int32), axis=1)
        extra = tl.load(exceptions + at[:, None] + rank - 1, mask, 0).to(tl.int32)
        exponent = tl.where(mask, extra, code + base)
        bits = ((sf & 127) | ((sf & 128) << 8) | (exponent << 7)).to(tl.uint16)
        if DUMP:
            tl.store(inspect + idx, bits)
        b = bits.to(tl.bfloat16, bitcast=True)
        if ORDERED == 2:
            left, right = _halves(a, 16)
            lo, hi = _halves(b, BN)
            a0, a1, a2, a3 = _quarters(left, 16)
            b0, b1, b2, b3 = _quarters(lo, BN)
            acc = tl.dot(a0, tl.trans(b0), acc)
            acc1 = tl.dot(a1, tl.trans(b1), acc1)
            acc2 = tl.dot(a2, tl.trans(b2), acc2)
            acc = tl.dot(a3, tl.trans(b3), acc)
            c0, c1, c2, c3 = _quarters(right, 16)
            d0, d1, d2, d3 = _quarters(hi, BN)
            acc = tl.dot(c0, tl.trans(d0), acc)
            acc1 = tl.dot(c1, tl.trans(d1), acc1)
            acc2 = tl.dot(c2, tl.trans(d2), acc2)
            acc = tl.dot(c3, tl.trans(d3), acc)
        elif ORDERED == 1:
            x0, x1, x2 = _three(a, 16)
            w0, w1, w2 = _three(b, BN)
            acc = tl.dot(x0, tl.trans(w0), acc)
            acc1 = tl.dot(x1, tl.trans(w1), acc1)
            acc2 = tl.dot(x2, tl.trans(w2), acc2)
        else:
            acc = tl.dot(a, tl.trans(b), acc)
    if ORDERED:
        acc = (acc + acc1) + acc2
    tl.store(out + rows[:, None] * 262144 + n[None, :], acc, rows[:, None] < 4)


def pack(w):
    planes = [[] for _ in range(5)]
    pos = 0
    for part in w.split(1024):
        data = encode(part.view(torch.uint16).numpy().reshape(-1))
        data[3][:] += pos
        pos += data[4].size
        for store, plane in zip(planes, data, strict=True):
            store.append(torch.from_numpy(np.atleast_1d(plane)).cuda())
    return tuple(torch.cat(items) for items in planes)


class PackedLogits:
    def __init__(self, model):
        w = model.out
        if w.shape != (262144, 3072) or w.dtype != torch.bfloat16 or not w.is_cuda:
            raise ValueError("expected original BF16 vocabulary")
        reserve()
        self.data = pack(w.cpu())
        # Validate all recovered words and a four-row dot before capturing.
        restore = torch.empty_like(w, dtype=torch.uint16)
        x = model.embed[:4].contiguous()
        y = torch.empty((4, len(w)), device=x.device, dtype=torch.float32)
        _plane_dot[(8192,)](x, *self.data, y, restore, 32, True, 2, num_warps=4)
        if not torch.equal(restore.view(torch.int16), w.view(torch.int16)):
            raise ValueError("packed vocabulary mismatch")
        ref = model.ops.dense(x, w, True)
        for result in (y, self(x)):
            if not torch.equal(ref.view(torch.int32), result.view(torch.int32)):
                raise ValueError("packed output arithmetic mismatch")
        reserve()

    def __call__(self, x):
        if (
            x.shape != (4, 3072)
            or x.dtype != torch.bfloat16
            or x.device != self.data[0].device
            or not x.is_contiguous()
        ):
            raise ValueError("expected four contiguous BF16 rows")
        y = torch.empty((4, 262144), device=x.device, dtype=torch.float32)
        _plane_dot[(8192,)](x, *self.data, y, y, 32, False, 2, num_warps=4)
        return y


@torch.inference_mode()
def install_windows(draft):
    model = draft.target
    if (
        model.math != "exact"
        or model.fast_head is not None
        or not model.short_graphs
        or model.position
        or draft.position
    ):
        raise ValueError("configure packed windows on a fresh Exact instance")
    # Share the cache addresses with this instance, never replace the dense
    # head used by prefill, long inputs, images and other fallback paths.
    view = copy(model)
    view.fast_head = PackedLogits(model)
    windows = {}
    for count, width in model.short_graphs:
        reserve()
        slots = None if count == 1 else draft.slots
        windows[count, width] = Window(view, slots, count, width)
    reserve()
    model.packed_logits = view.fast_head
    model.short_graphs = windows
