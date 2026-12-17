"""Single-sequence MXFP4 routed projections for the Nano release."""

import torch
import triton
import triton.language as tl


def mxfp8(x):
    """Round a BF16 activation to E4M3 with a shared power-of-two scale per 32."""
    grouped = x.float().unflatten(-1, (-1, 32))
    peak = grouped.abs().amax(-1, keepdim=True)
    exponent = torch.ceil(torch.log2(peak / 448)).clamp(-126, 127)
    scale = torch.exp2(exponent)
    codes = (grouped / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (codes.float() * scale).flatten(-2).bfloat16()


@triton.jit
def _quant(X, Y, COUNT, T: tl.constexpr):
    pos = tl.program_id(0) * T + tl.arange(0, T)
    x = tl.load(X + pos, pos < COUNT, 0.0).to(tl.float32)
    x = tl.reshape(x, (T // 32, 32))
    peak = tl.max(tl.abs(x), 1)
    # 448 = 1.75 * 2**8. Compare the significand directly to avoid
    # rounding log2 on group boundaries. Clamp the scale at 2**-126.
    bits = peak.to(tl.int32, bitcast=True)
    biased = tl.maximum(
        1, (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    )
    scale = (biased << 23).to(tl.float32, bitcast=True)[:, None]
    # Explicit round-to-nearest instructions preserve BF16 subnormals.
    scaled = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, scale],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    out = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[scaled.to(tl.float8e4nv).to(tl.float32), scale],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(Y + pos, tl.reshape(out, (T,)), pos < COUNT)


def fused_mxfp8(x):
    assert x.dtype == torch.bfloat16 and x.size(-1) % 32 == 0
    x = x.contiguous()
    y = torch.empty_like(x)
    _quant[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256, enable_fp_fusion=False)
    return y


@triton.jit
def _route(logits, bias, weights, ids):
    row = tl.program_id(0)
    cols = tl.arange(0, 512)
    scores = tl.sigmoid(tl.load(logits + row * 512 + cols))
    keys = scores + tl.load(bias + cols)
    selected = tl.full((16,), 0, tl.int32)
    offsets = tl.arange(0, 16)
    for i in tl.static_range(10):
        best = tl.argmax(keys, axis=0, tie_break_left=True)
        selected = tl.where(offsets == i, best, selected)
        keys = tl.where(cols == best, -float("inf"), keys)
    values = tl.sigmoid(tl.load(logits + row * 512 + selected))
    values = tl.where(offsets < 10, values, 0.0)
    factors = values / tl.sum(values, 0) * 3.16
    tl.store(ids + row * 10 + offsets, selected, offsets < 10)
    tl.store(weights + row * 10 + offsets, factors, offsets < 10)


def route(logits, bias):
    if (
        logits.ndim != 2
        or logits.size(1) != 512
        or bias.shape != (512,)
        or not logits.is_cuda
        or logits.device != bias.device
        or logits.dtype != torch.float32
        or bias.dtype != torch.float32
    ):
        raise ValueError("expected Nano FP32 gate and score biases")
    shape = (len(logits), 10)
    weights = logits.new_empty(shape)
    ids = logits.new_empty(shape, dtype=torch.int64)
    _route[(len(logits),)](logits.contiguous(), bias.contiguous(), weights, ids)
    return weights, ids


def activation(x):
    return (16 * torch.tanh(x.float() / 16)).relu().square().bfloat16()


@triton.jit
def _e2m1(c):
    mag = c & 7
    # Magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 correspond to E2M1.
    norm = (((mag >> 1) + 126) << 23) | ((mag & 1) << 22)
    bits = tl.where(mag < 2, mag * 0x3F000000, norm)
    return tl.where((c & 8) != 0, -1.0, 1.0) * bits.to(tl.float32, bitcast=True)


@triton.jit
def _project(
    X,
    W,
    S,
    IDS,
    OUT,
    N: tl.constexpr,
    K: tl.constexpr,
    FIRST: tl.constexpr,
    TILE: tl.constexpr,
    PRECISE: tl.constexpr,
):
    row = tl.program_id(0)
    pick = tl.program_id(1)
    expert = tl.load(IDS + pick).to(tl.int64)
    if (expert < 0) | (expert >= 512):
        tl.store(OUT + pick * N + row, float("nan"))
        return
    source = pick // 10 if FIRST else pick
    base = expert * N + row
    acc = tl.full((TILE,), 0.0, tl.float64 if PRECISE else tl.float32)
    for block in tl.static_range(0, K // 2, TILE):
        cols = block + tl.arange(0, TILE)
        packed = tl.load(W + base * (K // 2) + cols).to(tl.int32)
        scale = tl.load(S + base * (K // 32) + cols // 16).to(tl.int32)
        factor = (scale << 23).to(tl.float32, bitcast=True)
        even = tl.load(X + source * K + cols * 2).to(tl.float32)
        odd = tl.load(X + source * K + cols * 2 + 1).to(tl.float32)
        if PRECISE:
            factor = factor.to(tl.float64)
        acc += (even * _e2m1(packed) + odd * _e2m1(packed >> 4)) * factor
    tl.store(OUT + pick * N + row, tl.sum(acc, 0).to(tl.float32))


@triton.jit
def _quad_project(
    X,
    W,
    S,
    IDS,
    OUT,
    N: tl.constexpr,
    K: tl.constexpr,
    FIRST: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0)
    pick = tl.program_id(1)
    expert = tl.load(IDS + pick).to(tl.int64)
    if (expert < 0) | (expert >= 512):
        tl.store(OUT + pick * N + row, float("nan"))
        return
    source = pick // 10 if FIRST else pick
    base = expert * N + row
    # Four E4M3 times E2M1 products share both 32-element scales.
    # In units of 2**-10 their unscaled absolute sum is bounded by
    # 4 * 448 * 6 * 1024 < 2**24, so this FP32 subtotal is exact.
    acc = tl.full((T // 2,), 0.0, tl.float64)
    for block in tl.static_range(0, K // 2, T):
        cols = block + tl.arange(0, T)
        packed = tl.load(W + base * (K // 2) + cols).to(tl.uint16)
        scale = tl.load(
            S + base * (K // 32) + (block // 2 + tl.arange(0, T // 2)) // 8
        ).to(tl.int32)
        factor = (scale << 23).to(tl.float32, bitcast=True)
        pair = tl.inline_asm_elementwise(
            "{ .reg .b8 lo,hi; mov.b16 {lo,hi}, $1; cvt.rn.bf16x2.e2m1x2 $0, lo; }",
            constraints="=r,h",
            args=[packed],
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
        a = (pair << 16).to(tl.float32, bitcast=True)
        b = (pair & 0xFFFF0000).to(tl.float32, bitcast=True)
        x = tl.load(X + source * K + block * 2 + tl.arange(0, T * 2))
        even, odd = tl.split(tl.reshape(x, (T, 2)))
        p = even.to(tl.float32) * a + odd.to(tl.float32) * b
        u, v = tl.split(tl.reshape(p, (T // 2, 2)))
        acc += (u + v) * factor.to(tl.float64)
    tl.store(OUT + pick * N + row, tl.sum(acc, 0).to(tl.float32))


def project(x, packed, scales, ids, first, precise=False, quantize=mxfp8):
    n, k = (4096, 768) if first else (768, 4096)
    if (
        packed.shape != (512, n, k // 2)
        or scales.shape != (512, n, k // 32)
        or packed.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or not packed.is_contiguous()
        or not scales.is_contiguous()
        or ids.ndim != 2
        or ids.size(1) != 10
        or ids.dtype != torch.int64
        or x.shape != (ids.size(0) if first else ids.numel(), k)
        or not all(t.device == x.device for t in (packed, scales, ids))
        or not x.is_cuda
    ):
        raise ValueError("incompatible Nano expert tensors")
    q = quantize(x).contiguous()
    y = x.new_empty((ids.numel(), n), dtype=torch.bfloat16)
    if precise:
        _quad_project[(n, ids.numel())](
            q, packed, scales, ids.contiguous(), y, n, k, first, 64, num_warps=1
        )
        return y
    _project[(n, ids.numel())](
        q,
        packed,
        scales,
        ids.contiguous(),
        y,
        n,
        k,
        first,
        128 if first else 512,
        precise,
    )
    return y


def routed(x, experts, logits, bias, *, precise=False, quantize=mxfp8):
    weights, ids = route(logits, bias)
    up = project(x, *experts[0], ids, True, precise, quantize)
    down = project(activation(up), *experts[1], ids, False, precise, quantize)
    mixed = (down.view(-1, 10, 768).float() * weights.unsqueeze(-1)).sum(1)
    return mixed.bfloat16(), ids, weights
