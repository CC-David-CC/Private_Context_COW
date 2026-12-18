"""SM120 sparse MQA for one causal sequence. Each partition covers 128 selected rows."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile(cache, ids, good, offset: tl.constexpr, PACKED: tl.constexpr):
    c = tl.arange(0, 128)
    if PACKED:
        ptr = cache + ids * 528
        scale = tl.load(
            (ptr + 512 + offset * 4).to(tl.pointer_type(tl.float32)), good, 0.0
        )
        x = tl.load(
            (ptr[:, None] + 128 * offset + c[None, :]).to(
                tl.pointer_type(tl.float8e4nv)
            ),
            good[:, None],
            0.0,
        )
    else:
        scale = tl.full((64,), 1.0, tl.float32)
        x = tl.load(
            cache + ids[:, None] * 512 + 128 * offset + c[None, :], good[:, None], 0.0
        )
    return x.to(tl.bfloat16), scale


@triton.jit
def _partial(Q, KV, I, O, L, capacity, N: tl.constexpr, PACKED: tl.constexpr):
    row = tl.program_id(0)
    split = tl.program_id(1)
    h = tl.arange(0, 16)
    d = tl.arange(0, 128)
    qbase = Q + row * 4096 + h[:, None] * 256 + d[None, :]
    q0 = tl.load(qbase)
    q1 = tl.load(qbase + 128)
    peak = tl.full((16,), -float("inf"), tl.float32)
    den = tl.zeros((16,), tl.float32)
    left = tl.zeros((16, 128), tl.float32)
    right = tl.zeros((16, 128), tl.float32)
    for half in range(2):
        ix = tl.load(I + row * N * 128 + split * 128 + half * 64 + tl.arange(0, 64))
        valid = (ix >= 0) & (ix < capacity)
        k0, a = _tile(KV, ix, valid, 0, PACKED)
        k1, b = _tile(KV, ix, valid, 1, PACKED)
        if PACKED:
            score = (
                tl.dot(q0, tl.trans(k0)) * a[None, :]
                + tl.dot(q1, tl.trans(k1)) * b[None, :]
            )
        else:
            score = tl.dot(q1, tl.trans(k1), tl.dot(q0, tl.trans(k0)))
        # log2(e) / sqrt(256). Round each scaled weight before the BF16 value product.
        score = tl.where(valid[None, :], score * 0.09016844005556021, -float("inf"))
        high = tl.maximum(peak, tl.max(score, 1))
        shift = tl.where(high == -float("inf"), 0.0, high)
        decay = tl.exp2(peak - shift)
        p = tl.exp2(score - shift[:, None])
        den = den * decay + tl.sum(p, 1)
        v0, c = _tile(KV, ix, valid, 2, PACKED)
        v1, e = _tile(KV, ix, valid, 3, PACKED)
        left = left * decay[:, None] + tl.dot((p * c[None, :]).to(tl.bfloat16), v0)
        right = right * decay[:, None] + tl.dot((p * e[None, :]).to(tl.bfloat16), v1)
        peak = high
    norm = tl.where(den > 0, den, 1.0)
    head = (row * N + split) * 16 + h
    tl.store(L + head, (peak + tl.log2(norm)) * 0.6931471805599453)
    dest = O + head[:, None] * 256 + d[None, :]
    tl.store(dest, left / norm[:, None])
    tl.store(dest + 128, right / norm[:, None])


@triton.jit
def _merge(O, L, Y, N: tl.constexpr):
    row = tl.program_id(0)
    h = tl.arange(0, 16)
    d = tl.program_id(1) * 128 + tl.arange(0, 128)
    acc = tl.zeros((16, 128), tl.float32)
    total = tl.zeros((16,), tl.float32)
    high = tl.full((16,), -float("inf"), tl.float32)
    for j in tl.static_range(N):
        head = (row * N + j) * 16 + h
        value = tl.load(O + head[:, None] * 256 + d[None, :])
        z = tl.load(L + head)
        peak = tl.maximum(high, z)
        shift = tl.where(peak == -float("inf"), 0.0, peak)
        a = tl.exp(high - shift)
        b = tl.exp(z - shift)
        acc = acc * a[:, None] + value * b[:, None]
        total = total * a + b
        high = peak
    tl.store(
        Y + (row * 16 + h[:, None]) * 256 + d[None, :],
        acc / tl.where(total > 0, total, 1.0)[:, None],
    )


def attend(q, cache, indices):
    """Read physical rows selected by the caller. Negative IDs are padding."""
    if q.ndim != 3 or indices.ndim != 2 or not len(q) or not len(cache):
        raise ValueError("expected nonempty queries, cache and selection matrix")
    rows = len(q)
    n = indices.shape[1] // 128
    packed = cache.dtype == torch.uint8
    if packed and cache.data_ptr() % 4:
        raise ValueError("unaligned FP8 cache scales")
    if (
        q.shape != (rows, 16, 256)
        or q.dtype != torch.bfloat16
        or cache.ndim != 2
        or cache.size(1) != (528 if packed else 512)
        or (not packed and cache.dtype != torch.bfloat16)
        or indices.shape != (rows, n * 128)
        or not 1 <= n <= 16
        or indices.dtype != torch.int32
        or not q.is_cuda
        or not all(
            x.is_contiguous() and x.device == q.device for x in (q, cache, indices)
        )
    ):
        raise ValueError("invalid sparse MQA inputs")
    temp = torch.empty((rows, n, 16, 256), device=q.device, dtype=torch.float32)
    lse = temp.new_empty(rows, n, 16)
    out = torch.empty_like(q)
    _partial[(rows, n)](
        q, cache, indices, temp, lse, len(cache), n, packed, num_stages=1
    )
    _merge[(rows, 2)](temp, lse, out, n)
    return out


@triton.jit
def _unpack_index(X, Y, L, B: tl.constexpr):
    row = tl.program_id(0) * B + tl.arange(0, B)
    ptr = X + row * 132
    scale = tl.load((ptr + 128).to(tl.pointer_type(tl.float32)), row < L, 0.0)
    col = tl.arange(0, 128)
    codes = tl.load(
        (ptr[:, None] + col[None, :]).to(tl.pointer_type(tl.float8e4nv)),
        row[:, None] < L,
        0.0,
    )
    tl.store(
        Y + row[:, None] * 128 + col[None, :],
        codes.to(tl.float32) * scale[:, None],
        row[:, None] < L,
    )


def unpack_index(rows):
    """Decode four packed keys per block. Keep the existing FP32 rank GEMM."""
    if (
        rows.dtype != torch.uint8
        or rows.ndim != 2
        or rows.size(1) != 132
        or not rows.is_cuda
        or not rows.is_contiguous()
        or rows.data_ptr() % 4
        or not len(rows)
    ):
        raise ValueError("expected contiguous 132-byte index rows")
    out = torch.empty((len(rows), 128), dtype=torch.float32, device=rows.device)
    _unpack_index[(triton.cdiv(len(rows), 4),)](rows, out, len(rows), 4)
    return out


@triton.jit
def _index_keys(K, W, B, OUT, stride, eps, floor):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    x = tl.load(K + row * stride + col).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    b = tl.load(B + col).to(tl.float32)
    centered = x - tl.sum(x, 0) / 128
    inv = tl.rsqrt(tl.sum(centered * centered, 0) / 128 + eps)
    # Match the one-warp normalization and BF16 rounding point used by
    # Mistral's index cache writer before choosing the power-of-two scale.
    key = (centered * inv * w + b).to(tl.bfloat16).to(tl.float32)
    ratio = tl.maximum(tl.max(tl.abs(key), 0), floor) / 448.0
    exponent = (ratio.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000
    scale = exponent.to(tl.float32, bitcast=True)
    codes = tl.clamp(key * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
    dst = OUT + row * 132
    tl.store(dst + col, codes.to(tl.uint8, bitcast=True))
    tl.store((dst + 128).to(tl.pointer_type(tl.float32)), scale)


def write_index(keys, weight, bias, out):
    """Store normalized index keys directly into the live 132-byte rows."""
    if (
        keys.ndim != 2
        or not len(keys)
        or keys.size(1) != 128
        or keys.stride(1) != 1
        or keys.dtype != torch.bfloat16
        or not keys.is_cuda
        or any(t.shape != (128,) or not t.is_contiguous() for t in (weight, bias))
        or out.shape != (len(keys), 132)
        or out.dtype != torch.uint8
        or not out.is_contiguous()
        or out.data_ptr() % 4
        or any(t.device != keys.device for t in (out, weight, bias))
    ):
        raise ValueError("invalid index key inputs")
    _index_keys[(len(keys),)](
        keys, weight, bias, out, keys.stride(0), 1e-6, 1e-10, num_warps=1
    )
