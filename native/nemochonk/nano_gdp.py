"""SM120 Gated DeltaProduct over a causal window with optional rollback images."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as lib


@triton.jit(do_not_specialize=["count"])
def _mix(X, W, H, M, Saved, count, stride, STAGE: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    a = tl.load(H + i)
    b = tl.load(H + 16896 + i)
    c = tl.load(H + 33792 + i)
    w0 = tl.load(W + 4 * i).to(tl.float32)
    w1 = tl.load(W + 4 * i + 1).to(tl.float32)
    w2 = tl.load(W + 4 * i + 2).to(tl.float32)
    w3 = tl.load(W + 4 * i + 3).to(tl.float32)
    for t in tl.range(count):
        x = tl.load(X + stride * t + i)
        v = a.to(tl.float32) * w0
        v += b.to(tl.float32) * w1
        v += c.to(tl.float32) * w2
        v += x.to(tl.float32) * w3
        tl.store(M + 16896 * t + i, v / (1.0 + tl.exp(-v)))
        a, b, c = b, c, x
        if STAGE:
            ptr = Saved + t * 50688 + i
            tl.store(ptr, a)
            tl.store(ptr + 16896, b)
            tl.store(ptr + 33792, c)
    tl.store(H + i, a)
    tl.store(H + 16896 + i, b)
    tl.store(H + 33792 + i, c)


@triton.jit(do_not_specialize=["count"])
def _recur(M, S, G, B, O, Saved, count, STAGE: tl.constexpr):
    head = tl.program_id(0)
    # Four value rows keep a single warp's reduction order without
    # spilling the 32-row tile on the qualified SM120 build.
    r = tl.program_id(1) * 4 + tl.arange(0, 4)
    c = tl.arange(0, 128)
    where = (head * 64 + r[:, None]) * 128 + c[None, :]
    state = tl.load(S + where)
    for t in tl.range(count):
        state *= tl.exp(tl.load(G + t * 24 + head))
        row = M + t * 16896
        for j in tl.static_range(3):
            index = head * 3 + j
            k = tl.load(row + 3072 + index * 128 + c).to(tl.float32)
            k = k / tl.sqrt(tl.sum(k * k, 0) + 1e-6)
            v = tl.load(row + 12288 + index * 64 + r).to(tl.float32)
            residual = (v - tl.sum(state * k[None, :], 1)) * tl.load(B + 72 * t + index)
            state += residual[:, None] * k[None, :]
        if STAGE:
            tl.store(Saved + t * 196608 + where, state)
        q = tl.load(row + head * 128 + c).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845
        tl.store(O + t * 1536 + head * 64 + r, tl.sum(state * q[None, :], 1))
    tl.store(S + where, state)


@triton.jit
def _norm(O, Z, W, stride):
    t = tl.program_id(0)
    head = tl.program_id(1)
    cols = head * 64 + tl.arange(0, 64)
    z = tl.load(Z + t * stride + cols).to(tl.float32)
    out = O + t * 1536 + cols
    x = tl.load(out).to(tl.float32) * (z * tl.sigmoid(z))
    inv = tl.rsqrt(tl.sum(x * x, 0) / 64.0 + 1e-5)
    tl.store(out, x * inv * tl.load(W + cols).to(tl.float32))


def window(raw, conv, g, beta, h, state, gate, weight, count, slots=None):
    mixed = raw.new_empty(count, 16896)
    out = gate.new_zeros(len(gate), 1536)
    hs, ss = slots if slots is not None else (None, None)
    _mix[(66,)](raw, conv, h, mixed, hs, count, raw.stride(0), slots is not None)
    _recur[(24, 16)](
        mixed,
        state,
        g.contiguous(),
        beta.contiguous(),
        out,
        ss,
        count,
        slots is not None,
        num_warps=1,
        num_stages=3,
    )
    _norm[(count, 24)](out, gate, weight, gate.stride(0), num_warps=1)
    return out


@triton.jit
def _read(S, L, W, Y, stride, offset):
    t = tl.program_id(0)
    d = tl.arange(0, 4096)
    mask = d < 3072
    v = tl.zeros((4096,), tl.float32)
    for i in tl.static_range(3):
        a = tl.load(S + t * stride + i * offset + d, mask, 0.0).to(tl.float32)
        w = lib.div_rn(
            tl.full([], 1.0, tl.float32), 1.0 + lib.exp(-tl.load(L + i).to(tl.float32))
        )
        v = tl.fma(w.to(tl.bfloat16).to(tl.float32), a, v)
    v = v.to(tl.bfloat16).to(tl.float32)
    inv = lib.rsqrt(
        lib.div_rn(tl.sum(v * v, 0), tl.full([], 3072.0, tl.float32)) + 1e-5
    )
    tl.store(Y + t * 3072 + d, v * inv * tl.load(W + d, mask, 0.0).to(tl.float32), mask)


@triton.jit
def _write(S, U, A, B, Y, stride, offset):
    t = tl.program_id(0)
    d = tl.program_id(1) * 256 + tl.arange(0, 256)
    y = tl.load(U + t * 3072 + d).to(tl.float32)
    for i in tl.static_range(3):
        r = tl.fma(tl.sigmoid(-tl.load(B + i).to(tl.float32)), -0.1, 1.0)
        w = tl.sigmoid(tl.load(A + i).to(tl.float32)) * 2.0
        x = tl.load(S + t * stride + i * offset + d).to(tl.float32)
        tl.store(Y + (t * 3 + i) * 3072 + d, tl.fma(y, w, x * r))


def wide_read(s, logits, weight):
    out = s.new_empty(len(s), 3072)
    _read[(len(s),)](
        s,
        logits,
        weight,
        out,
        s.stride(0),
        s.stride(1),
        num_warps=16,
        enable_fp_fusion=False,
    )
    return out


def wide_write(s, update, write, retention):
    out = s.new_empty(s.shape)
    _write[(len(s), 12)](
        s,
        update.contiguous(),
        write,
        retention,
        out,
        s.stride(0),
        s.stride(1),
        enable_fp_fusion=False,
    )
    return out
