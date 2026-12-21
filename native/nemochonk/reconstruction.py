"""Pinned decode-only Nano reconstruction for SM120. Prefill stays on cuBLAS."""

import os
from pathlib import Path

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from pack_reconstruction import BASE, check_base, digest, expand, names

# CPU conversion using the original BF16 weights and original 32-value scales.
PAYLOAD = "c0d4205907d4d5dce54b6ba254dd322b7d682ef8d841d9a5da69b985cd431f11"
FILE_BYTES = 1387288872
ENV = "PCC_NANO_RECONSTRUCTION"
# (output width, input width) -> (columns, warps, reduction parts)
# All output widths are multiples of 512. All inner widths divide into 64s.
TILES = {
    (12288, 3072): (32, 1, 8),
    (3072, 12288): (16, 1, 6),
    (4096, 3072): (32, 2, 3),
    (3072, 4096): (128, 4, 6),
}


def location():
    path = Path(os.environ[ENV])
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Expected an absolute path to Nano reconstruction weights")
    if path.stat().st_size != FILE_BYTES or digest(path) != PAYLOAD:
        raise ValueError("Nano reconstruction payload differs from the pinned release")
    return path


def verify_base(hashes):
    if any(hashes.get(key) != sha for key, sha in BASE.items()):
        raise ValueError("Reconstruction requires the original pinned Nano checkpoint")


def load_companion(root, rows):
    check_base(Path(root))
    pairs = names(rows)
    result = {}
    with safe_open(location(), framework="pt", device="cpu") as data:
        if set(data.keys()) != (set(pairs) | set(pairs.values())):
            raise ValueError("Unexpected reconstruction keys")
        for key, scale in pairs.items():
            codes = data.get_tensor(key)
            factors = data.get_tensor(scale)
            if (
                codes.dtype != torch.uint8 or list(codes.shape) != rows[key][1]
                or factors.dtype != torch.float32 or list(factors.shape) != rows[scale][1]
            ):
                raise ValueError(f"Unexpected projection shape for {key}")
            result[key] = (codes, factors)
    return result, set(pairs) | set(pairs.values())


@triton.jit
def _quarters(a, n: tl.constexpr):
    # Separate four consecutive groups of 16 without transposing global memory.
    v = tl.permute(tl.reshape(a, (n, 4, 16)), (0, 2, 1))
    v02, v13 = tl.split(tl.reshape(v, (n, 16, 2, 2)))
    v0, v2 = tl.split(v02)
    v1, v3 = tl.split(v13)
    return v0, v1, v2, v3


@triton.jit
def _partial(x, codes, factors, out, rows: tl.constexpr, width: tl.constexpr,
             k: tl.constexpr, bn: tl.constexpr, splits: tl.constexpr, tiled: tl.constexpr):
    m = tl.arange(0, 16)
    part = tl.program_id(1)
    n = tl.program_id(0) * bn + tl.arange(0, bn)
    a0 = tl.full((16, bn), 0., tl.float32)
    a1 = tl.full((16, bn), 0., tl.float32)
    a2 = tl.full((16, bn), 0., tl.float32)
    # Match the observed SM120 BF16 reduction on four-row inputs. Every
    # part handles every splits-th 64-value tile. The last tile can be empty.
    for i in range(tl.cdiv(k, 64 * splits)):
        start = (part + i * splits) * 64
        p = start + tl.arange(0, 64)
        a = tl.load(x + m[:, None] * k + p[None, :],
                    mask=(m[:, None] < rows) & (start < k), other=0.)
        if tiled:
            row = (start // 64 * width + n[:, None])
            code_offsets = row * 64 + tl.arange(0, 64)[None, :]
            scale_offsets = row * 2
        else:
            code_offsets = n[:, None] * k + p[None, :]
            scale_offsets = n[:, None] * (k // 32) + start // 32
        data = tl.load(codes + code_offsets,
                       mask=start < k, other=0).to(tl.float8e4nv, bitcast=True)
        s = tl.load(factors + scale_offsets
                    + tl.arange(0, 2)[None, :], mask=start < k, other=0.)
        groups = tl.reshape(data.to(tl.float32), (bn, 2, 32))
        b = tl.reshape(groups * s[:, :, None], (bn, 64)).to(tl.bfloat16)
        x0, x1, x2, x3 = _quarters(a, 16)
        w0, w1, w2, w3 = _quarters(b, bn)
        a0 = tl.dot(x0, tl.trans(w0), a0)
        a1 = tl.dot(x1, tl.trans(w1), a1)
        if splits == 8:
            a0 = tl.dot(x2, tl.trans(w2), a0)
            a1 = tl.dot(x3, tl.trans(w3), a1)
        else:
            a2 = tl.dot(x2, tl.trans(w2), a2)
            a0 = tl.dot(x3, tl.trans(w3), a0)
    tl.store(out + part * rows * width + m[:, None] * width + n[None, :],
             (a0 + a1) + a2, mask=m[:, None] < rows)


@triton.jit
def _combine(src, dst, size: tl.constexpr, splits: tl.constexpr):
    p = tl.program_id(0) * 512 + tl.arange(0, 512)
    accum = tl.load(src + p)
    # A tree sum here changes rounded BF16 outputs and later expert choices.
    for j in tl.static_range(1, splits):
        accum = accum + tl.load(src + j * size + p)
    tl.store(dst + p, accum.to(tl.bfloat16))


class Projection:
    def __init__(self, codes, scales):
        self.tiled = False
        self.codes = codes.contiguous()
        self.scales = scales.contiguous()
        self.n, self.k = self.codes.shape
        self.bn, self.warps, self.splits = TILES[self.n, self.k]
        if (
            not self.codes.is_cuda or self.codes.device != self.scales.device
            or self.codes.dtype != torch.uint8 or self.scales.dtype != torch.float32
            or self.scales.shape != (self.n, self.k // 32)
        ):
            raise ValueError("Invalid packed Nano projection")

    def tile(self):
        if self.tiled:
            return
        def reorder(t, size):
            return t.reshape(len(t), -1, size).transpose(0, 1).contiguous()
        self.codes, self.scales = reorder(self.codes, 64), reorder(self.scales, 2)
        self.tiled = True

    def __call__(self, x):
        if (
            x.ndim != 2 or not 1 <= x.size(0) <= 4 or x.size(1) != self.k
            or x.device != self.codes.device or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            raise ValueError("Unexpected Nano decode activation")
        y = x.new_empty((len(x), self.n))
        partial = x.new_empty((self.splits, len(x), self.n), dtype=torch.float32)
        _partial[(self.n // self.bn, self.splits)](
            x, self.codes, self.scales, partial, len(x), self.n, self.k,
            self.bn, self.splits, self.tiled, num_warps=self.warps, num_stages=3,
        )
        _combine[(y.numel() // 512,)](partial, y, y.numel(), self.splits)
        return y


def materialize(pair):
    codes, scales = (v.cuda() for v in pair)
    dense = expand(codes, scales)
    packed = Projection(codes, scales) if tuple(codes.shape) in TILES else None
    return dense, packed
