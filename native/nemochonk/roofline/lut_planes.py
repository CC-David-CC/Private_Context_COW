"""CPU encoder for the isolated four-exponent lookup experiment."""

import numpy as np

BLOCK = 128


def _codes(exp, start):
    codes = exp - np.uint8(start)
    where = np.flatnonzero(codes >= 12)
    lut = np.zeros((len(exp) // BLOCK, 4), dtype=np.uint8)
    if where.size:
        unique, inverse = np.unique(
            (where // BLOCK) * 256 + exp[where], return_inverse=True
        )
        rows = unique // 256
        i = np.arange(len(rows))
        slot = i - np.maximum.accumulate(np.where(np.diff(rows, prepend=-1), i, 0))
        if slot.max() > 3:
            return None
        lut[rows, slot] = unique & 255
        codes[where] = 12 + slot[inverse]
    return codes, lut.view("<u4").ravel()


def encode(raw):
    """Try twelve consecutive exponents and four local codes. Fail closed."""
    if raw.dtype != np.uint16 or raw.ndim != 1 or not raw.size or raw.size % BLOCK:
        raise ValueError("whole blocks of BF16 words required")
    exp = ((raw >> 7) & 255).astype(np.uint8)
    counts = np.bincount(exp, minlength=256)
    costs = np.convolve(counts, np.ones(12, dtype=int), mode="valid")
    for start in np.argsort(-costs, kind="stable"):
        result = _codes(exp, start)
        if result is not None:
            codes, lut = result
            return (
                np.array(start, dtype=np.uint8),
                ((raw & 127) | ((raw >> 8) & 128)).astype(np.uint8),
                codes[::2] | (codes[1::2] << 4),
                lut,
                # Keep the benchmark call signature. No external exceptions.
                np.empty(0, dtype=np.uint8),
            )
    raise ValueError("no shared range leaves at most four exceptions per block")


def decode(start, low, pairs, lut, unused):
    codes = np.empty(len(low), dtype=np.uint8)
    codes[::2] = pairs & 15
    codes[1::2] = pairs >> 4
    ix = np.flatnonzero(codes >= 12)
    exp = codes + start
    exp[ix] = lut.view(np.uint8).reshape(-1, 4)[ix // BLOCK, codes[ix] - 12]
    return (
        (low & 127).astype(np.uint16)
        | (exp.astype(np.uint16) << 7)
        | ((low.astype(np.uint16) & 128) << 8)
    )
