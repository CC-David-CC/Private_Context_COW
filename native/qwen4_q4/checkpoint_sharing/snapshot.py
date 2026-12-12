"""CPU test reader for trusted synthetic two-pass fixtures."""

import ctypes as ct
import json
import hashlib
from pathlib import Path
import os
import struct
import numpy as np
from ctypes import c_int as I, c_int64 as L, c_uint64 as U, c_void_p as P

lib = ct.CDLL(str(Path(__file__).with_name("pcc_cpu.so").resolve()))
lib.init_cpu()
lib.load_state.argtypes = [ct.c_char_p, U, U]
lib.state_array.argtypes = [I, I, P, L]
lib.state_array.restype = L
lib.product.argtypes = [I, I, I, P, P, P]
lib.embedding.argtypes = [I, P, P, I]
M = Path(os.environ["PCC_MODEL_ROOT"])


def array(i, part, dtype="f"):
    size = lib.state_array(i, part, None, 0)
    if size < 0 or size % np.dtype(dtype).itemsize:
        raise RuntimeError("Invalid state size")
    a = np.empty(size // np.dtype(dtype).itemsize, dtype=dtype)
    if size and lib.state_array(i, part, a.ctypes.data, size) != size:
        raise RuntimeError("Incomplete state array")
    return a


def load():
    # Pin the expected producer independently of the file. The CPU preserves its profile.
    config = {
        "cuda": 0x584AD5D63DC9A792,
        "hip": 0x050B29F96D816F9F,
        "p4": 0x4568E90341297E9B,
    }[os.environ.get("PCC_TEST_PROFILE", "cuda")]
    n = lib.load_state(os.fsencode(os.environ["SLOT"]), 0x377E59CEBCF39B2E, config)
    if n < 0:
        raise ValueError("Unqualified checkpoint")
    return n


def adapter():
    out = {}
    (path,) = (M / "adapter").glob("*.safetensors")
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2"
        ):
            raise ValueError("Unexpected adapter")
        f.seek(0)
        meta = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        start = f.tell()
        for k, d in meta.items():
            if k == "__metadata__" or "compact" in k:
                continue
            a, b = d["data_offsets"]
            f.seek(start + a)
            if d["dtype"] != "BF16":
                raise ValueError(k)
            out[k] = (
                (np.frombuffer(f.read(b - a), "<u2").astype("<u4") << 16)
                .view("f")
                .reshape(d["shape"])
            )
    return out


class GGUF:
    def __init__(self, path):
        self.weights = {}
        self.config = {}
        with open(path, "rb") as f:

            def n(fmt="Q"):
                return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

            def string():
                return f.read(n()).decode()

            fmts = "BbHhIif?xxQqd"

            def val(t):
                if t == 8:
                    return string()
                if t == 9:
                    u = n("I")
                    length = n()
                    if length > 1000:
                        if u == 8:
                            for _ in range(length):
                                f.seek(n(), 1)
                        else:
                            f.seek(struct.calcsize(fmts[u]) * length, 1)
                        return length
                    return [val(u) for _ in range(length)]
                return n(fmts[t])

            if f.read(8) != b"GGUF\x03\0\0\0":
                raise ValueError("Expected GGUF v3")
            nt, nf = n(), n()
            for _ in range(nf):
                k = string()
                self.config[k] = val(n("I"))
            for _ in range(nt):
                k = string().removesuffix(".weight")
                shape = [n() for _ in range(n("I"))]
                self.weights[k] = (shape, n("I"), n())
            alignment = self.config.get("general.alignment", 32)
            self.start = (f.tell() + alignment - 1) // alignment * alignment
            self.mem = np.memmap(path, mode="r", dtype="u1")

    def vec(self, k):
        shape, dtype, offset = self.weights[k]
        if dtype not in (0, 1, 30):
            raise ValueError((k, dtype))
        v = np.frombuffer(
            self.mem,
            {0: "f", 1: "e", 30: "<u2"}[dtype],
            np.prod(shape),
            self.start + offset,
        )
        if dtype == 30:
            v = (v.astype("<u4") << 16).view("f")
        return v.astype("f", copy=False)

    def row(self, k, idx):
        (cols, rows), dtype, offset = self.weights[k]
        if idx < 0 or idx >= rows:
            raise IndexError(idx)
        a = np.empty(cols, "f")
        stride = {20: cols // 32 * 18, 30: cols * 2}[dtype]
        ptr = self.start + offset + stride * idx
        if ptr + stride > self.mem.size or lib.embedding(
            dtype, self.mem.ctypes.data + ptr, a.ctypes.data, cols
        ):
            raise ValueError((k, dtype))
        return a

    def mv(self, k, x, idx=None):
        shape, dtype, offset = self.weights[k]
        x = np.ascontiguousarray(x, "f")
        if len(shape) == 1:
            return np.dot(self.vec(k), x)
        cols, rows = shape[:2]
        if cols != x.size:
            raise ValueError((k, cols, x.shape))
        if idx is not None:
            if not (len(shape) == 3 and 0 <= idx < shape[2]):
                raise IndexError(idx)
            offset += (
                int(idx) * rows * (cols // 256) * {12: 144, 13: 176, 14: 210}[dtype]
            )
        if dtype not in (0, 1, 8, 12, 13, 14, 30):
            raise ValueError(dtype)
        block, byte_count = {
            0: (1, 4),
            1: (1, 2),
            8: (32, 34),
            12: (256, 144),
            13: (256, 176),
            14: (256, 210),
            30: (1, 2),
        }[dtype]
        if (
            cols % block
            or self.start + offset + rows * (cols // block) * byte_count > self.mem.size
        ):
            raise ValueError("Invalid tensor extent")
        a = np.empty(rows, "f")
        if lib.product(
            dtype,
            cols,
            rows,
            self.mem.ctypes.data + self.start + offset,
            x.ctypes.data,
            a.ctypes.data,
        ):
            raise ValueError((k, dtype))
        return a
