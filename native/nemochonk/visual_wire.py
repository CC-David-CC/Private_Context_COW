"""Bounded transport for Tekken v15 token IDs and normalized image planes."""

import hashlib
import io
import json
import struct
from http.client import HTTPConnection

import numpy as np

MAX_BYTES = 64 << 20
HEADER = "X-Nano-Visual"
TYPE = "application/x-nano-visual-v1"


def encode(path):
    # Only the client reads a user-supplied NumPy archive.
    with np.load(path, allow_pickle=False) as bundle:
        tokens = bundle["tokens"]
        if tokens.dtype != np.int32 or tokens.ndim != 1:
            raise ValueError("expected int32 token vector")
        count = len(bundle.files) - 1
        out = io.BytesIO()
        out.write(struct.pack("<4sII", b"NVP1", len(tokens), count))
        out.write(tokens.astype("<i4", copy=False).tobytes())
        for i in range(count):
            image = bundle[f"image_{i}"]
            if image.dtype != np.float32 or image.ndim != 3 or image.shape[0] != 3:
                raise ValueError("expected float32 RGB image")
            out.write(struct.pack("<II", *image.shape[1:]))
            out.write(image.astype("<f4", copy=False).tobytes())
            if out.tell() > MAX_BYTES:
                raise ValueError("image prompt exceeds upload limit")
        return tokens.tolist(), out.getvalue()


def decode(data, capacity):
    """Rebuild a local archive from bounded, uncompressed numeric arrays."""
    if not 12 <= len(data) <= MAX_BYTES:
        raise ValueError("invalid image payload length")
    magic, n, count = struct.unpack_from("<4sII", data)
    if magic != b"NVP1" or not 2 <= n <= capacity or not 1 <= count <= 32:
        raise ValueError("invalid image payload header")
    arrays = {"tokens": np.frombuffer(data, "<i4", n, 12)}
    pos = 12 + 4 * n
    for i in range(count):
        if pos + 8 > len(data):
            raise ValueError("missing image dimensions")
        h, w = struct.unpack_from("<II", data, pos)
        pos += 8
        if any(not 28 <= d <= 1540 or d % 28 for d in (h, w)):
            raise ValueError("invalid image dimensions")
        size = 3 * h * w
        arrays[f"image_{i}"] = np.frombuffer(data, "<f4", size, pos).reshape(3, h, w)
        pos += size * 4
    if pos != len(data):
        raise ValueError("trailing prompt data")
    result = io.BytesIO()
    np.savez(result, **arrays)
    result.seek(0)
    return result


def upload(port, key, data):
    conn = HTTPConnection("127.0.0.1", port, timeout=1200)
    try:
        conn.request(
            "POST",
            "/nano/visual",
            data,
            {
                "Authorization": "Bearer " + key,
                "Content-Type": TYPE,
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"image upload failed with HTTP {response.status}")
        digest = hashlib.sha256(data).hexdigest()
        if json.load(response) != {"visual": digest}:
            raise ValueError("image receipt mismatch")
        return digest
    finally:
        conn.close()
