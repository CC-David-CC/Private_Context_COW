"""Build a compact companion for the pinned Nano preview target, on CPU."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from weights import Release

BASE_REVISION = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
BASE = {
    "consolidated-00001-of-00004.safetensors": "f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e",
    "consolidated-00002-of-00004.safetensors": "6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e",
    "consolidated-00003-of-00004.safetensors": "c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5",
    "consolidated-00004-of-00004.safetensors": "259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54",
    "consolidated.safetensors.index.json": "9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c",
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_base(root):
    for name, expected in BASE.items():
        if digest(root / name) != expected:
            raise ValueError(f"Unexpected base file {name}")


def names(files):
    pairs = {}
    for key in sorted(files):
        if key.startswith("layers.") and key.endswith(".qscale_weight"):
            weight = key.removesuffix(".qscale_weight") + ".weight"
            if weight not in files:
                raise ValueError(f"Missing matrix {weight}")
            pairs[weight] = key
    if len(pairs) != 104:
        raise ValueError("Expected 104 scaled target matrices")
    return pairs


def encode(w, s):
    if (
        w.ndim != 2 or w.dtype != torch.bfloat16 or w.shape[1] % 32
        or s.shape != (w.shape[0], w.shape[1] // 32) or s.dtype != torch.float32
        or not torch.isfinite(w).all() or not torch.isfinite(s).all() or not (s > 0).all()
    ):
        raise ValueError("Invalid scaled projection")
    groups = w.float().unflatten(1, (-1, 32))
    values = (groups / s.unsqueeze(-1)).clamp(-448, 448)
    return values.to(torch.float8_e4m3fn).view(torch.uint8).flatten(1).contiguous()


def expand(codes, scales):
    if (
        codes.dtype != torch.uint8 or codes.ndim != 2 or codes.size(1) % 32
        or scales.dtype != torch.float32 or scales.shape != (len(codes), codes.size(1) // 32)
    ):
        raise ValueError("Invalid reconstructed matrix")
    values = codes.view(torch.float8_e4m3fn).float().unflatten(1, (-1, 32))
    return (values * scales.unsqueeze(-1)).flatten(1).bfloat16()


def build(root, output):
    check_base(root)
    tensors = {}
    with Release(root) as base:
        for weight, scale in names(base.files).items():
            s = base.read(scale)
            tensors[weight] = encode(base.read(weight), s)
            tensors[scale] = s.clone()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "reconstruction.safetensors"
        save_file(tensors, stage)
        with safe_open(stage, framework="pt") as packed:
            if set(packed.keys()) != set(tensors):
                raise ValueError("Wrong compact tensor inventory")
            for name, expected in tensors.items():
                if not torch.equal(expected, packed.get_tensor(name)):
                    raise ValueError(f"Failed readback of {name}")
        os.link(stage, output)
    print("tensor bytes", sum(t.nbytes for t in tensors.values()))
    print("file bytes", output.stat().st_size, "sha256", digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
