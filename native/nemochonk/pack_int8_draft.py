"""Export the existing PCC INT8 draft-only output projection from the original shard."""

import argparse
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from int8_companion import CODES, SCALES, SHA256
from nano_head import RowInt8
from pack_reconstruction import BASE, digest

SHARD = "consolidated-00004-of-00004.safetensors"


def cpu_tensors(weight):
    """Match CUDA's scalar reciprocal multiply, then divide by the row tensor."""
    if weight.dtype != torch.bfloat16 or weight.ndim != 2:
        raise ValueError("expected BF16 matrix")
    codes = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty(len(weight), dtype=torch.float32)
    for i in range(0, len(weight), 4096):
        rows = weight[i : i + 4096].float()
        peak = rows.abs().amax(1)
        scale = torch.where(peak == 0, 1.0, peak * (1.0 / 127))
        scales[i : i + 4096].copy_(scale)
        codes[i : i + 4096].copy_((rows / scale[:, None]).round().clamp(-127, 127))
    return {CODES: codes, SCALES: scales}


@torch.inference_mode()
def build(root, output, device):
    if output.exists():
        raise FileExistsError(output)
    path = root / SHARD
    if digest(path) != BASE[SHARD]:
        raise ValueError("expected original Mistral output shard")
    with safe_open(path, framework="pt", device="cpu") as data:
        original = data.get_tensor("output.weight").to(device)
        if device == "cpu":
            tensors = cpu_tensors(original)
        else:
            head = RowInt8(original, logits=True)
            tensors = {CODES: head.codes.cpu(), SCALES: head.scale.cpu()}
        if not (
            torch.isfinite(tensors[SCALES]).all()
            and (tensors[SCALES] > 0).all()
            and all((s != -128).all() for s in tensors[CODES].split(4096))
        ):
            raise ValueError("invalid output weights")
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / "draft-int8.safetensors"
            save_file(tensors, staged, metadata={"format": "pcc-nano-draft-int8-v1"})
            with safe_open(staged, framework="pt", device="cpu") as packed:
                if set(packed.keys()) != set(tensors):
                    raise ValueError("unexpected tensor inventory")
                for name, expected in tensors.items():
                    if not torch.equal(expected, packed.get_tensor(name)):
                        raise ValueError("readback failed for " + name)
            if digest(staged) != SHA256:
                raise ValueError("export differs from the qualified INT8 bytes")
            os.link(staged, output)
    print(output.stat().st_size, digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    build(args.root, args.output, args.device)
