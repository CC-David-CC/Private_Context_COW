"""Optional prepacked output head for INT8 draft proposals only."""

import hashlib
import os
from pathlib import Path

import torch
from safetensors.torch import load

from nano_head import RowInt8

ENV = "PCC_NANO_INT8_RECONSTRUCTION"
SIZE = 806355184
SHA256 = "a329d137d29fec539f7caba6b2a70c95c70842d6e8beee76c79d2ff688be1738"
CODES = "draft.output.codes"
SCALES = "draft.output.scales"


def payload():
    path = Path(os.environ[ENV])
    if not path.is_absolute() or not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("expected absolute path to the pinned INT8 draft file")
    data = path.read_bytes()
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("unexpected INT8 draft digest")
    return data


def unpack(data):
    tensors = load(data)
    if set(tensors) != {CODES, SCALES}:
        raise ValueError("unexpected INT8 draft inventory")
    codes, scales = tensors[CODES], tensors[SCALES]
    if (
        codes.shape != (262144, 3072)
        or codes.dtype != torch.int8
        or scales.shape != (262144,)
        or scales.dtype != torch.float32
    ):
        raise ValueError("unexpected INT8 draft layout")
    return codes, scales


class Prepacked(RowInt8):
    def __init__(self, weight):
        codes, scales = unpack(payload())
        if weight.shape != codes.shape or weight.dtype != torch.bfloat16:
            raise ValueError("unexpected target output projection")
        self.codes = codes.to(weight.device)
        self.scale = scales.to(weight.device)
        self.dtype = torch.float32
