"""Consolidated release loader. Keep packed routed weights on the GPU."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

# Narrow the compiled kernel ABI to the inspected preview revision.
# Matrix shapes and dtypes must match before handing a pointer to the CUDA code.
_LAYOUT = "d5c5a989cf88dc4c62f12ed7505f01905167dc8c12cd576b0e5bffe762b8e4c5"
_PARAMS = "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297"
_TEKKEN = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"


def validate_layout(shards):
    rows = []
    for shard in shards.values():
        for name in shard.keys():  # noqa: SIM118 - safe_open exposes keys(), not iteration
            item = shard.get_slice(name)
            rows.append((name, item.get_dtype(), item.get_shape()))
    raw = json.dumps(sorted(rows), separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != _LAYOUT:
        raise ValueError("Unsupported Nano tensor names, shapes or element types")


class Release(ExitStack):
    def __init__(self, root):
        super().__init__()
        root = Path(root)
        params = (root / "params.json").read_bytes()
        if hashlib.sha256(params).hexdigest() != _PARAMS:
            raise ValueError("Unsupported Nano parameters")
        with (root / "tekken.json").open("rb") as tokenizer:
            if hashlib.file_digest(tokenizer, "sha256").hexdigest() != _TEKKEN:
                raise ValueError("Tokenizer differs from the Nano release")
        self.config = json.loads(params)
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())
        self.files = index["weight_map"]
        expected = {f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)}
        if set(self.files.values()) != expected:
            raise ValueError("Expected four Nano shards")
        self.shards = {}
        with ExitStack() as stack:
            for name in sorted(expected):
                file = stack.enter_context(safe_open(root / name, framework="pt"))
                if set(file.keys()) != {k for k, v in self.files.items() if v == name}:
                    raise ValueError(f"Tensor index mismatch for {name}")
                self.shards[name] = file
            validate_layout(self.shards)
            self.enter_context(stack.pop_all())

    def read(self, name):
        return self.shards[self.files[name]].get_tensor(name)

    def experts(self, layer):
        def stack(proj, suffix):
            prefix = (
                "mtp_layers.0.experts." if layer == -1 else f"layers.{layer}.experts."
            )
            parts = [self.read(f"{prefix}{i}.w{proj}.{suffix}") for i in range(512)]
            if any(t.dtype != torch.uint8 or t.shape != parts[0].shape for t in parts):
                raise ValueError("invalid packed experts")
            dest = torch.empty((512, *parts[0].shape), dtype=torch.uint8, device="cuda")
            for i in range(0, 512, 32):
                dest[i : i + 32].copy_(torch.stack(parts[i : i + 32]))
            return dest

        return [(stack(i, "weight"), stack(i, "weight_scale")) for i in (1, 2)]
