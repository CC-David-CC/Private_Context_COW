"""Validated, device-resident Nano ranges for Strata's checkpoint loader."""

import hashlib
import json
from pathlib import Path

import torch

from weights import Release

# Canonical inventory includes the source shard, absolute offset and byte count.
_RANGES = "c50d62664e66214d6dde4e6c5ec29bfc3b2e31a2a63e25003dd96cf767da9499"
_TYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}


def ranges(root, release):
    rows = []
    for file in release.shards:
        with (root / file).open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("invalid Nano header length")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        for name, spec in header.items():
            start, end = spec["data_offsets"]
            rows.append(
                (
                    name,
                    spec["dtype"],
                    spec["shape"],
                    file,
                    size + 8 + start,
                    end - start,
                )
            )
    raw = json.dumps(sorted(rows), separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != _RANGES:
        raise ValueError("unexpected Nano shard ranges")
    return {name: fields for name, *fields in rows}


def plan(rows):
    def order(name):
        if ".experts." in name:
            prefix, rest = name.split(".experts.")
            expert, suffix = rest.split(".", 1)
            return prefix, suffix, int(expert)
        return name, "", 0

    lines = ["strata-nano-ranges-v1"]
    for name in sorted(rows, key=order):
        dtype, shape, file, offset, _ = rows[name]
        block = (0, 0, "-")
        scale = name.removesuffix(".weight") + ".qscale_weight"
        if dtype == "U8":
            if name.endswith(".weight_scale"):
                dtype = "E8M0"
            else:
                dtype = "MXFP4_PAIR"
                block = (1, 32, name + "_scale")
        elif name.endswith(".weight") and scale in rows:
            dtype = "MX_BF16"
            block = (1, 32, scale)
        fields = (name, "device", dtype, file, offset, len(shape), *shape, *block)
        lines.append(" ".join(map(str, fields)))
    return "\n".join(lines) + "\n"


class WorkspaceOps:
    """Graph scratch is local to a target or draft and outlives loader exit."""

    def __init__(self, module):
        self._module = module
        self.dense = module.GraphDense()

    def __getattr__(self, name):
        return getattr(self._module, name)


class StrataRelease:
    def __init__(self, root, *, part="target", reconstruct=False):
        import _nano_strata

        if Path(_nano_strata.__file__).resolve() != Path(__file__).resolve().with_name(
            "_nano_strata.so"
        ):
            raise ValueError("unexpected Strata loader location")
        if part not in ("target", "draft", "vision", "all"):
            raise ValueError("unknown Nano weight subset")
        with Release(root) as release:
            self.config = release.config
            rows = ranges(Path(root), release)

            def included(name):
                if part == "vision":
                    return name.startswith(
                        (
                            "vision_encoder.",
                            "vision_language_adapter.",
                            "patch_merger.",
                            "pre_mm_projector_norm.",
                        )
                    )
                if part == "draft":
                    return name.startswith("mtp_")
                return (
                    part == "all"
                    or name.startswith("layers.")
                    or name
                    in (
                        "tok_embeddings.weight",
                        "output.weight",
                        "norm.weight",
                        "wide_residual_readout.read_logit",
                    )
                )

            self.files = {k: v for k, v in release.files.items() if included(k)}
        self.rows = {k: rows[k] for k in self.files}
        self.companion = {}
        device_rows = self.rows
        if reconstruct:
            if part != "target":
                raise ValueError("Only the Nano target supports reconstruction")
            from reconstruction import load_companion

            self.companion, omitted = load_companion(root, self.rows)
            device_rows = {k: v for k, v in self.rows.items() if k not in omitted}
        self.owner = _nano_strata.Weights(
            str(root), plan(device_rows), torch.cuda.current_device()
        )

        self.arena_bytes = self.owner.arena_bytes
        self.ops = WorkspaceOps(_nano_strata) if part != "vision" else _nano_strata

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.owner = None  # live DLPack tensors retain ownership

    def read(self, name):
        dtype, shape, *_ = self.rows[name]
        return (
            torch.from_dlpack(self.owner.view([name])).view(_TYPES[dtype]).view(shape)
        )

    def experts(self, layer):
        prefix = "mtp_layers.0" if layer == -1 else f"layers.{layer}"

        def group(proj, suffix):
            names = [f"{prefix}.experts.{i}.w{proj}.{suffix}" for i in range(512)]
            shape = self.rows[names[0]][1]
            return torch.from_dlpack(self.owner.view(names)).view(512, *shape)

        return [(group(i, "weight"), group(i, "weight_scale")) for i in (1, 2)]
