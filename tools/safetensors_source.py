"""Checked byte ranges in local indexed SafeTensors files."""

from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import struct


DTYPE_BYTES = {"BF16": 2, "F8_E4M3": 1, "F32": 4, "I64": 8}
MAX_HEADER_BYTES = 100_000_000  # SafeTensors format limit


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def json_object(data):
    obj = json.loads(data, object_pairs_hook=_unique_keys)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


@dataclass(frozen=True)
class TensorRange:
    path: Path
    offset: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self):
        return prod(self.shape) * DTYPE_BYTES[self.dtype]

    def rows(self, start, count):
        """Return a view of consecutive rows along the outermost axis."""
        if not self.shape or start < 0 or count <= 0 or start + count > self.shape[0]:
            raise ValueError("row range outside tensor")
        row_bytes = prod(self.shape[1:]) * DTYPE_BYTES[self.dtype]
        return TensorRange(self.path, self.offset + start * row_bytes,
                           (count, *self.shape[1:]), self.dtype)

    def read(self, source):
        source.seek(self.offset)
        data = source.read(self.nbytes)
        if len(data) != self.nbytes:
            raise ValueError(f"{self.path.name}: short read at byte {self.offset}")
        return data


def _read_shard(path):
    with path.open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path.name}: truncated SafeTensors header length")
        size, = struct.unpack("<Q", prefix)
        if not 2 <= size <= MAX_HEADER_BYTES:
            raise ValueError(f"{path.name}: invalid SafeTensors header size {size}")
        encoded = source.read(size)
        if len(encoded) != size or not encoded.startswith(b"{"):
            raise ValueError(f"{path.name}: invalid SafeTensors header")
        header = json_object(encoded)
        payload_bytes = source.seek(0, 2) - 8 - size

    metadata = header.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"{path.name}: invalid __metadata__")
    tensors = {}
    regions = []
    for name, fields in header.items():
        if not isinstance(fields, dict) or fields.keys() != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"{path.name}: invalid tensor description for {name}")
        dtype, shape, offsets = fields["dtype"], fields["shape"], fields["data_offsets"]
        if (not isinstance(dtype, str) or dtype not in DTYPE_BYTES or not isinstance(shape, list)
                or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError(f"{path.name}: invalid shape or dtype for {name}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int for n in offsets)):
            raise ValueError(f"{path.name}: invalid offsets for {name}")
        start, end = offsets
        tensor = TensorRange(path, 8 + size + start, tuple(shape), dtype)
        if not 0 <= start <= end <= payload_bytes or end - start != tensor.nbytes:
            raise ValueError(f"{path.name}: byte count or offset mismatch for {name}")
        regions.append((start, end, name))
        tensors[name] = tensor

    frontier = 0
    for start, end, name in sorted(regions):
        if start != frontier:
            raise ValueError(f"{path.name}: payload gap or overlap at {name}")
        frontier = end
    if frontier != payload_bytes:
        raise ValueError(f"{path.name}: unindexed payload bytes")
    return tensors


def indexed_tensors(directory):
    """Cross-check the index with every named shard before exposing byte ranges."""
    directory = Path(directory)
    index = json_object((directory / "model.safetensors.index.json").read_bytes())
    shards = {}
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("missing or empty SafeTensors weight_map")
    for name, shard in weight_map.items():
        if (not isinstance(shard, str) or Path(shard).name != shard
                or not shard.endswith(".safetensors")):
            raise ValueError(f"invalid SafeTensors shard for {name}: {shard!r}")
        shards.setdefault(shard, set()).add(name)

    tensors = {}
    for shard, names in sorted(shards.items()):
        found = _read_shard(directory / shard)
        missing = names - found.keys()
        extra = found.keys() - names
        if missing or extra:
            raise ValueError(f"{shard}: index mismatch: missing={sorted(missing)[:4]}, "
                             f"unexpected={sorted(extra)[:4]}")
        tensors.update(found)
    return tensors
