"""Read-only release inventory and tokenizer fixtures. Run in a fresh output folder."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np
from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def inventory(root, folder, stack):
    folder.mkdir(mode=0o700)

    def load(name):
        return json.loads((root / name).read_bytes())

    p = load("params.json")
    index = load("consolidated.safetensors.index.json")
    tensors = {}
    handles = {}
    for file in sorted(root.glob("consolidated-*.safetensors")):
        h = handles[file.name] = stack.enter_context(file.open("rb"))
        n = int.from_bytes(h.read(8), "little")
        header = json.loads(h.read(n))
        header.pop("__metadata__", None)
        end = 0
        for k, v in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
            a, b = v["data_offsets"]
            dt, shape = v["dtype"], v["shape"]
            assert (
                a == end
                and k not in tensors
                and b - a == math.prod(shape) * {"U8": 1, "BF16": 2, "F32": 4}[dt]
            ), k
            tensors[k] = dt, shape, file.name, n + 8 + a, b - a
            end = b
        assert end + n + 8 == file.stat().st_size
    assert {k: v[2] for k, v in tensors.items()} == index["weight_map"]
    assert sum(v[-1] for v in tensors.values()) == index["metadata"]["total_size"]
    layout = sorted((k, dt, shape) for k, (dt, shape, *_) in tensors.items())
    layout_id = hashlib.sha256(
        json.dumps(layout, separators=(",", ":")).encode()
    ).hexdigest()
    print("layout", layout_id)
    with gzip.open(folder / "tensor-inventory.tsv.gz", "wt") as out:
        print(
            "tensor",
            "dtype",
            "shape",
            "shard",
            "absolute_offset",
            "bytes",
            sep="\t",
            file=out,
        )
        for k, v in tensors.items():
            print(k, *v, sep="\t", file=out)

    tok = Tekkenizer.from_file(root / "tekken.json")
    raw = load("tekken.json")
    assert (
        tok.n_words == p["vocab_size"] == len(raw["vocab"]) + len(raw["special_tokens"])
    )
    fixtures = []
    for s in [
        "",
        "Hello, world!",
        "  café\tnaïve\r\n",
        "e\u0301 ≠ é",
        "中文 عربى 🦦",
        "1234567890123",
        "[INST] x [/INST]",
        "def f(x):\n    return x + 1\n",
    ]:
        for bos, eos in [(False, False), (True, False), (True, True)]:
            ids = tok.encode(s, bos=bos, eos=eos)
            assert tok.decode(ids) == s
            fixtures.append({"text": s, "bos": bos, "eos": eos, "ids": ids})
    (folder / "tekken-fixtures.json").write_text(
        json.dumps(
            {
                "version": version("mistral-common"),
                "config": raw["config"],
                "fixtures": fixtures,
            },
            indent=2,
        )
    )
    pattern = p["hybrid_layer_pattern"]
    assert len(pattern) == p["n_layers"]
    blocks = []
    for i, x in enumerate(pattern):
        if x in "M*":
            blocks.append(
                {
                    "block": len(blocks),
                    "mixer_id": i,
                    "mixer": "GDP" if x == "M" else "sparse",
                    "ffn": None,
                }
            )
            assert f"layers.{i}.attention.wq.weight" in tensors
        else:
            assert x in "-E" and blocks[-1]["ffn"] is None
            blocks[-1].update(ffn="dense" if x == "-" else "MoE", ffn_id=i)
            if x == "E":
                assert f"layers.{i - 1}.router_biases" in tensors
            else:
                assert f"layers.{i}.ffn.ffn.w1.weight" in tensors
    (folder / "architecture.json").write_text(
        json.dumps({"params": p, "blocks": blocks}, indent=2)
    )
    counts = Counter()
    with gzip.open(folder / "scales.tsv.gz", "wt") as out:
        print(
            "scale",
            "weight",
            "groups",
            "min_exponent",
            "max_exponent",
            "sha256",
            sep="\t",
            file=out,
        )
        for k, (dt, shape, file, off, size) in tensors.items():
            if not k.endswith((".qscale_weight", ".weight_scale")):
                continue
            key = k.rsplit(".", 1)[0] + ".weight"
            typ, (m, n), *_ = tensors[key]
            h = handles[file]
            h.seek(off)
            buf = h.read(size)
            assert len(buf) == size
            if dt == "F32":
                assert typ == "BF16" and shape == [m, n // 32] and n % 32 == 0
                bits = np.frombuffer(buf, dtype="<u4")
                assert not (bits & 0x807FFFFF).any(), k
                ex = bits >> 23
                assert ex.min() > 0, k
            else:
                assert dt == typ == "U8" and shape == [m, n // 16] and n % 16 == 0
                ex = np.frombuffer(buf, dtype="u1")
            assert ex.max() < 255, k
            counts[dt] += 1
            print(
                k,
                key,
                len(ex),
                int(ex.min()),
                int(ex.max()),
                hashlib.sha256(buf).hexdigest(),
                sep="\t",
                file=out,
            )
    print(len(tensors), counts, len(blocks), len(fixtures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("inventory validation requires assertions")
    with ExitStack() as stack:
        inventory(args.root, args.output, stack)
