"""Compare ordinary and MTP PCC stores produced by qualify_mixed_long.py."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experimental/branching_context/src")
)
from context_time_travel.input_spans import InputHistory
from context_time_travel.store import Store

# NanoCOW v2 writes the target first, followed by draft KV and index rows
# for every position except the last. PCC appends a separate FP32 frontier.
FRONTIER = 262144 * 4
DRAFT_ROW = 512 * 2 + 132


def read_exact(f, size):
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated state")
    return data


def fingerprint(path, cells, mtp):
    draft = (cells - 1) * DRAFT_ROW if mtp else 0
    size = path.stat().st_size - 40 - draft - 32 - FRONTIER
    if size < FRONTIER:
        raise ValueError("missing target")
    with path.open("rb") as f:
        header = read_exact(f, 40)
        if not header.startswith(b"NanoCOW\x02"):
            raise ValueError("unexpected image format")
        image = hashlib.sha256(header)
        target = hashlib.sha256()
        logits = read_exact(f, FRONTIER)
        image.update(logits)
        target.update(logits)
        for length, include in ((size - FRONTIER, True), (draft, False)):
            while length:
                data = read_exact(f, min(8 << 20, length))
                image.update(data)
                if include:
                    target.update(data)
                length -= len(data)
        checksum = read_exact(f, 32)
        if image.digest() != checksum:
            raise ValueError("invalid image checksum")
        image.update(checksum)
        frontier = read_exact(f, FRONTIER)
        image.update(frontier)
        if f.read(1) or image.hexdigest() != path.stem:
            raise ValueError("invalid PCC payload")
        if frontier != logits:
            raise ValueError("PCC frontier differs from checkpoint logits")
    return size, target.hexdigest()


def inspect(store, branch, mtp):
    tip = store.head(branch).tip
    history = InputHistory(store.input_lineage(tip)[1])
    folder = store.root / "checkpoints"
    manifest = json.loads((folder / (tip + ".json")).read_text())["manifest"]
    if manifest["consumed"] != len(history):
        raise ValueError("wrong history length")
    images = [
        (s["original_sha256"], s["embedding_sha256"])
        for s in history.spans
        if s["kind"] == "image"
    ]
    if len({original for original, _ in images}) != 2:
        raise ValueError("expected two distinct uploads")
    path = folder / (manifest["payload_sha256"] + ".state")
    return history.native_tokens, images, fingerprint(path, len(history), mtp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary", type=Path)
    parser.add_argument("mtp", type=Path)
    args = parser.parse_args()
    ordinary, mtp = Store(args.ordinary), Store(args.mtp)
    results = {}
    for name in ("primary", "sibling", "replay"):
        a = inspect(ordinary, name, False)
        b = inspect(mtp, name, True)
        for field, x, y in zip(("tokens", "images", "target"), a, b, strict=True):
            if x != y:
                raise ValueError(f"{name} differs across modes in {field}")
        results[name] = a
        print(name, len(a[0]), "positions matched", *a[2], flush=True)
    primary, sibling, replay = results.values()
    if (
        primary != replay
        or primary[0][:-32] != sibling[0][:-32]
        or primary[1] == sibling[1]
        or primary[2] == sibling[2]
    ):
        raise ValueError("replay or sibling isolation mismatch")


if __name__ == "__main__":
    main()
