"""Verify a synthetic continuation against the GPU control."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time


def run(root, case, dest):
    from decode import Decoder
    from reverse import Draft, publish

    os.umask(0o077)
    source = root / "long.slot"
    with source.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != (root / "sha256").read_text().strip()
        ):
            raise ValueError("Checkpoint digest mismatch")
    task = json.loads((root / "tasks.json").read_text())[case]
    os.environ["SLOT"] = str(source)
    start = time.monotonic()
    model = Decoder()
    loaded = time.monotonic()
    reused = model.n
    if reused != task.get("tokens", 131072) or reused not in (131072, 320000):
        raise ValueError("Unexpected prefix length")
    draft = Draft() if dest else None
    rows = []
    question = task["question"]
    for i, tok in enumerate(question):
        nxt = model.step(tok)
        if draft:
            rows.append(
                draft.project(model, question[i + 1] if i + 1 < len(question) else nxt)
            )
    first = time.monotonic()
    out = []
    for _ in range(12):
        out.append(nxt)
        if nxt == 248046:
            break
        nxt = model.step(nxt)
        if draft:
            rows.append(draft.project(model, nxt))
    end = time.monotonic()
    print(
        json.dumps(
            dict(
                case=case,
                reused=reused,
                evaluated=len(question),
                gpu_match=out == task["gpu"],
                exact_format=out == task["expected"] + [248046],
                load_s=loaded - start,
                first_s=first - start,
                cpu_s=end - start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            )
        ),
        flush=True,
    )
    if out != task["gpu"] or out[-1] != 248046:
        raise ValueError("Different or incomplete continuation")
    if dest:
        publish(model, rows, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("case", choices=list("ABCD"))
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    run(args.folder, args.case, args.save)
