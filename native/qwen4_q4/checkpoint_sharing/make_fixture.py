"""Generate one synthetic parent and four independent GPU controls."""

import json
import os
import time
from pathlib import Path
import sys
import hashlib
from engine import engine
from tools.strata_tokenizer import Tokenizer

M = Path(os.environ["PCC_MODEL_ROOT"])


os.umask(0o077)
root = Path(sys.argv[1]).resolve()
root.mkdir(mode=0o700, exist_ok=False)
if any(c.isspace() for c in str(root)):
    raise ValueError("Choose a path without whitespace")
tk = Tokenizer.from_gguf(M / "model/trunk40.gguf")


def enc(text):
    return tk.encode(text, parse_special=True)


start = enc(
    "<|im_start|>user\nRemember the four project codes in the following ledger. Ignore routine readings.\n"
)
end = enc(
    "\nEnd ledger. Reply only READY.<|im_end|>\n<|im_start|>assistant\n<think></think>READY<|im_end|>\n<|im_start|>user\n"
)
jobs = [
    ("A", "Mercury", "7821"),
    ("B", "Venus", "2594"),
    ("C", "Mars", "6348"),
    ("D", "Saturn", "9157"),
]
size = int(os.environ.get("PCC_BENCH_TOKENS", "131072"))
if size not in (131072, 320000):
    raise ValueError("Choose 131072 or 320000")
positions = (
    [401, 35782, 87123, 126401] if size == 131072 else [401, 95782, 197123, 312401]
)
records = enc(
    "".join(
        f"Line {i:05d} sensor {i % 31} checked. Reading {(i * 397) % 997} units. Quality normal.\n"
        for i in range(9000 if size == 131072 else 20000)
    )
)
prefix = list(start)


def fill(n):
    if n > len(prefix):
        prefix.extend(records[len(prefix) : n])


for pos, (_, name, code) in zip(positions, jobs):
    fill(pos)
    prefix.extend(enc(f"\nIMPORTANT. The project code for {name} is {code}.\n"))
fill(size - len(end))
prefix += end
if len(prefix) != size:
    raise ValueError(len(prefix))
tasks = {}
for host, name, code in jobs:
    question = enc(
        f"What is the project code for {name}? Only four digits.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    tasks[host] = dict(tokens=size, question=question, expected=enc(code), name=name)
path = root / "long.slot"
with engine(sys.argv[2:]) as call:
    start = time.monotonic()
    _, count = call(
        "GEN 0 prefill=1 " + ",".join(map(str, prefix + [question[0]])), "DONE "
    )
    if int(count[8]):
        raise ValueError("Expected cold test")
    _, save = call("SAVE " + str(path), "SAVED ")
    if int(save[1]) != len(prefix):
        raise ValueError("Wrong length")
    print("CREATED", path.stat().st_size, time.monotonic() - start, flush=True)
    for host, task in tasks.items():
        call("RESTORE " + str(path), "RESTORED ")
        out, counts = call(
            "GEN 10 " + ",".join(map(str, prefix + task["question"])), "DONE "
        )
        if int(counts[8]) != size or int(counts[14]) != len(task["question"]):
            raise RuntimeError("GPU control replayed prefix")
        task["gpu"] = out
        print("CONTROL", host, task["name"], tk.decode(out), flush=True)
    with path.open("rb") as f:
        (root / "sha256").write_text(hashlib.file_digest(f, "sha256").hexdigest())
    (root / "tasks.json").write_text(json.dumps(tasks))
