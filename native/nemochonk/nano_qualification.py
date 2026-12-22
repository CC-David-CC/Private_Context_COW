"""Check the private qualification record before opening an opt-in PCC backend.

The operator pins the trusted reference profile independently. A receipt records
local test evidence. It is not a signature or an estimate for arbitrary prompts.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

MODES = {"exact": 100, "fast95": 95, "fast90": 90}
VERSION = "nano-common-prefix-v1"
PROMPTS, STEPS = 36, 160


def passes(mode, hits, count):
    return (
        type(hits) is int
        and type(count) is int
        and 0 <= hits <= count
        and count > 0
        and 100 * hits >= MODES[mode] * count
    )


def require(ok, label):
    if not ok:
        raise ValueError("Nano qualification failed at " + label)


def checksum(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def validate(record, mode, profile, reference, capacity=400000):
    require(isinstance(record, dict), "record")
    for value in (profile, reference, record.get("bank"), record.get("log")):
        require(
            isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "identity"
        )
    require(
        record.get("version") == VERSION
        and record.get("mode") == mode
        and mode in MODES,
        "math mode",
    )
    require(
        profile != reference
        and record.get("profile") == profile
        and record.get("baseline") == reference,
        "execution or reference changed",
    )
    require(
        type(capacity) is int
        and capacity in (400000, 800000, 1048576)
        and type(record.get("capacity", 400000)) is int
        and record.get("capacity", 400000) == capacity,
        "capacity",
    )
    require(record.get("checks") == checks(mode, capacity), "incomplete checks")
    counts = record.get("hits")
    require(
        isinstance(counts, list)
        and len(counts) == PROMPTS
        and all(type(n) is int and 0 <= n <= STEPS for n in counts),
        "coverage",
    )
    require(passes(mode, sum(counts), PROMPTS * STEPS), "minimum top-1 agreement")
    require(
        record.get("checksum")
        == checksum({k: v for k, v in record.items() if k != "checksum"}),
        "damaged record",
    )


def checks(mode, capacity=400000):
    common = [
        "rollback-1-4",
        "restore",
        "abort",
        "schema",
        "grammar",
        "image",
        "target-mtp",
        f"capacity-{capacity}",
    ]
    return common + (["full-logits", "routes", "state"] if mode == "exact" else [])


def meets_floor(record, minimum):
    """Apply a stronger operator policy to an already validated receipt."""
    require(minimum in ("90", "95", "100"), "PCC_NANO_MIN_TOP1 must be 90, 95 or 100")
    if minimum == "100" and record["mode"] != "exact":
        return False
    floor = max(int(minimum), MODES[record["mode"]])
    return 100 * sum(record["hits"]) >= floor * PROMPTS * STEPS


def require_qualification(mode, profile, capacity=400000):
    path = os.getenv("PCC_NANO_QUALIFICATION")
    require(path, "missing PCC_NANO_QUALIFICATION")
    reference = os.getenv("PCC_NANO_REFERENCE_ID")
    require(reference, "missing PCC_NANO_REFERENCE_ID")
    record = json.loads(Path(path).read_text())
    validate(record, mode, profile, reference, capacity)
    minimum = os.getenv("PCC_NANO_MIN_TOP1", str(MODES[mode]))
    require(meets_floor(record, minimum), "operator agreement floor")


def certify(ref, run, log, reference):
    """Recompute the denominator and hits, then verify a complete --long run."""
    mode = run["mode"]
    capacity = run.get("capacity", 400000)
    require(
        type(capacity) is int
        and capacity in (400000, 800000, 1048576)
        and type(ref.get("capacity", 400000)) is int
        and ref.get("capacity", 400000) == capacity,
        "reference capacity",
    )
    require(
        mode in MODES
        and ref["mode"] is None
        and ref["profile"] == reference
        and run["baseline"] == reference,
        "reference",
    )
    require(
        len(ref["rows"]) == len(run["rows"]) == PROMPTS
        and len({row["prefix"] for row in ref["rows"]}) == PROMPTS,
        "bank",
    )
    counts = []
    for original, candidate in zip(ref["rows"], run["rows"], strict=True):
        require(candidate["prefix"] == original["prefix"], "prefix")
        for row in (original, candidate):
            require(
                len(row["ids"]) == STEPS
                and all(type(t) is int and 0 <= t < 262144 for t in row["ids"]),
                "token IDs",
            )
        if mode == "exact":
            require(original == candidate, "full logits")
        counts.append(
            sum(a == b for a, b in zip(original["ids"], candidate["ids"], strict=True))
        )
    require(run["counts"] == [[n, STEPS] for n in counts], "agreement summary")
    lines = log.splitlines()
    require(lines and lines[-1] == "PASS " + mode, "completion")
    require(
        any(line.startswith("loaded " + run["profile"] + " ") for line in lines),
        "log profile",
    )
    for i, hits in enumerate(counts):
        require(
            any(
                line.startswith(f"prompt {i} {STEPS} [[{hits}, {STEPS}]] ")
                for line in lines
            ),
            "logged prompt",
        )
    for i in range(1, 5):
        require(f"boundary {i} state differences 0 []" in lines, "rollback")
    require(
        "replay passed 16" in lines
        and "trial 5" in lines
        and any(line.startswith(f"prefill {capacity - 16} ") for line in lines)
        and (
            capacity == 400000 or f"capacity and overflow verified {capacity}" in lines
        ),
        "full run",
    )
    record = {
        "version": VERSION,
        "mode": mode,
        "profile": run["profile"],
        "baseline": reference,
        "hits": counts,
        "checks": checks(mode, capacity),
        "bank": checksum(ref),
        "log": checksum(log),
    }
    if capacity != 400000:
        record["capacity"] = capacity
    record["checksum"] = checksum(record)
    validate(record, mode, run["profile"], reference, capacity)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    record = certify(
        json.loads(args.bank.read_text()),
        json.loads((args.run / "agreement.json").read_text()),
        args.log.read_text(),
        os.environ["PCC_NANO_REFERENCE_ID"],
    )
    with (args.run / "qualification.json").open("x") as f:
        json.dump(record, f, sort_keys=True)
    print(record["mode"], sum(record["hits"]), "/", PROMPTS * STEPS, record["profile"])


if __name__ == "__main__":
    main()
