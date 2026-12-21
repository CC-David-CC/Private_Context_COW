"""Summarize qualified Nano trials without tokens, log data or local paths."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nano_qualification import (
    MODES,
    PROMPTS,
    STEPS,
    checksum,
    meets_floor,
    require,
    validate,
)


def summarize(rows):
    keys = {
        (rep, mode, p)
        for rep in range(1, 6)
        for mode in ("target", "mtp")
        for p in range(6)
    }
    require(
        len(rows) == len(keys)
        and {(r["rep"], r["mode"], r["prompt"]) for r in rows} == keys,
        "trial coverage",
    )
    prefixes = {}
    for r in rows:
        require(
            r["n"] == 192
            and all(
                math.isfinite(r[k]) and r[k] > 0
                for k in ("decode", "feed", "prefix", "calls", "free")
            ),
            "timing sample",
        )
        require(
            r["prefix"] == prefixes.setdefault(r["prompt"], r["prefix"]),
            "prefix length",
        )
    results = {
        "prefixes": [prefixes[p] for p in range(6)],
        "min_sampled_free_GiB": round(min(r["free"] for r in rows) / 2**30, 3),
    }
    for mode in ("target", "mtp"):
        trials = []
        for rep in range(1, 6):
            group = [r for r in rows if r["rep"] == rep and r["mode"] == mode]

            def rate(count, seconds, group=group):
                return round(
                    sum(r[count] for r in group) / sum(r[seconds] for r in group), 4
                )

            trials.append(
                {
                    "decode_tps": rate("n", "decode"),
                    "feed_tps": rate("prefix", "feed"),
                    "tokens_per_window": rate("n", "calls"),
                }
            )
        task_metrics = []
        for index in range(6):
            task = [r for r in rows if r["mode"] == mode and r["prompt"] == index]
            task_metrics.append(
                {
                    "prompt": index,
                    "median_feed_ms": round(
                        statistics.median(r["feed"] for r in task) * 1000, 3
                    ),
                    "median_total_ms": round(
                        statistics.median(r["feed"] + r["decode"] for r in task) * 1000,
                        3,
                    ),
                    "median_decode_tps": round(
                        statistics.median(r["n"] / r["decode"] for r in task), 4
                    ),
                }
            )
        results[mode] = {
            "by_prompt": task_metrics,
            "trials": trials,
            "median": {
                k: statistics.median(row[k] for row in trials) for k in trials[0]
            },
        }
    return results


def report(base, bank, candidates, draft8=None):
    data = json.loads(bank.read_text())
    require(data["mode"] is None and len(data["rows"]) == PROMPTS, "original bank")

    def timings(root):
        return summarize(json.loads((root / "timing.json").read_text()))

    measurements = {"reference": timings(base)}
    profiles = set()
    for root in [*candidates, *([draft8] if draft8 else [])]:
        record = json.loads((root / "qualification.json").read_text())
        mode = record["mode"]
        validate(record, mode, record["profile"], data["profile"])
        if root == draft8:
            require(mode == "exact", "INT8 proposals need exact verification")
        key = "exact_draft8" if root == draft8 else mode
        require(
            record["bank"] == checksum(data)
            and key not in measurements
            and record["profile"] not in profiles,
            "comparison",
        )
        profiles.add(record["profile"])
        summary = timings(root)
        require(summary["prefixes"] == measurements["reference"]["prefixes"], "panel")
        summary.update(
            {
                "hits_by_prompt": record["hits"],
                "agreement_pct": round(
                    100 * sum(record["hits"]) / (PROMPTS * STEPS), 5
                ),
                "floor_pct": MODES[mode],
                "eligible": [f for f in ("90", "95", "100") if meets_floor(record, f)],
                "profile": record["profile"],
                "checks": record["checks"],
            }
        )
        measurements[key] = summary
    fastest = {}
    for floor in ("90", "95", "100"):
        eligible = [
            mode
            for mode, row in measurements.items()
            if floor in row.get("eligible", [])
        ]
        fastest[floor] = max(
            eligible,
            key=lambda m: measurements[m]["mtp"]["median"]["decode_tps"],
            default=None,
        )
    return {
        "fastest_qualified_mtp": fastest,
        "reference_profile": data["profile"],
        "prompts": PROMPTS,
        "steps": STEPS,
        "timed_tokens_per_prompt": 192,
        "measurements": measurements,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("candidates", nargs="+", type=Path)
    p.add_argument(
        "--draft8",
        type=Path,
        help="separate qualified exact run with the INT8 proposal head",
    )
    a = p.parse_args()
    print(
        json.dumps(
            report(a.base, a.bank, a.candidates, a.draft8), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
