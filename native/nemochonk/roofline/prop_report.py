"""Recalculate paired proposal rates and ensure complete coverage."""

import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ("control", "draft8", "branches")


def report(rows):
    want = {
        (rep, prompt, arm) for rep in range(1, 6) for prompt in range(6) for arm in ARMS
    }
    if (
        len(rows) != len(want)
        or {(r["rep"], r["prompt"], r["arm"]) for r in rows} != want
    ):
        raise ValueError("incomplete or duplicate trials")
    for row in rows:
        if not (
            row["n"] == 192
            and row["free"] >= 8 * 2**30
            and 0 < row["decode"]
            and math.isfinite(row["decode"])
            and 0 < row["stats"]["windows"] <= row["n"]
        ):
            raise ValueError("invalid time, token count or memory")
    for arm in ARMS:
        trials = []
        group = [row for row in rows if row["arm"] == arm]
        for rep in range(1, 6):
            trials.append(1152 / sum(r["decode"] for r in group if r["rep"] == rep))
        print(
            arm,
            "median",
            round(statistics.median(trials), 3),
            "tokens/s",
            [round(rate, 3) for rate in trials],
        )
        rates = []
        for i in range(6):
            cases = [r for r in group if r["prompt"] == i]
            if any(r["stats"] != cases[0]["stats"] for r in cases):
                raise ValueError("proposal statistics changed between runs")
            rates.append(round(statistics.median(192 / r["decode"] for r in cases), 3))
        print("per prompt", rates)
        metrics = {k for row in group for k in row["stats"]}
        print(
            "per trial",
            {
                k: sum(row["stats"].get(k, 0) for row in group if row["rep"] == 1)
                for k in sorted(metrics)
            },
        )


if __name__ == "__main__":
    report(json.loads(Path(sys.argv[1]).read_text()))
