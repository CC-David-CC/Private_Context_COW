"""Combine four recorded Exact runs only when their reference and control panels agree."""

import json
from pathlib import Path

if __package__:
    from .math_chart import chart
else:
    from math_chart import chart

LABELS = {
    "reference": "Reference",
    "exact": "Exact",
    "packaged": "INT8 draft",
    "smaller": "64K draft",
    "planes": "Packed out",
    "lookup": "Lookup",
    "fast95": "Fast95",
    "fast90": "Fast90",
}
# Public aggregate fingerprints identify each experiment, including its layout.
PROFILES = {
    "packaged": (
        "math267.json",
        "1298fe0e30fdc652aab9d2dffd5e5851b7d1e73aec2dc540b9a74753823d52e7",
    ),
    "smaller": (
        "math277.json",
        "a705b129e5c9247a4faf1c0d79d8c608ca2a80ce2633bcada64d09a21d6d4a28",
    ),
    "planes": (
        "math284.json",
        "5e0f653aca976b0fded5cef89a544d09a997c4fb3690241d24d82450ac4c767d",
    ),
    "lookup": (
        "math292.json",
        "071ebdcc0843bc37aae61ec52c1737f960b87708c77a9d219175d7c9dcf34e7d",
    ),
}


def combine(reports):
    first = reports["packaged"]
    controls = {
        k: first["measurements"][k] for k in ("reference", "exact", "fast95", "fast90")
    }
    results = controls.copy()
    for name, (_, profile) in PROFILES.items():
        d = reports[name]
        measures = d["measurements"]
        if (
            d["reference_profile"] != first["reference_profile"]
            or (d["prompts"], d["steps"], d["timed_tokens_per_prompt"])
            != (36, 160, 192)
            or any(measures[k] != control for k, control in controls.items())
        ):
            raise ValueError("inconsistent control or panel")
        row = measures["exact_draft8"]
        if (
            row["profile"] != profile
            or row["hits_by_prompt"] != [160] * 36
            or row["prefixes"] != controls["reference"]["prefixes"]
            or row["checks"] != controls["exact"]["checks"]
            or "full-logits" not in row["checks"]
            or "100" not in row["eligible"]
            or row["floor_pct"] != 100
            or any(len(row[key]["trials"]) != 5 for key in ("target", "mtp"))
        ):
            raise ValueError("wrong or incomplete Exact run")
        results[name] = row
    return {"measurements": results, "prompts": 36, "steps": 160}


if __name__ == "__main__":
    root = Path(__file__).parent
    data = {
        key: json.loads((root / source).read_text())
        for key, (source, _) in PROFILES.items()
    }
    print(chart(combine(data), names=LABELS))
