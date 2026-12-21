"""Weight inventory for a single unassisted, short text decode step."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pack_reconstruction import names
from reconstruction import TILES
from weights import Release

QKVG = {
    "attention.wq.weight",
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.wo_gate.weight",
}
LONG_ONLY = (
    "attention.indexer.wq_b.",
    "attention.indexer.q_input_norm.",
    "attention.indexer.weights_proj.",
)


def inventory(base, mode):
    if mode not in ("dense", "exact", "fast95", "fast90"):
        raise ValueError("unknown mode")
    pairs = names(base.files)
    c = Counter()
    top = base.config["moe"]["num_experts_per_tok"]
    pattern = base.config["hybrid_layer_pattern"]
    for name, shard in base.files.items():
        if not name.startswith("layers.") and name != "output.weight":
            continue
        item = base.shards[shard].get_slice(name)
        shape = tuple(item.get_shape())
        n = math.prod(shape)
        if name == "output.weight":
            c["head"] = n + 4 * shape[0] if mode.startswith("fast") else 2 * n
            continue
        _, i, key = name.split(".", 2)
        if key.startswith("experts."):
            if key.startswith("experts.0."):
                c["experts"] += top * n
            continue
        if key.endswith(".qscale_weight") or key.startswith(LONG_ONLY):
            continue
        if pattern[int(i)] == "M" and key in QKVG:
            c["qkvg"] += n + 4 * shape[0] if mode == "fast90" else 2 * n
        elif key == "gate.weight":
            c["routing"] += 4 * n
        elif name in pairs and shape in TILES:
            c["scaled"] += 2 * n if mode == "dense" else n + 4 * (n // 32)
        else:
            c["other"] += n * (
                4 if item.get_dtype() == "F32" or key.endswith("_logit") else 2
            )
    # One BF16 embedding lookup, final norm, FP32 residual readout.
    c["other"] += 2 * 3072 * 2 + 3 * 4
    return c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gbps", type=float, default=1500)
    args = parser.parse_args()
    if not math.isfinite(args.gbps) or args.gbps <= 0:
        parser.error("provide positive decimal GB/s")
    with Release(args.root) as base:
        for mode in ("dense", "exact", "fast95", "fast90"):
            c = inventory(base, mode)
            total = sum(c.values())
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "bytes": c,
                        "total_bytes": total,
                        "ideal_tps": round(args.gbps * 1e9 / total, 3),
                    }
                )
            )


if __name__ == "__main__":
    main()
