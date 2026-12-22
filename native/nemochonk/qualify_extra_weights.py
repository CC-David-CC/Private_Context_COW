"""Read-only inventory of additional exact storage candidates in the pinned text model."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from pack_reconstruction import encode, expand
from reconstruction import TILES
from roofline.lut_planes import decode
from weights import Release


def packed_strip(raw):
    # Avoid evaluating 245 ranges over millions of values on a failed strip.
    # An offending group rules out every range that leaves >4 of its exponents.
    from roofline.lut_planes import BLOCK, _codes

    if raw.dtype != np.uint16 or raw.ndim != 1 or not raw.size or raw.size % BLOCK:
        raise ValueError("whole BF16 groups required")
    exp = ((raw >> 7) & 255).astype(np.uint8)
    freq = np.bincount(exp, minlength=256)
    costs = np.convolve(freq, np.ones(12, dtype=int), mode="valid")
    starts = np.arange(len(costs))
    remaining = np.ones(len(costs), dtype=bool)
    for start in np.argsort(-costs, kind="stable"):
        if not remaining[start]:
            continue
        result = _codes(exp, start)
        if result is not None:
            codes, lut = result
            return (
                np.array(start, dtype=np.uint8),
                ((raw & 127) | ((raw >> 8) & 128)).astype(np.uint8),
                codes[::2] | (codes[1::2] << 4),
                lut,
                np.empty(0, dtype=np.uint8),
            )
        rows = np.flatnonzero(
            ((exp - np.uint8(start)) >= 12).reshape(-1, BLOCK).sum(1) > 4
        )
        for index in rows:
            group = np.unique(exp[index * BLOCK : (index + 1) * BLOCK]).astype(int)
            outside = ((group[None, :] - starts[:, None]) % 256 >= 12).sum(1)
            if outside[start] > 4:
                remaining &= outside <= 4
                break
        if remaining[start]:
            raise AssertionError("missing exclusion witness")
    raise ValueError("no shared range leaves at most four exceptions per block")


def candidates(reader):
    pattern = reader.config["hybrid_layer_pattern"]
    for name in sorted(reader.files):
        if name == "mtp_linear.weight":
            yield "draft-input", name
            continue
        if not name.startswith(("layers.", "mtp_layers.")) or not name.endswith(
            ".weight"
        ):
            continue
        prefix, i, key = name.split(".", 2)
        if key.startswith("experts."):
            continue
        draft = prefix == "mtp_layers"
        scale = name.removesuffix(".weight") + ".qscale_weight"
        if scale in reader.files:
            shape = tuple(reader.shards[reader.files[name]].get_slice(name).get_shape())
            if draft or shape not in TILES:
                yield ("draft-scaled" if draft else "target-scaled-small"), name
        elif key == "gate.weight":
            yield ("draft-router" if draft else "router"), name
        elif key in ("routed_expert_down_proj.weight", "routed_expert_up_proj.weight"):
            group = "bridge-down" if "down_proj" in key else "bridge-up"
            yield ("draft-" if draft else "") + group, name
        elif key.startswith("attention.indexer."):
            if "norm" not in key:
                yield ("draft-" if draft else "") + "index", name
        elif not draft and pattern[int(i)] == "M":
            if key == "attention.wo.weight":
                yield "recurrent-output", name
            elif key in ("attention.w_beta.weight", "attention.w_decay.weight"):
                yield "recurrent-control", name


def account(reader, name):
    w = reader.read(name)
    if w.dtype != torch.bfloat16 or w.ndim != 2 or w.shape[1] % 128:
        raise ValueError(f"unsupported weight {name} {w.shape} {w.dtype}")
    scale = name.removesuffix(".weight") + ".qscale_weight"
    amounts = Counter(matrices=1)
    if scale in reader.files:
        scales = reader.read(scale)
        codes = encode(w, scales)
        w = expand(codes, scales)
        if not torch.isfinite(w).all():
            raise ValueError("nonfinite projection")
        amounts["codes_and_scales"] = codes.nbytes + scales.nbytes
        table = scales.view(torch.int32)
        if not (table & 0x7FFFFF).any() and not (table >> 23 == 0).any():
            restored = (table >> 23).to(torch.uint8).to(torch.int32) << 23
            if not torch.equal(restored, table):
                raise ValueError("scale mismatch")
            amounts["codes_and_exponents"] = codes.nbytes + scales.numel()
    router = name.endswith(".gate.weight")
    if router and not torch.equal(
        w.float().bfloat16().view(torch.int16), w.view(torch.int16)
    ):
        raise ValueError("gate conversion")
    amounts["current"] = w.nbytes * (2 if router else 1)
    amounts["bf16"] = w.nbytes
    for strip in w.split(1024):
        raw = strip.contiguous().view(torch.uint16).numpy().reshape(-1)
        try:
            planes = packed_strip(raw)
        except ValueError as error:
            if "no shared range" not in str(error):
                raise
            amounts["ineligible_strips"] += 1
            amounts["lookup"] = amounts["lookup"] + raw.nbytes
            continue
        if not np.array_equal(raw, decode(*planes)):
            raise ValueError("failed BF16 reconstruction")
        amounts["lookup"] += sum(p.nbytes for p in planes)
        amounts["checked_words"] += raw.size
    return amounts


def experts(reader):
    totals = Counter()
    for name, shard in reader.files.items():
        if ".experts." in name:
            view = reader.shards[shard].get_slice(name)
            if view.get_dtype() != "U8":
                raise ValueError("unexpected expert layout")
            key = "target" if name.startswith("layers.") else "draft"
            totals[key] += math.prod(view.get_shape())
            if ".experts.0." in name:
                totals[key + "_active"] += (
                    math.prod(view.get_shape())
                    * reader.config["moe"]["num_experts_per_tok"]
                )
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    groups = defaultdict(Counter)
    with Release(args.root) as reader:
        packed = experts(reader)
        for key, name in candidates(reader):
            groups[key].update(account(reader, name))
    for k, row in sorted(groups.items()):
        print(k, dict(row), flush=True)
    with args.out.open("x") as f:
        json.dump({"groups": groups, "experts": packed}, f, indent=2, sort_keys=True)
    print("PASS inventory", flush=True)


if __name__ == "__main__":
    main()
