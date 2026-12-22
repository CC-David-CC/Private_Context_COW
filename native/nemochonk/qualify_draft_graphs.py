"""Isolated follow-up. Capture fixed-shape draft projections around live attention."""

import argparse
import os
import tempfile
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from nano_draft_graphs import build_replays, captured
from qualify_draft_fp8 import capture_controls, compare, components, orders, save
from qualify_long_lookup import suffix
from qualify_pcc_resume import open_model
from qualify_reconstruction import prompt
from qualify_roofline import PANEL, check, guard


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(os.getenv("PCC_NANO_DRAFT_SCALES"), "FP8 scales required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    period = prompt(tok, PANEL[-1])[100:2400]
    question = prompt(tok, PANEL[4])
    with tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as scratch:
        with capture_controls(build_replays):
            api = open_model(
                args.root,
                "strata-humming",
                scratch,
                capacity=400000,
                draft=True,
                serving=True,
            )
        try:
            model, draft = api.backend.model, api.backend.draft
            profile = api.profile["execution_profile_id"]
            print("loaded", profile, guard(), flush=True)
            arms, size = components(draft)
            dense, dcheck = captured(arms["dense"])
            compact, ccheck = captured(arms["both"])
            choices = {
                "dense": arms["dense"],
                "compact": arms["both"],
                "dense_graph": dense,
                "compact_graph": compact,
            }
            s = Session(model, draft, profile)
            samples = []
            for stop in (2046, 4096, 32768, 50000, 131072):
                ids = suffix(period, question, stop - model.position)
                for i in range(0, len(ids), 8192):
                    s.feed(ids[i : i + 8192], defer=True)
                    guard()
                s.publish()
                before = dcheck.calls, ccheck.calls
                row = compare(s, stop, choices)
                count = (len(orders()) + 1) * row["proposals"]
                check(
                    dcheck.calls - before[0] == ccheck.calls - before[1] == count,
                    "graph usage",
                )
                samples.append(row)
            save(
                args.out,
                {
                    "profile": profile,
                    "bytes": size,
                    "orders": orders(tuple(choices)),
                    "samples": samples,
                },
            )
            print("PASS draft graphs", flush=True)
        finally:
            api.backend.close()


if __name__ == "__main__":
    main()
