"""Compare image-conditioned greedy tokens and complete target logits with MTP."""

import argparse
import json
from pathlib import Path

import torch

from continuation import Session
from mtp import Draft
from nano import Nano
from nano_vision import VisualPrefix
from profile_nano import execution_id


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prompts", type=Path, nargs="+")
    p.add_argument("--limit", type=int, default=128)
    p.add_argument(
        "--split-last",
        action="store_true",
        help="consume the final prompt token separately as in the PCC client",
    )
    args = p.parse_args()

    def feed(session, ids):
        if args.split_last:
            session.feed(ids[:-1])
            return session.feed(ids[-1:])
        return session.feed(ids)

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    profile = execution_id(args.root, "strata", 32768)
    model = Nano(args.root, "strata")
    draft = Draft(model, args.root)
    for path in args.prompts:
        model.visual = VisualPrefix.load(args.root, path, model.capacity)
        ids = model.visual.ids
        baseline = Session(model, None, profile)
        feed(baseline, ids)
        expected = baseline.generate(args.limit)
        logits = baseline.logits
        speculative = Session(model, draft, profile)
        parent = feed(speculative, ids)
        tokens = speculative.generate(args.limit)
        if tokens != expected or not torch.equal(logits, speculative.logits):
            raise AssertionError("vision target and MTP diverged")
        child = speculative.current.identity
        speculative.restore(parent, ids)
        speculative.feed([7, 11, 23])
        speculative.restore(parent, ids)
        if (
            speculative.generate(args.limit) != tokens
            or speculative.current.identity != child
        ):
            raise AssertionError("visual branch changed after restore")
        print(
            json.dumps(
                {
                    "prompt": path.name,
                    "input": len(ids),
                    "features": len(model.visual.positions),
                    "child": child.hex(),
                    "tokens": tokens,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
