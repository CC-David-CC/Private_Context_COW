"""Isolated follow-up. Capture fixed-shape draft projections around live attention."""

import argparse
import os
import tempfile
from copy import copy
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from nano_speed import capture
from qualify_draft_fp8 import capture_controls, compare, components, orders, save
from qualify_long_lookup import suffix
from qualify_pcc_resume import open_model
from qualify_reconstruction import prompt
from qualify_roofline import PANEL, check, guard

NAMES = ("attention.wk", "attention.wv", "attention.indexer.wk", "attention.wq")


class Replays:
    """Only the accelerated single-row draft owns this input buffer."""

    def __init__(self, source, x):
        self.dense = source.linear
        self.x = x
        self.before, self.input_projections = capture(
            lambda: {k: self.dense(self.x, k) for k in NAMES}
        )
        self.scratch = x.new_zeros(4, 4096)
        self.after, self.output = capture(
            lambda: self.dense(self.scratch, "attention.wo")
        )
        self.calls = 0

    def __call__(self, x, name):
        if name in self.input_projections:
            check(x is self.x, "graph input changed")
            return self.input_projections[name]
        if name == "attention.wo":
            check(
                x.shape == self.scratch.shape and x.dtype == self.scratch.dtype,
                "graph output shape",
            )
            self.scratch.copy_(x)
            self.after.replay()
            self.calls += 1
            return self.output
        return self.dense(x, name)


def build_replays(source, graph):
    graph.project = Replays(source, graph.parts[2])


class Around:
    def __init__(self, original, graph):
        self.original = original
        self.driver = copy(original)
        self.driver.block = copy(original.block)
        self.projections = graph.project
        self.driver.block.linear = self.projections

    def sparse(self, x, runtime, *, cache_only=False):
        if cache_only or x is not self.projections.x or runtime.active != 1:
            return self.original.sparse(x, runtime, cache_only=cache_only)
        self.projections.before.replay()
        return self.driver.sparse(x, runtime)


def captured(pair):
    original, graph = pair
    layer = copy(original)
    wrapper = Around(layer.sparse.__self__, graph)
    layer.sparse = wrapper.sparse
    return (layer, graph), wrapper.projections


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
