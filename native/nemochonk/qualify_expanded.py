"""Compare key reuse to the original long lookup graphs in the same process."""

import argparse
import json
import os
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from statistics import median

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from mtp import Draft
from nano import Nano
from nano_index import START, Canonical
from profile_nano import execution_id, install_draft
from qualify_long_lookup import MODES, STOPS, boundary_test, measure, suffix
from qualify_reconstruction import prompt
from qualify_roofline import PANEL, check, guard

ARMS = ("original", "expanded")


def ordinary(block):
    plain = copy(block)
    plain.ops = block.ops.ops
    return plain


class Compare:
    """Restore original unwrapped sparse drivers for the timed control."""

    def __init__(self, draft):
        self.draft = draft
        model = draft.target
        self.caches = model.cache, draft.cache
        check(all(isinstance(c, Canonical) for c in self.caches), "missing index bank")
        self.ranks = [rank for c in self.caches for rank in c.ranks.values()]
        self.graphs = [
            g.packed for g in [model.decoder, model.verifier, *model.verifiers.values()]
        ]
        self.original = [
            [ordinary(item.block) for item in g.sparse] for g in self.graphs
        ]
        self.plain = ordinary(draft.block.sparse.__self__.block)

    @contextmanager
    def __call__(self, model, name):
        check(model is self.draft.target and name in ARMS, "unexpected index arm")
        if name == "expanded":
            yield
            return
        prior = [g.sparse for g in self.graphs]
        block = self.draft.block
        try:
            for rank in self.ranks:
                rank.truncate(0)
            for g, plain in zip(self.graphs, self.original, strict=True):
                g.sparse = plain
            self.draft.block = self.plain
            model.cache, self.draft.cache = (c._storage for c in self.caches)
            yield
        finally:
            model.cache, self.draft.cache = self.caches
            self.draft.block = block
            for g, wrapped in zip(self.graphs, prior, strict=True):
                g.sparse = wrapped

    def counters(self):
        return [(r.calls, r.refilled) for r in self.ranks]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    check(os.environ.get("PCC_NANO_OUTPUT_LAYOUT") == "lookup12-index", "index profile")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    period = prompt(tok, PANEL[-1])[100:2400]
    question = prompt(tok, PANEL[4])
    profile = execution_id(args.root, "strata-humming", 400000)
    model = Nano(args.root, "strata-humming", 400000)
    draft = Draft(model, args.root)
    install_draft(draft)
    trial = Compare(draft)
    s = Session(model, draft, profile)
    rows = []
    memory = sum(r.keys.nbytes for r in trial.ranks)
    print("loaded", profile, memory, guard(), flush=True)
    for stop in STOPS:
        ids = suffix(period, question, stop - model.position)
        for i in range(0, len(ids), 8192):
            s.feed(ids[i : i + 8192], defer=True)
            guard()
        s.publish()
        boundary_test(s, scope=trial, reference_arm="original")
        expected = None
        for mode in MODES:
            before = trial.counters()
            tokens, row = measure(s, stop, mode, scope=trial, arms=ARMS)
            if expected is not None:
                check(expected == tokens, "changed answer")
            expected = tokens
            row["calls"] = []
            row["rows_unpacked"] = []
            for i, ((old, prev), (now, total)) in enumerate(
                zip(before, trial.counters(), strict=True)
            ):
                calls = now - old
                loaded = total - prev
                active = stop >= START and (i < 8 or mode == "mtp")
                if active:
                    check(
                        calls > 5 and 5 * (stop - 1) <= loaded <= 5 * (stop + 256),
                        "index refresh work",
                    )
                else:
                    check(calls == loaded == 0, "unexpected expanded reads")
                row["calls"].append(calls)
                row["rows_unpacked"].append(loaded)
            rows.append(row)
            print(
                stop,
                mode,
                row["tokens"],
                row["windows"],
                *[
                    round(median(len(tokens) / dt for dt in row["seconds"][k]), 3)
                    for k in ARMS
                ],
                row["calls"][0],
                row["calls"][-1],
                flush=True,
            )
    with args.out.open("x") as f:
        json.dump(
            {
                "profile": profile,
                "bytes": memory,
                "rollbacks_per_prefix": 4,
                "samples": rows,
            },
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS index comparisons", flush=True)


if __name__ == "__main__":
    main()
