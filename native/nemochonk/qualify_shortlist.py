"""Isolated Exact verification with less draft output traffic, text only."""

import argparse
import json
import os
from collections import Counter
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from mtp import Draft
from nano import Nano
from nano_draft8 import install
from nano_shortlist import prefix
from nano_speed import DraftGraphs
from profile_nano import execution_id
from qualify_proposals import Suffixes, branches
from qualify_reconstruction import prompt, stamp
from qualify_roofline import PANEL, check, guard, state

ARMS = {
    "full": (262144, False),
    "half": (131072, False),
    "quarter": (65536, False),
    "eighth": (32768, False),
    "full_history": (262144, True),
    "quarter_history": (65536, True),
}


def measure(s, ids, history):
    output = []
    stats = Counter()
    start = stamp()
    index = Suffixes(ids) if history else None
    while len(output) < 192:
        limit = 192 - len(output)
        before = stats["matched"]
        if index:
            accepted = branches(s, index, limit, stats)
            index.extend(accepted)
        else:
            accepted = s.generate(limit, one_window=True, defer=True)
        check(accepted and accepted[-1] != 2, "early termination")
        if stats["matched"] == before:
            stats["draft_proposals"] += s.last_target_rows - 1
            stats["draft_kept"] += len(accepted) - 1
        stats["windows"] += 1
        output.extend(accepted)
    return output, stamp() - start, dict(stats)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check(
        os.getenv("PCC_NANO_MATH") == "exact"
        and os.getenv("PCC_NANO_DRAFT_HEAD") == "int8",
        "use qualified D8",
    )
    evidence = json.loads((a.reference / "evidence.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(a.root / "tekken.json"))
    panel = [prompt(tok, text) for text in PANEL]
    profile = execution_id(a.root, "strata-humming", 400000)
    model = Nano(a.root, "strata-humming", 400000)
    draft = Draft(model, a.root)
    install(draft)
    check(model.fast_head is None, "target head must stay exact")
    graphs = {262144: draft.accelerator}
    for width, _ in ARMS.values():
        if width in graphs:
            continue
        guard()
        view = copy(draft)
        view.target = SimpleNamespace(
            embed=model.embed, fast_head=prefix(draft.proposal_head, width)
        )
        graphs[width] = DraftGraphs(view)
    print("ready", guard(), flush=True)
    arms = list(ARMS)
    records = []
    for rep in range(6):
        for i, ids in enumerate(panel):
            offset = (rep + i) % len(arms)
            order = arms[offset:] + arms[:offset]
            for arm in order if rep % 2 == 0 else reversed(order):
                width, history = ARMS[arm]
                draft.accelerator = graphs[width]
                s = Session(model, draft, profile)
                s.feed(ids, defer=True)
                output, elapsed, stats = measure(s, ids, history)
                check(
                    [output, state(s)] == evidence[f"panel-mtp-{i}"],
                    f"state mismatch {i} {arm}",
                )
                if rep:
                    records.append(
                        {
                            "rep": rep,
                            "prompt": i,
                            "arm": arm,
                            "n": len(output),
                            "decode": elapsed,
                            "free": guard(),
                            "stats": stats,
                        }
                    )
        print("trial", rep, flush=True)
    with a.out.open("x") as f:
        json.dump(records, f, indent=2)
    print("PASS", len(records))


if __name__ == "__main__":
    main()
