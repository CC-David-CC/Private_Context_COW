"""Offline experiments. Every candidate is subject to the unmodified exact target."""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session, verify_window
from nano_head import RowInt8
from nano_speed import DraftGraphs
from qualify_reconstruction import prompt, stamp
from qualify_roofline import PANEL, check, guard, state


class Suffixes:
    """Retain two different continuations per trigram, scoped to one request."""

    def __init__(self, ids):
        self.index = defaultdict(list)
        self.recent = []
        self.extend(ids)

    def extend(self, ids):
        for token in ids:
            self.recent.append(token)
            if len(self.recent) == 6:
                key = tuple(self.recent[:3])
                value = tuple(self.recent[3:])
                rows = self.index[key]
                if value in rows:
                    rows.remove(value)
                rows.insert(0, value)
                del rows[2:]
                self.recent.pop(0)

    def propose(self, first, limit):
        key = (*self.recent[-2:], first)
        return [
            (first, *tail[: limit - 1])
            for tail in self.index.get(key, ())
            if 2 not in tail
        ]


def verify_path(s, trial):
    # No draft proposals have run since the committed frontier. Fill only the
    # accepted draft KV rows using their actual target predecessors.
    prior = s.model.hidden[-1:]
    keep, predictions, frontier = verify_window(s.model, s.draft.slots, list(trial))
    accepted = list(trial[:keep])
    hidden = torch.cat([prior, s.model.hidden[: keep - 1]])
    s.draft.predict(accepted, hidden, cache_only=True)
    s._pending.extend(accepted)
    s._frontier = frontier
    check(s.draft.position == s.model.position - 1, "draft shift")
    return accepted, predictions[keep - 1]


def branches(s, index, limit, stats):
    """Serial verification. A sibling can continue at the first rejected row."""
    check(
        s.constraint is None and s.visual is None and s.draft is not None, "text only"
    )
    check(1 <= limit <= s.model.capacity - s.model.position, "limit")
    try:
        if limit >= 3:
            first = s.logits.argmax().item()
            paths = index.propose(first, min(limit, 4)) if first != 2 else []
            if paths:
                stats["matched"] += 1
                stats["two_options"] += int(len(paths) > 1)
                emitted, next_token = verify_path(s, paths[0])
                stats["first_kept"] += len(emitted)
                if len(paths) > 1:
                    sibling = paths[1]
                    k = len(emitted)
                    # The target already supplied next_token. Replay a sibling
                    # only when it also proposes at least one further token.
                    if (
                        k + 1 < len(sibling)
                        and sibling[:k] == tuple(emitted)
                        and sibling[k] == next_token
                    ):
                        more, _ = verify_path(s, sibling[k:])
                        stats["sibling_runs"] += 1
                        stats["extra_sibling_hits"] += len(more) - 1
                        emitted.extend(more)
                return emitted
        return s.generate(limit, one_window=True, defer=True)
    except Exception:
        s.abort()
        raise


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("pcc_reference", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    check(
        os.getenv("PCC_NANO_MATH") == "exact"
        and "PCC_NANO_DRAFT_HEAD" not in os.environ,
        "start this comparison with the ordinary exact draft",
    )
    evidence = json.loads((args.reference / "evidence.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    panel = [prompt(tok, text) for text in PANEL]
    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[2] / "experimental/branching_context/src"),
    )
    from pcc_backend import open_model

    with tempfile.TemporaryDirectory() as directory:
        api = open_model(
            args.root,
            "strata-humming",
            directory,
            capacity=400000,
            draft=True,
            serving=True,
        )
        try:
            profile = api.profile["execution_profile_id"]
            print("profile", profile, flush=True)
            model, draft = api.backend.model, api.backend.draft
            from qualify_pcc_math import replay_pcc

            result = replay_pcc(api, panel[0], evidence["tokens-0"][:16])
            check(
                result == json.loads(args.pcc_reference.read_text()),
                "PCC reference mismatch",
            )
            print("PCC matched original split and whole schedules", flush=True)
        finally:
            api.backend.close()
    # Use the same allocations offline, with no active PCC workspace lease.
    control = draft.accelerator
    # Bind a compressed head only while capturing the additional proposal
    # graph. The target never runs with that head. Retain its storage.
    int8 = RowInt8(model.out, logits=True)
    model.fast_head = int8
    try:
        cheaper = DraftGraphs(draft)
    finally:
        model.fast_head = None
    print("ready", guard(), flush=True)
    records = []
    arms = ["control", "draft8", "branches"]
    for rep in range(6):
        for i, ids in enumerate(panel):
            offset = (i + rep) % len(arms)
            order = arms[offset:] + arms[:offset]
            for arm in order if rep % 2 == 0 else reversed(order):
                draft.accelerator = cheaper if arm == "draft8" else control
                s = Session(model, draft, profile)
                s.feed(ids, defer=True)
                output = []
                stats = Counter()
                t = stamp()
                index = Suffixes(ids) if arm == "branches" else None
                while len(output) < 192:
                    if index:
                        accepted = branches(s, index, 192 - len(output), stats)
                        index.extend(accepted)
                    else:
                        accepted = s.generate(
                            192 - len(output), one_window=True, defer=True
                        )
                    check(accepted and accepted[-1] != 2, "early termination")
                    output.extend(accepted)
                    stats["windows"] += 1
                elapsed = stamp() - t
                check(
                    [output, state(s)] == evidence[f"panel-mtp-{i}"],
                    f"reference mismatch {i} {arm}",
                )
                if rep:
                    records.append(
                        {
                            "rep": rep,
                            "prompt": i,
                            "arm": arm,
                            "decode": elapsed,
                            "n": len(output),
                            "free": guard(),
                            "stats": dict(stats),
                        }
                    )
        print("trial", rep, flush=True)
    with args.out.open("x") as f:
        json.dump(records, f, indent=2)
    print("PASS", len(records), flush=True)


if __name__ == "__main__":
    main()
