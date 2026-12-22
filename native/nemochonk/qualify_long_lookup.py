"""Paired graph ablation on one qualified, private long-context workspace."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from statistics import median

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session, verify_window
from mtp import Draft
from nano import Nano
from nano_lookup_long import TextGraph
from profile_nano import execution_id, install_draft
from qualify_reconstruction import predict, prompt, stamp
from qualify_roofline import PANEL, check, guard

LIMIT = 32
STOPS = (2046, 4096, 32768, 131072, 262144, 400000 - LIMIT)
ARMS = ("dense", "lookup")
MODES = ("target", "mtp")
REPEATS = 4


@contextmanager
def arm(model, name):
    """Use the captured dense reference with the same draft, cache and short graphs."""
    prior = model.decoder, model.verifier, model.verifiers
    check(
        name in ARMS
        and all(
            isinstance(g, TextGraph) for g in (prior[0], prior[1], *prior[2].values())
        ),
        "graph bank",
    )
    try:
        if name == "dense":
            model.decoder, model.verifier = prior[0].dense, prior[1].dense
            model.verifiers = {k: g.dense for k, g in prior[2].items()}
        yield
    finally:
        model.decoder, model.verifier, model.verifiers = prior


def suffix(period, question, length):
    size = length - len(question)
    if size < 0 or not period:
        raise ValueError("prefix too small or empty period")
    return (period * (size // len(period) + 1))[:size] + question


def live(session, logits, include_draft):
    model = session.model
    result = {"output": logits, "hidden": model.hidden[-1:]}
    for name, t, rows in session.components(model.position):
        if not include_draft and name.startswith("draft/"):
            continue
        result[name] = t if rows is None else t[:rows]
    return result


def snapshot(values):
    return {name: t.clone() for name, t in values.items()}


def same(reference, actual):
    check(reference.keys() == actual.keys(), "component names")
    for key, a in actual.items():
        b = reference[key]
        check(
            a.shape == b.shape
            and a.dtype == b.dtype
            and torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            ),
            f"state difference {key}",
        )


def boundary_test(s, *, scope=arm, reference_arm="dense"):
    """Force four acceptance lengths, comparing rollback to serial execution."""
    tokens = []
    logits = s.logits
    for _ in range(4):
        token = logits.argmax().item()
        check(token != 2, "need four nonterminal positions")
        tokens.append(token)
        logits = s.model.forward([token])[-1]
    for keep in range(1, 5):
        s.abort()
        with scope(s.model, reference_arm):
            for token in tokens[:keep]:
                reference = s.model.forward([token])[-1]
            expected = snapshot(live(s, reference, False))
        s.abort()
        trial = list(tokens)
        if keep < 4:
            trial[keep] = (trial[keep] + 1) % len(s.model.embed)
        accepted, _, scores = verify_window(s.model, s.draft.slots, trial)
        check(accepted == keep, "acceptance count")
        same(expected, live(s, scores, False))
        del expected
    s.abort()


def serial(model, first, count):
    logits = first
    ids = []
    for _ in range(count):
        token = logits.argmax().item()
        ids.append(token)
        logits = model.forward([token])[-1]
        if token == 2:
            break
    return ids, len(ids), logits


def measure(s, stop, mode, *, scope=arm, arms=ARMS):
    baseline = None
    timings = {k: [] for k in arms}
    free = guard()
    for rep in range(REPEATS + 1):
        for key in arms if rep % 2 == 0 else arms[::-1]:
            s.abort()
            with scope(s.model, key):
                check(
                    s.model.position == stop and s.draft.position == stop - 1,
                    "restore position",
                )
                first = s.logits
                t = stamp()
                if mode == "target":
                    tokens, calls, scores = serial(s.model, first, LIMIT)
                else:
                    tokens, calls = predict(s, LIMIT)
                elapsed = stamp() - t
                if mode == "mtp":
                    scores = s.logits
                    check(s.draft.position == s.model.position - 1, "draft alignment")
                check(
                    s.model.position == stop + len(tokens) and tokens,
                    "target alignment",
                )
                actual = live(s, scores, mode == "mtp")
                if baseline is None:
                    baseline = tokens, calls, snapshot(actual)
                check((tokens, calls) == baseline[:2], "generated tokens or windows")
                same(baseline[2], actual)
                free = min(free, guard())
                if rep:
                    timings[key].append(elapsed)
    s.abort()
    return baseline[0], {
        "mode": mode,
        "prefix": stop,
        "tokens": len(tokens),
        "windows": calls,
        "seconds": timings,
        "min_free_bytes": free,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    check(os.environ.get("PCC_NANO_OUTPUT_LAYOUT") == "lookup12-long", "long profile")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(a.root / "tekken.json"))
    period = prompt(tok, PANEL[-1])[100:2400]
    question = prompt(tok, PANEL[4])
    profile = execution_id(a.root, "strata-humming", 400000)
    model = Nano(a.root, "strata-humming", 400000)
    draft = Draft(model, a.root)
    install_draft(draft)
    s = Session(model, draft, profile)
    results = []
    print("loaded", profile, guard(), flush=True)
    for stop in STOPS:
        ids = suffix(period, question, stop - model.position)
        for i in range(0, len(ids), 8192):
            s.feed(ids[i : i + 8192], defer=True)
            guard()
        s.publish()
        boundary_test(s)
        expected = None
        for mode in MODES:
            tokens, row = measure(s, stop, mode)
            if expected is not None:
                check(tokens == expected, "draft changed answer")
            expected = tokens
            results.append(row)
            print(
                stop,
                mode,
                row["tokens"],
                row["windows"],
                *[
                    round(median(len(tokens) / dt for dt in row["seconds"][key]), 3)
                    for key in ARMS
                ],
                flush=True,
            )
    with a.out.open("x") as f:
        json.dump(
            {"profile": profile, "rollbacks_per_prefix": 4, "samples": results},
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS paired", flush=True)


if __name__ == "__main__":
    main()
