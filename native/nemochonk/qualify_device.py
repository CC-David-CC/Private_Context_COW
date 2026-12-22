"""Interleaved exact text comparison with the ordinary single-window loop."""

import argparse
import json
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from mtp import Draft
from nano import Nano
from nano_device import Pipeline, Session
from profile_nano import identities, install_draft
from qualify_draft_fp8 import orders
from qualify_reconstruction import predict, prompt, stamp
from qualify_roofline import PANEL, check, guard, state


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--depth", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--split", action="store_true")
    p.add_argument("--attention", action="store_true")
    args = p.parse_args()
    if args.attention and args.depth:
        p.error("--attention is a separate comparison")
    if args.split and (not args.depth or args.strict):
        p.error("--split requires --depth without --strict")
    if args.strict and not args.depth:
        p.error("--strict requires --depth")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    profile = identities(args.root, "strata-humming", 400000, qualifying=True)[1]
    model = Nano(args.root, "strata-humming", 400000)
    draft = Draft(model, args.root)
    if args.attention:
        from qualify_attention_replay import Comparison

        comparison = Comparison(draft, install_draft)
    else:
        install_draft(draft)
    if args.depth or args.attention:
        pipe = draft.pipeline
    else:
        pipe = Pipeline(draft)
    print("loaded", profile, guard(), flush=True)
    bank = [prompt(tok, text) for text in PANEL]
    controls = {}
    samples = []
    treatments = ("current", "device", "reuse", "repair")
    if args.depth:
        treatments = ("repair", "0.10", "0.30", "0.55")
    if args.strict:
        treatments = ("0.55", "0.70", "0.85", "0.95")
    if args.split:
        treatments = ("0.55", "0.45/0.55", "0.55/0.40", "0.55/0.70")
    if args.attention:
        treatments = ("control", "short", "long", "both")
    schedule = orders(treatments)
    for rep in range(5):
        for i, ids in enumerate(bank):
            arms = schedule[(rep - 1 + i) % 4] if rep else schedule[0]
            for arm in arms:
                draft.pipeline = pipe if arm != "current" else None
                pipe.repair_graph = arm == "repair"
                pipe.reuse = arm != "device"
                if args.depth:
                    pipe.repair_graph = True
                    if arm == "repair":
                        pipe.cutoff = None
                    else:
                        bits = arm.split("/")
                        pipe.cutoff = (float(bits[0]), float(bits[-1]))
                if args.attention:
                    comparison.select(arm)
                    pipe.repair_graph = True
                    short, long = comparison.counts()
                before = pipe.windows
                s = Session(model, draft, profile)
                s.feed(ids, defer=True)
                start = stamp()
                answer, windows = predict(s, 192)
                elapsed = stamp() - start
                if args.attention:
                    a, b = comparison.counts()
                    check(
                        (a > short) == (len(ids) < 2048 and arm in ("short", "both")),
                        "short path",
                    )
                    check(
                        (b > long) == (len(ids) > 2048 and arm in ("long", "both")),
                        "long path",
                    )
                check(len(answer) == 192, "short benchmark")
                check((pipe.windows > before) == (arm != "current"), "path")
                result = (
                    answer,
                    None if args.depth else windows,
                    state(s) if not rep else None,
                )
                if not rep:
                    check(result == controls.setdefault(i, result), f"state {i} {arm}")
                check(result[:2] == controls[i][:2], "output")
                if rep:
                    samples.append(
                        {
                            "rep": rep,
                            "prompt": i,
                            "arm": arm,
                            "n": len(answer),
                            "windows": windows,
                            "seconds": elapsed,
                            "free": guard(),
                        }
                    )
        print(
            rep,
            {
                arm: round(
                    1152
                    / sum(
                        m["seconds"]
                        for m in samples
                        if m["rep"] == rep and m["arm"] == arm
                    ),
                    3,
                )
                for arm in arms
            }
            if rep
            else "warm",
            flush=True,
        )
    with args.out.open("x") as out:
        json.dump({"control_profile": profile, "samples": samples}, out, indent=2)
    print("PASS", pipe.windows, flush=True)


TRANSFER = (
    "Draft a two-day guide to visiting museums with preschoolers, with a rain plan.",
    "Write a small CSS grid layout for a photo gallery and explain its breakpoints.",
    "Describe in German how to care for a balcony herb garden through winter.",
    "List 40 examples of English verbs in past tense in a Markdown table.",
    "Give a step-by-step explanation of why snow looks white.",
    "Write a short story about a village that adopts a clock with no hands.",
)


def transfer(model, draft, profile, tok, out):
    """Once the cutoff is fixed, compare on prompts outside the tuning panel."""
    from continuation import Session as Original

    rows = []
    for i, text in enumerate(TRANSFER):
        ids = prompt(tok, text)
        control = None
        for rep in range(3):
            order = (Original, Session) if (i + rep) % 2 else (Session, Original)
            for cls in order:
                s = cls(model, draft, profile)
                s.feed(ids, defer=True)
                start = stamp()
                answer, windows = predict(s, 128)
                elapsed = stamp() - start
                if control is None:
                    control = answer, state(s)
                check(answer == control[0], "transfer token mismatch")
                if not rep:
                    check(state(s) == control[1], "transfer state mismatch")
                else:
                    rows.append(
                        {
                            "prompt": i,
                            "rep": rep,
                            "arm": "baseline" if cls is Original else "candidate",
                            "seconds": elapsed,
                            "windows": windows,
                            "n": len(answer),
                            "free": guard(),
                        }
                    )
    with out.open("x") as f:
        json.dump({"profile": profile, "samples": rows}, f, indent=2)
    print("transfer passed", flush=True)


if __name__ == "__main__":
    main()
