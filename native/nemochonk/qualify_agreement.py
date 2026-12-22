"""Compare a fixed Nano reference and candidates on identical greedy prefixes."""

import argparse
import json
import os
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from mtp import Draft
from nano import Nano
from nano_device import Session
from nano_qualification import MODES, passes
from profile_nano import execution_id, identities
from qualify_reconstruction import prompt
from qualify_roofline import check, guard, tensor_digest

QUESTIONS = (
    "Explain how bicycles balance",
    "Teach long division using 875 and 25",
    "Write a recipe for lentil soup",
    "Compare deciduous trees and conifers",
    "Explain tides to a sailing student",
    "List 20 facts about the Moon",
    "Write a Python word counter",
    "Implement a JavaScript calendar",
    "Design a SQL query for overdue library books",
    "Debug a binary search off by one",
    "Write a Rust iterator over pairs",
    "Explain stable sorting with examples",
    "Describe a village market in French",
    "Write a museum tour in Spanish",
    "Tell a children's story about a train",
    "Draft a community cleanup invitation",
    "Describe a rainy morning in Italian",
    "Tell a story about a concert in German",
    "Make a table of powers of two",
    "Trace the first 15 Fibonacci terms",
    "Compute the distance traveled at 43 km/h for 125 minutes",
    "List prime numbers below 200",
    "Explain decimal subtraction with examples",
    "List all pairs of digits summing to nine",
    "Generate JSON records for 20 fictional cities",
    "Write a CSV about fictional library loans",
    "Describe a weather lookup tool with a JSON schema",
    "Plan a three-day trip by rail",
    "Create an XML catalog of stationery",
    "Format a timetable as Markdown",
    "Explain graph traversal",
    "Discuss common musical time signatures",
    "Describe the lifecycle of a butterfly",
    "Design a paper airplane",
    "Explain the seasons using diagrams in text",
    "Describe how to play chess",
)


def exercise(model, profile, ids, reference):
    session = Session(model, None, profile)
    session.feed(ids, defer=True)
    choices, rows = [], []
    target = reference["ids"] if reference else None
    for i in range(160):
        logits = session.logits
        rows.append(logits)
        choices.append(logits.argmax().item())
        consumed = target[i] if reference else choices[-1]
        if consumed == 2:
            break
        session.feed([consumed], defer=True)
    scores = torch.stack(rows)
    check(torch.isfinite(scores).all(), "nonfinite reference or prediction")
    result = {
        "prefix": tensor_digest(torch.tensor(ids)),
        "ids": choices,
        "digest": tensor_digest(scores),
    }
    if reference:
        check(result["prefix"] == reference["prefix"], "prompt mismatch")
        check(len(choices) == len(target), "incomplete prompt")
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--state-reference", type=Path)
    p.add_argument("--long", action="store_true")
    p.add_argument(
        "--capacity", type=int, choices=(400000, 800000, 1048576), default=400000
    )
    args = p.parse_args()
    mode = os.environ.get("PCC_NANO_MATH")
    check(
        (mode is None and args.reference is None)
        or (mode in MODES and args.reference is not None),
        "invalid comparison",
    )
    args.out.mkdir(mode=0o700)
    ref = json.loads(args.reference.read_text()) if args.reference else None
    if ref is not None:
        check(
            ref.get("capacity", 400000) == args.capacity, "different reference capacity"
        )
        check(args.state_reference is not None, "provide original restore evidence")
        check(
            ref["mode"] is None and len(ref["rows"]) == len(QUESTIONS), "wrong baseline"
        )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    if mode:
        profile = identities(
            args.root, "strata-humming", args.capacity, qualifying=True
        )[1]
    else:
        profile = execution_id(args.root, "strata-humming", args.capacity)
    model = Nano(args.root, "strata-humming", args.capacity)
    draft = Draft(model, args.root)
    if "PCC_NANO_DRAFT_HEAD" in os.environ:
        from profile_nano import install_draft

        install_draft(draft)
    print("loaded", profile, guard(), flush=True)
    rows, counts = [], []
    for i, question in enumerate(QUESTIONS):
        ids = prompt(tok, question + ". Include examples and at least 300 words.")
        original = ref["rows"][i] if ref else None
        result = exercise(model, profile, ids, original)
        rows.append(result)
        if ref:
            hits = sum(
                a == b for a, b in zip(result["ids"], original["ids"], strict=True)
            )
            counts.append([hits, len(original["ids"])])
            if mode == "exact":
                check(result == original, f"exact logits differ on prompt {i}")
        if getattr(draft, "pipeline", None) is not None:
            from qualify_reconstruction import predict

            streamed = Session(model, draft, profile)
            streamed.feed(ids, defer=True)
            tokens, _ = predict(streamed, len(result["ids"]))
            check(tokens == result["ids"], f"device stream differs on prompt {i}")
        print("prompt", i, len(result["ids"]), counts[-1:] or "", guard(), flush=True)
    report = {
        "mode": mode,
        "profile": profile,
        "rows": rows,
        "counts": counts,
        "baseline": ref["profile"] if ref else None,
    }
    if args.capacity != 400000:
        report["capacity"] = args.capacity
    (args.out / "agreement.json").write_text(json.dumps(report))
    if ref:
        hits, count = map(sum, zip(*counts, strict=True))
        print("agreement", hits, count, 100 * hits / count)
        check(passes(mode, hits, count), "below minimum agreement")
        if mode == "exact":
            check(
                args.state_reference is not None,
                "exact needs installed state reference",
            )
        # The proposal policy is allowed to change. Each mode must still
        # preserve its own greedy token sequence in assisted generation.
        from qualify_roofline import (
            PANEL,
            PROMPTS,
            check_boundaries,
            extras,
            forced,
            long_context,
            replay,
            run_panel,
            state,
        )

        expected = {}
        if args.state_reference:
            expected = json.loads((args.state_reference / "evidence.json").read_text())
        batch = [prompt(tok, text) for text in PROMPTS]
        answers = {}

        def observe(label, value):
            if mode == "exact":
                check(expected.get(label) == value, "state mismatch " + label)
            if label.startswith("tokens-"):
                check(answers.setdefault(label, value) == value, "draft changed answer")

        check(all(list(check_boundaries(model, draft, batch[0]))), "rollback mismatch")
        if getattr(draft, "pipeline", None) is not None:
            from types import SimpleNamespace

            def device_verify(trial):
                gpu_ids = torch.tensor(trial, device=model.embed.device)
                accepted, pending, _ = draft.pipeline.verify(model, draft, gpu_ids)
                check(accepted == trial[: len(accepted)], "device rollback IDs")
                return len(accepted), pending

            driver = SimpleNamespace(verify=device_verify)
            print("checking device rollback boundaries", flush=True)
            check(
                all(list(check_boundaries(model, driver, batch[0]))), "device rollback"
            )
        replay(
            model,
            draft,
            profile,
            batch[0],
            args.state_reference or args.out,
            not args.state_reference,
        )
        s = Session(model, draft, profile)
        s.feed(batch[0])
        sequence = s.generate(25, defer=True)
        snapshot = state(s)
        s.abort()
        check(s.generate(25, defer=True) == sequence and snapshot == state(s), "abort")
        observe("interruption", snapshot)
        if getattr(draft, "pipeline", None) is not None:
            s.abort()
            check(
                predict(s, 25)[0] == sequence and state(s) == snapshot,
                "device stream changed final state",
            )
            s.abort()
            check(
                predict(s, 25)[0] == sequence and state(s) == snapshot,
                "device stream cancellation replay",
            )
            print("device replay and 36 streamed prompts passed", flush=True)
        extras(model, draft, profile, tok, args.root, args.out, observe)
        if mode == "exact":
            for i, ids in enumerate(batch):
                observe(
                    f"logits-{i}", tensor_digest(forced(model, profile, ids, 48, None))
                )
            model.reset()
            model.trace = {}
            model.forward(batch[0][:4])
            check(
                len(model.trace) == sum(k.startswith("route-") for k in expected),
                "incomplete route coverage",
            )
            for layer, (indices, weights) in model.trace.items():
                observe(
                    f"route-{layer}", [tensor_digest(indices), tensor_digest(weights)]
                )
            model.trace = None
        panel = [prompt(tok, text) for text in PANEL]
        timings = run_panel(model, draft, profile, panel, observe, 5)
        (args.out / "timing.json").write_text(json.dumps(timings))
        captured = getattr(draft.accelerator, "project", None)
        if "PCC_NANO_DRAFT_GRAPH" in os.environ:
            check(captured is not None and captured.calls > 0, "no draft graph replays")
            print("draft graph calls", captured.calls, flush=True)
        if args.long:
            if getattr(draft, "pipeline", None) is not None:
                from qualify_device import transfer

                transfer(model, draft, profile, tok, args.out / "transfer.json")
            prior = captured.calls if captured else 0
            pipeline = getattr(draft, "pipeline", None)
            before = pipeline.windows if pipeline else 0
            long_context(model, draft, profile, panel[-1], observe)
            if "PCC_NANO_DEVICE_WINDOW" in os.environ:
                check(
                    before > 0 and pipeline.windows > before and pipeline.repairs > 0,
                    "device path not exercised",
                )
                print(
                    "device windows",
                    before,
                    pipeline.windows - before,
                    "repairs",
                    pipeline.repairs,
                    flush=True,
                )
            if captured:
                check(captured.calls > prior, "missing long draft replays")
                print("additional long draft calls", captured.calls - prior, flush=True)
    print("PASS", mode, flush=True)


if __name__ == "__main__":
    main()
