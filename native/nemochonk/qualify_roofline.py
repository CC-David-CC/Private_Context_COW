"""Exact, offline comparison. Keep checkpoints and comparison records private."""

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from mtp import Draft
from nano import Nano
from nano_device import Session
from profile_nano import execution_id, identities
from qualify_reconstruction import PROMPTS, forced, predict, prompt, replay, stamp
from test_mtp import check_boundaries

PANEL = [
    "Explain how a sailboat travels upwind in 250 words.",
    "Implement a priority queue in Python with tests and comments.",
    "List the squares of integers from 1 through 80 as a JSON array of pairs.",
    "Tell a funny story in French about two cats running a library.",
    "Continue this sequence through 80 with one entry per line. "
    + "".join(f"item {n} = blue\\n" for n in range(1, 21)),
    "Read this sequence: "
    + "red blue green orange yellow violet. " * 512
    + "Explain the pattern and write a counting algorithm.",
]


def check(ok, msg):
    if not ok:
        raise AssertionError(msg)


def tensor_digest(t):
    h = hashlib.sha256(str((tuple(t.shape), t.dtype)).encode())
    for chunk in t.split(4096):
        h.update(chunk.contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


def state(s):
    out = {
        key: tensor_digest(t if rows is None else t[:rows])
        for key, t, rows in s.components(s.model.position)
    }
    out["hidden"] = tensor_digest(s.model.hidden[-1:])
    check(torch.isfinite(s.logits).all(), "nonfinite logits")
    out["logits"] = tensor_digest(s.logits)
    return out


def guard():
    free, _ = torch.cuda.mem_get_info()
    if free < 8 * 2**30:
        raise MemoryError(f"VRAM reserve breached ({free} free)")
    return free


def long_context(model, draft, profile, ids, record):
    s = Session(model, draft, profile)
    start = stamp()
    n = 0
    final = model.capacity - 16
    stops = (127, 255, 511, 1023, 2046, 4096, 32768, 131072, 262144)
    stops += tuple(p for p in (399984, 524288, 786432, 1000000) if p < final)
    for stop in (*stops, final):
        while n < stop:
            size = min(stop - n, 8192)
            s.feed((ids * (size // len(ids) + 1))[:size], defer=True)
            n += size
            print("prefill", n, round(stamp() - start, 2), guard(), flush=True)
        count = 16 if stop == final else 5
        if getattr(draft, "pipeline", None) is not None:
            answer, _ = predict(s, count)
        else:
            answer = s.generate(count, defer=True)
        n += len(answer)
        check(s.model.position == n, "position")
        record(f"long-{stop}", [answer, state(s)])
    check(n == model.capacity, "did not fill context")
    try:
        s.generate(1, defer=True)
    except ValueError:
        pass
    else:
        raise AssertionError("capacity limit")
    print("capacity and overflow verified", n, flush=True)


def extras(model, draft, profile, tok, root, out, record):
    from PIL import Image

    from nano_vision import VisualPrefix
    from vision_prompt import prepare

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "structured"))
    from pcc_output import Alphabet, Cursor, from_format

    vocab = tok.instruct_tokenizer.tokenizer
    alphabet = Alphabet.tekken(vocab)
    ids = prompt(tok, "Return the weather tool call for Paris.")
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "tool": {"type": "string", "enum": ["weather"]},
            "city": {"type": "string", "enum": ["Paris"]},
        },
        "required": ["tool", "city"],
    }
    spec = {"type": "json_schema", "json_schema": {"name": "call", "schema": schema}}
    for name, fmt in [
        ("schema", from_format(spec)),
        ("grammar", from_format(grammar='root ::= "yes" | "no"')),
    ]:
        s = Session(
            model,
            draft,
            profile,
            constraint=Cursor(alphabet, fmt),
            output_start=len(ids),
        )
        s.feed(ids, defer=True)
        answer, _ = predict(s, 48)
        text = (
            b"".join(vocab.id_to_byte_piece(i) for i in answer if i != 2)
            .decode()
            .strip()
        )
        check(
            json.loads(text) == {"tool": "weather", "city": "Paris"}
            if name == "schema"
            else text in ("yes", "no"),
            name,
        )
        record(name, [answer, state(s)])
    pic = out / "synthetic.png"
    Image.new("RGB", (112, 112), (64, 32, 191)).save(pic)
    path = out / "color.npz"
    prepare(root, [pic], "Name this color.", "low", path)
    model.visual = VisualPrefix.load(root, path, model.capacity)
    try:
        s = Session(model, draft, profile)
        s.feed(model.visual.ids, defer=True)
        answer, _ = predict(s, 16)
        record("image", [answer, state(s)])
    finally:
        model.visual = None


def run_panel(model, draft, profile, bank, record, repeats):
    measurements = []
    for rep in range(repeats + 1):
        for i, ids in enumerate(bank):
            for mode in ("target", "mtp") if (i + rep) % 2 == 0 else ("mtp", "target"):
                s = Session(model, draft if mode == "mtp" else None, profile)
                t = stamp()
                s.feed(ids, defer=True)
                mid = stamp()
                answer, calls = predict(s, 192)
                end = stamp()
                check(len(answer) == 192, "short benchmark")
                if rep == 0:
                    record(f"panel-{mode}-{i}", [answer, state(s)])
                    record(f"tokens-{i}", answer)
                else:
                    record(f"tokens-{i}", answer)
                    measurements.append(
                        {
                            "rep": rep,
                            "prompt": i,
                            "mode": mode,
                            "prefix": len(ids),
                            "n": len(answer),
                            "calls": calls,
                            "feed": mid - t,
                            "decode": end - mid,
                            "free": guard(),
                        }
                    )
        print("trial", rep, flush=True)
    for mode in ("target", "mtp"):
        rates = []
        for i in range(1, repeats + 1):
            group = [r for r in measurements if r["mode"] == mode and r["rep"] == i]
            rates.append(sum(r["n"] for r in group) / sum(r["decode"] for r in group))
        print(mode, statistics.median(rates), rates, flush=True)
    return measurements


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--long", action="store_true")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--capacity", type=int, choices=(400000, 800000, 1048576), default=400000
    )
    a = p.parse_args()
    check(a.repeats >= 5, "need five trials")
    a.out.mkdir(mode=0o700)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(a.root / "tekken.json"))
    if os.getenv("PCC_NANO_MATH"):
        profile = identities(a.root, "strata-humming", a.capacity, qualifying=True)[1]
    else:
        profile = execution_id(a.root, "strata-humming", a.capacity)
    print("profile", profile, flush=True)
    model = Nano(a.root, "strata-humming", a.capacity)
    draft = Draft(model, a.root)
    if "PCC_NANO_DRAFT_HEAD" in os.environ:
        from profile_nano import install_draft

        install_draft(draft)
    print("loaded", guard(), flush=True)
    observed = {}
    expected = None
    if a.reference:
        expected = json.loads((a.reference / "evidence.json").read_text())

    def record(label, value):
        if expected is not None:
            check(
                label in expected and value == expected[label],
                f"reference mismatch {label}",
            )
        if label in observed:
            check(observed[label] == value, "nondeterministic " + label)
            return
        observed[label] = value
        with (a.out / "progress.jsonl").open("a") as f:
            f.write(json.dumps([label, value]) + "\n")
        print("verified" if expected else "recorded", label, guard(), flush=True)

    panel = [prompt(tok, text) for text in PANEL]
    batch = [prompt(tok, text) for text in PROMPTS]
    check(all(list(check_boundaries(model, draft, batch[0]))), "rollback failed")
    replay(model, draft, profile, batch[0], a.reference or a.out, expected is None)
    for i, ids in enumerate(batch):
        scores = forced(model, profile, ids, 48, None)
        check(len(scores) == 48, "short prefix panel")
        record(f"logits-{i}", tensor_digest(scores))
    model.reset()
    model.trace = {}
    model.forward(batch[0][:4])
    check(bool(model.trace), "missing routes")
    for layer, (indices, weights) in sorted(model.trace.items()):
        record(f"route-{layer}", [tensor_digest(indices), tensor_digest(weights)])
    model.trace = None
    s = Session(model, draft, profile)
    s.feed(batch[0])
    first = s.generate(25, defer=True)
    checkpoint = state(s)
    s.abort()
    check(
        s.generate(25, defer=True) == first and state(s) == checkpoint, "abort replay"
    )
    record("interruption", checkpoint)
    extras(model, draft, profile, tok, a.root, a.out, record)
    rows = run_panel(model, draft, profile, panel, record, a.repeats)
    (a.out / "timing.json").write_text(json.dumps(rows))
    if a.long:
        long_context(model, draft, profile, panel[-1], record)
    check(expected is None or observed == expected, "incomplete comparison")
    (a.out / "evidence.json").write_text(json.dumps(observed))
    print("PASS", len(observed), guard())


if __name__ == "__main__":
    main()
