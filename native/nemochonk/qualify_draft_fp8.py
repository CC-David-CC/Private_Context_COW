"""Private paired ablation of draft attention, FFN or both on one PCC model."""

import argparse
import json
import os
import shutil
import tempfile
from contextlib import contextmanager, nullcontext
from copy import copy
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from nano_draft_fp8 import MATRICES
from nano_index import Sparse
from nano_speed import DraftGraphs
from qualify_long_lookup import (
    LIMIT,
    STOPS,
    boundary_test,
    live,
    same,
    snapshot,
    suffix,
)
from qualify_pcc_resume import N, open_model, screen
from qualify_reconstruction import predict, prompt, stamp
from qualify_roofline import PANEL, check, guard

ARMS = ("dense", "attention", "ffn", "both")


def orders(arms=ARMS):
    if len(arms) != 4 or len(set(arms)) != 4:
        raise ValueError("expected four distinct arms")
    # A balanced four-treatment design, then repeat the rows in reverse order.
    base = [tuple(arms[(i + j) % 4] for j in (0, 1, 3, 2)) for i in range(4)]
    return base + base[::-1]


@contextmanager
def capture_controls(extra=None):
    """Capture controls during draft setup, before building the target windows.

    Private benchmark only. The shortlist installer owns this constructor
    during initialization. Restore its binding even if capture fails.
    """
    check(
        "PCC_NANO_DRAFT_GRAPH" not in os.environ,
        "control needs plain draft initialization",
    )
    import nano_shortlist

    def paired(draft):
        view = copy(draft)
        view.block = copy(draft.block)
        view.block.packed = {}
        dense = DraftGraphs(view)
        compact = DraftGraphs(draft)
        compact.dense_control = dense
        if extra:
            extra(view.block, dense)
            extra(draft.block, compact)
        return compact

    with patch.object(nano_shortlist, "DraftGraphs", paired):
        yield


def components(draft):
    """Isolate eager sparse projections from the FFN captured at installation."""
    block = draft.block
    driver = block.sparse.__self__
    check(
        isinstance(driver, Sparse) and driver.block.packed is block.packed,
        "draft index",
    )
    check(block.packed.keys() == MATRICES.keys(), "packed draft inventory")
    payload = sum(p.codes.nbytes + p.scales.nbytes for p in block.packed.values())
    check(
        payload == 54 * 2**20 and all(p.tiled for p in block.packed.values()),
        "packed draft payload",
    )

    # Reuse the alternate graph with the identical shortlist.
    plain = copy(driver.block)
    plain.ops = driver.rank.ops
    plain.packed = {}
    dense_graph = draft.accelerator.dense_control
    dense_sparse = Sparse(plain, draft.cache, driver.rank).sparse
    choices = {}
    for name in ARMS:
        layer = copy(block)
        if name in ("dense", "ffn"):
            layer.sparse = dense_sparse
        if name in ("dense", "attention"):
            layer.packed = {}
        else:
            layer.packed = {
                k: v for k, v in block.packed.items() if k.startswith("shared_experts.")
            }
        # The sparse driver owns an independent bound method. Its only packed
        # linear calls are wq and wo. The layer handles eager FFN fallbacks.
        graph = dense_graph if name in ("dense", "attention") else draft.accelerator
        choices[name] = (layer, graph)
    return choices, payload


@contextmanager
def select(draft, pair, record):
    original = draft.block, draft.accelerator
    draft.block, draft.accelerator = pair
    predict_one = draft.predict

    def observe(*args, **kwargs):
        result = predict_one(*args, **kwargs)
        if result is not None:
            proposal, hidden = result
            record.append((proposal, hidden.clone()))
        return result

    try:
        if record is not None:
            draft.predict = observe
        yield
    finally:
        if record is not None:
            del draft.predict
        draft.block, draft.accelerator = original


def compare(s, stop, choices):
    baseline = None
    arms = tuple(choices)
    timings = {k: [] for k in arms}
    free = guard()
    for rep, order in enumerate([arms, *orders(arms)]):
        for name in order:
            if rep == 0:
                print("warmup", stop, name, flush=True)
            s.abort()
            check(
                s.model.position == stop and s.draft.position == stop - 1,
                "restore position",
            )
            trace = None if rep else []
            with select(s.draft, choices[name], trace):
                start = stamp()
                tokens, windows = predict(s, LIMIT)
                elapsed = stamp() - start
                check(
                    len(tokens) == LIMIT
                    and s.draft.position == s.model.position - 1 == stop + LIMIT - 1,
                    "positions",
                )
                actual = live(s, s.logits, True)
                if baseline is None:
                    check(trace, "no proposals")
                    baseline = tokens, windows, snapshot(actual), trace
                else:
                    check((tokens, windows) == baseline[:2], "tokens or windows")
                    same(baseline[2], actual)
                    if trace is not None:
                        for (proposal, hidden), (want, ref) in zip(
                            trace, baseline[3], strict=True
                        ):
                            check(proposal == want, "draft choice")
                            same({"draft": ref}, {"draft": hidden})
                if rep:
                    timings[name].append(elapsed)
                free = min(free, guard())
    s.abort()
    print(
        stop,
        len(baseline[3]),
        {k: round(median(LIMIT / t for t in times), 3) for k, times in timings.items()},
        flush=True,
    )
    return {
        "prefix": stop,
        "tokens": LIMIT,
        "windows": baseline[1],
        "proposals": len(baseline[3]),
        "seconds": timings,
        "min_free_bytes": free,
    }


def measure(api, period, question):
    model, draft = api.backend.model, api.backend.draft
    choices, size = components(draft)
    session = Session(model, draft, api.profile["execution_profile_id"])
    rows = []
    for stop in STOPS:
        ids = suffix(period, question, stop - model.position)
        for i in range(0, len(ids), 8192):
            session.feed(ids[i : i + 8192], defer=True)
            guard()
        session.publish()
        print("boundary", stop, flush=True)
        boundary_test(session, scope=lambda *_: nullcontext())
        rows.append(compare(session, stop, choices))
    return {"bytes": size, "orders": orders(), "samples": rows}


def save(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--resume", type=Path, help="Also write the standard 50K PCC resume screen"
    )
    args = parser.parse_args()
    check(os.getenv("PCC_NANO_DRAFT_SCALES"), "draft scales required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    period = prompt(tok, PANEL[-1])[100:2400]
    folder = args.out.resolve().parent
    check(shutil.disk_usage(folder).free > 10_000_000_000, "scratch space")
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        with capture_controls():
            api = open_model(
                args.root,
                "strata-humming",
                scratch,
                capacity=400000,
                draft=True,
                serving=True,
            )
        try:
            profile = api.profile["execution_profile_id"]
            print("loaded", profile, guard(), flush=True)
            result = measure(api, period, prompt(tok, PANEL[4]))
            save(args.out, dict(profile=profile, **result))
            print("PASS paired draft", flush=True)
            if args.resume:
                query = prompt(tok, PANEL[1])
                ids = suffix(period, query, N)
                cases = [
                    screen(api, folder, ids, []),
                    screen(api, folder, ids[: -len(query)], query),
                ]
                save(args.resume, {"profile": profile, "positions": N, "cases": cases})
                print("PASS PCC resume", flush=True)
        finally:
            api.backend.close()


if __name__ == "__main__":
    main()
