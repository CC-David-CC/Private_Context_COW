"""Measure real PCC request latency with a resident or durable prefix."""

import argparse
import gc
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from qualify_long_lookup import suffix
from qualify_reconstruction import predict, prompt, stamp
from qualify_roofline import PANEL, check, guard, tensor_digest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experimental/branching_context/src")
)
from context_time_travel.real import BranchingModel

from pcc_backend import open_model

N = 50_000
COUNT = 192
REPS = 3


def challenge(api, ids, delta):
    """Independent full feed with identical input boundaries and no retained image."""
    s = Session(
        api.backend.model, api.backend.draft, api.profile["execution_profile_id"]
    )
    s.feed(ids, defer=True)
    if delta:
        s.feed(delta, defer=True)
    outputs, windows = predict(s, COUNT)
    check(len(outputs) > 1, "insufficient generation")
    expected = tensor_digest(s.logits)
    if getattr(api.backend.draft, "pipeline", None) is not None:
        from nano_device import Session as DeviceSession

        # The original scheduler independently specifies tokens and scores.
        # Window count is policy-specific. Verify it against an uncached
        # standalone execution using the selected policy on the same inputs.
        current = DeviceSession(s.model, s.draft, s.profile)
        current.feed(ids, defer=True)
        if delta:
            current.feed(delta, defer=True)
        actual, windows = predict(current, COUNT)
        check(actual == outputs, "device-window sequence")
        check(tensor_digest(current.logits) == expected, "device-window logits")
    return outputs, expected, windows


def request(api, kind, sid, ids, delta, reference):
    check(kind in ("resident", "file", "fresh"), "invalid arm")
    check((kind == "resident") == (sid in api.cache), "unexpected cache residency")
    check((sid is None) == (kind == "fresh"), "unexpected snapshot")
    stamps = []
    received = []
    loads = []

    def observe(token):
        stamps.append(time.perf_counter())
        received.append(token)

    def restored(size, elapsed):
        loads.append((size, elapsed))

    api._restore_observer = restored
    before = api.backend.work_counters()
    pipeline = getattr(getattr(api.backend, "draft", None), "pipeline", None)
    prior = pipeline.windows if pipeline is not None else 0
    start = stamp()
    if kind == "fresh":
        sid, reused = api.create_with_reuse(ids)
        check(not reused, "fresh arm hit a cache")
    ready = time.perf_counter()
    result = api.run_greedy_request(
        sid, delta, COUNT, stream="resume", on_token=observe
    )
    finish = stamp()
    after = api.backend.work_counters()
    if pipeline is not None:
        check(pipeline.windows > prior, "PCC did not use the device pipeline")
    loaded = kind == "file"
    check(len(loads) == int(loaded), "unexpected durable restore count")
    check(result["tokens"] == received == reference[0], "different generated tokens")
    saved = api.cache[result["snapshot"]]
    check(saved.consumed == len(ids) + len(delta) + len(received), "incorrect position")
    check(tensor_digest(saved.blob.logits) == reference[1], "frontier mismatch")
    check(len(api.backend.last_execution_receipt["chunks"]) == reference[2], "windows")
    count = after["consumed_tokens"] - before["consumed_tokens"]
    prefix = count - len(received) - len(delta)
    check(prefix == (len(ids) if kind == "fresh" else 0), "prefix replay")
    forwards = after["forward_tokens"] - before["forward_tokens"]
    check(
        forwards == prefix + len(delta) + result["native_verification_forwards"],
        "extra forward work",
    )
    row = {
        "arm": kind,
        "cached_tokens": len(ids) if kind != "fresh" else 0,
        "reread_tokens": prefix,
        "appended_tokens": len(delta),
        "outputs": len(received),
        "forwards": forwards,
        "windows": reference[2],
        "first_s": stamps[0] - start,
        "last_s": stamps[-1] - start,
        "done_s": finish - start,
        "generation_s": result["generation_seconds"],
        "create_s": ready - start if kind == "fresh" else None,
        "load_bytes": loads[0][0] if loaded else None,
        "deserialize_s": loads[0][1] if loaded else None,
        "free_bytes": guard(),
    }
    print(
        kind,
        len(delta),
        len(received),
        prefix,
        *(
            round(v, 4)
            for v in [
                row["first_s"],
                row["done_s"],
                len(received) / row["generation_s"],
            ]
        ),
        flush=True,
    )
    api.cache.pop(result["snapshot"])
    return row


def screen(api, folder, ids, delta):
    reference = challenge(api, ids, delta)
    with tempfile.TemporaryDirectory(dir=folder) as directory:
        branch = BranchingModel(directory, api.backend, api.profile)
        sid = branch.create(ids)
        t = stamp()
        branch.checkpoint(sid)
        save = stamp() - t
        size = sum(
            f.stat().st_size for f in branch.checkpoint_directory.glob("*.state")
        )
        check(size > 0, "missing saved state")
        print("checkpoint", len(ids), size, round(save, 3), flush=True)
        rows = []
        kinds = ["resident", "file", "fresh"]
        for rep in range(REPS):
            for kind in kinds[rep:] + kinds[:rep]:
                gc.collect()
                if kind == "fresh":
                    with tempfile.TemporaryDirectory(dir=folder) as scratch:
                        fresh = BranchingModel(scratch, api.backend, api.profile)
                        row = request(fresh, kind, None, ids, delta, reference)
                        fresh.cache.clear()
                else:
                    if kind == "file":
                        branch.cache.clear()
                        branch = BranchingModel(directory, api.backend, api.profile)
                    row = request(branch, kind, sid, ids, delta, reference)
                rows.append(row)
        branch.cache.clear()
        return {
            "prefix": len(ids),
            "state_bytes": size,
            "save_s": save,
            "samples": rows,
        }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--positions", type=int, choices=[N, 131072], default=N)
    parser.add_argument(
        "--replay-reference",
        type=Path,
        nargs=2,
        metavar=("BASE", "PCC"),
        help="Trusted base directory and PCC reference from qualify_pcc_math.py",
    )
    parser.add_argument(
        "--capacity", type=int, choices=(400000, 800000, 1048576), default=400000
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    query = prompt(tok, PANEL[1])
    ids = suffix(prompt(tok, PANEL[-1])[100:2400], query, args.positions)
    folder = args.out.resolve().parent
    check(shutil.disk_usage(folder).free > 10_000_000_000, "scratch space")
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        api = open_model(
            args.root,
            "strata-humming",
            scratch,
            capacity=args.capacity,
            draft=True,
            serving=True,
        )
        try:
            profile = api.profile["execution_profile_id"]
            print("loaded", profile, guard(), flush=True)
            if args.replay_reference:
                from qualify_pcc_math import replay_pcc

                base, pcc = args.replay_reference
                baseline = json.loads((base / "evidence.json").read_text())["tokens-0"][
                    :16
                ]
                actual = replay_pcc(api, prompt(tok, PANEL[0]), baseline)
                check(
                    actual == json.loads(pcc.read_text()),
                    "PCC cancellation or schedule regressions",
                )
                print("PASS cancellation and restore", flush=True)
            cases = [
                screen(api, folder, ids, []),
                screen(api, folder, ids[: -len(query)], query),
            ]
        finally:
            api.backend.close()
    with args.out.open("x") as f:
        json.dump(
            {"profile": profile, "positions": args.positions, "cases": cases},
            f,
            indent=2,
            allow_nan=False,
        )
    print("PASS PCC resume", flush=True)


if __name__ == "__main__":
    main()
