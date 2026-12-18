"""Check all Strata GPU ranges and compare consumed model state across loaders."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from continuation import Session
from mtp import Draft
from nano import Nano
from profile_nano import execution_id
from strata_release import StrataRelease
from weights import Release


def readback(root):
    total = 0
    with Release(root) as source, StrataRelease(root, part="all") as staged:
        for name in source.files:
            actual = staged.read(name)
            expected = source.read(name)
            if actual.dtype != expected.dtype or actual.shape != expected.shape:
                raise AssertionError(name)
            a = actual.flatten().view(torch.uint8)
            b = expected.flatten().view(torch.uint8)
            for start in range(0, a.numel(), 8 << 20):
                part = slice(start, start + (8 << 20))
                if not torch.equal(a[part].cpu(), b[part]):
                    raise AssertionError(name)
            total += a.numel()
        print(
            "verified",
            len(source.files),
            "ranges",
            total,
            "bytes",
            staged.owner.arena_bytes,
            "arena",
        )
        # Snapshot a grouped view, then use it after both loader owners close.
        group = staged.experts(-1)[0][0]
        last = source.read("mtp_layers.0.experts.511.w1.weight").clone()
        del actual, a
    if not torch.equal(group[511].cpu(), last):
        raise AssertionError("expert group lifetime or order changed")


def state(image):
    # The header includes the intentionally distinct profile. Compare every
    # named tensor directly, including the full logits and draft state.
    return {
        k: hashlib.sha256(
            memoryview(v.flatten().view(torch.uint8).cpu().numpy())
        ).hexdigest()
        for k, v in image._items()
    }


def compare(args):
    mode = args.action
    ids = json.loads(args.history.read_text())
    if not 257 <= len(ids) <= 32736:
        raise ValueError("supply 257 to 32736 tokens")
    profile = execution_id(args.root, mode, 32768)
    print(mode, profile, flush=True)
    model = Nano(args.root, mode)
    result = {}
    for mtp in (False, True):
        model.reset()
        draft = Draft(model, args.root) if mtp else None
        session = Session(model, draft, profile)
        before = session.feed(ids)
        output = session.generate(32)
        after = session.current
        session.restore(before, ids)
        if session.generate(32) != output or session.current.identity != after.identity:
            raise AssertionError("resident restore mismatch")
        result[str(mtp)] = [output, state(before), state(after)]
        print(mode, "mtp", mtp, "components", len(result[str(mtp)][2]), flush=True)
    if (
        result["False"][0] != result["True"][0]
        or result["False"][2]["logits"] != result["True"][2]["logits"]
    ):
        raise AssertionError("ordinary and MTP outputs differ")
    if mode == "wide":
        with args.record.open("x") as f:
            json.dump(result, f)
    elif result != json.loads(args.record.read_text()):
        raise AssertionError("Strata and wide differ")
    else:
        print("identical token IDs and all state tensors before and after generation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("readback", "wide", "strata"))
    parser.add_argument("root", type=Path)
    parser.add_argument("history", type=Path, nargs="?")
    parser.add_argument("record", type=Path, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    if args.action == "readback":
        readback(args.root)
    elif args.history is None or args.record is None:
        parser.error("provide a JSON token list and a comparison record path")
    else:
        compare(args)


if __name__ == "__main__":
    main()
