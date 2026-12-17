"""GPU check of restored and uninterrupted windows across sparse partition boundaries."""

import argparse
import json
from pathlib import Path

import torch

from continuation import Image, Session
from mtp import Draft
from nano import Nano
from profile_nano import execution_id
from qualify import assert_same, checksum


def check(session, ids, prefix):
    target = session.feed(ids[:prefix])
    original = checksum(target)
    suffix = ids[prefix : prefix + 13]
    sequential = session.feed(suffix)
    restored = Image.loads(target.dumps(), session, ids[:prefix])
    for size in (1, 2, 3, 4, 7, 13):
        session.restore(restored, ids[:prefix])
        for i in range(0, len(suffix), size):
            session.feed(suffix[i : i + size])
        assert_same(session.current, sequential)
    assert checksum(target) == original
    session.restore(target, ids[:prefix])
    ids_a = session.generate(16)
    expected = session.current
    session.restore(restored, ids[:prefix])
    ids_b = session.generate(3)
    mid = session.current
    if ids_b[-1] != 2:
        session.feed([7, 11, 23])
        session.restore(mid, ids[:prefix] + ids_b)
        ids_b += session.generate(13)
    assert ids_a == ids_b
    assert_same(session.current, expected)
    print(
        json.dumps(
            {
                "prefix": prefix,
                "draft": session.draft is not None,
                "generated": len(ids_a),
                "state": checksum(expected),
            }
        ),
        flush=True,
    )
    return ids_a, expected.logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("library")
    parser.add_argument("prompts", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    profile = execution_id(args.root, args.library, 32768)
    print("profile", profile, flush=True)
    model = Nano(args.root, args.library)
    draft = Draft(model, args.root)
    prompt = json.loads(args.prompts.read_text())[2]["ids"]
    body = prompt[prompt.index(3) + 1 : -1]
    for prefix in (125, 2045, 2051):
        ids = (
            prompt[:1]
            + (body * (1 + prefix // len(body)))[: prefix - len(prompt)]
            + prompt[1:]
            + body
        )
        assert len(ids) >= prefix + 13
        base, a = check(Session(model, None, profile), ids, prefix)
        mtp, b = check(Session(model, draft, profile), ids, prefix)
        assert base == mtp and torch.equal(a, b)
        print("identical paired tokens and final logits", prefix, flush=True)


if __name__ == "__main__":
    main()
