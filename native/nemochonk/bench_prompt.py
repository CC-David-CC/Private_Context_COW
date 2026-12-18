"""Time fresh single-request prefill and decode, including a replay check."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch

from continuation import Session
from mtp import Draft
from nano import Nano
from profile_nano import execution_id
from qualify import checksum
from qualify_long import extension, synced


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument(
        "--profile", choices=("strata", "strata-humming"), default="strata"
    )
    parser.add_argument("--length", type=int, default=6421)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.length <= 400000 or args.repeats < 1:
        parser.error("invalid length or repeat count")
    prompts = json.loads(args.prompts.read_text())
    body = [i for p in prompts for i in p["ids"][p["ids"].index(3) + 1 : -1]]
    ids = extension(prompts[-1]["ids"], body, 0, args.length)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    capacity = max(32768, args.length + 32)
    profile = execution_id(args.root, args.profile, capacity)
    model = Nano(args.root, args.profile, capacity)
    expected = None
    for mtp in (False, True):
        model.reset()
        draft = Draft(model, args.root) if mtp else None
        times = []
        decode = []
        digest = None
        for _ in range(args.repeats + 1):
            session = Session(model, draft, profile)
            start = synced()
            session.feed(ids, defer=True)
            logits = session.logits
            first = logits.argmax().item()
            middle = synced()
            tokens = session.generate(32, defer=True)
            end = synced()
            times.append(middle - start)
            decode.append(end - middle)
            if first != tokens[0] or not torch.isfinite(logits).all():
                raise AssertionError("invalid frontier prediction")
            image = session.publish()
            result = (
                tokens,
                hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest(),
                hashlib.sha256(image.logits.cpu().numpy().tobytes()).hexdigest(),
            )
            state = checksum(image)
            if expected is not None and result != expected:
                raise AssertionError("frontier logits or generated tokens changed")
            if digest is not None and digest != state:
                raise AssertionError("repeated checkpoint changed")
            expected, digest = result, state
        print(
            json.dumps(
                {
                    "profile": args.profile,
                    "execution": profile,
                    "mtp": mtp,
                    "length": len(ids),
                    "generated": len(tokens),
                    "first_seconds": times,
                    "decode_seconds": decode,
                    "prefill_tps": len(ids) / statistics.median(times[1:]),
                    "decode_tps": len(tokens) / statistics.median(decode[1:]),
                    "logits": result[1],
                    "final_logits": result[2],
                    "state": digest,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
