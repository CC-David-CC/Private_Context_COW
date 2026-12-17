"""Compare ordinary Nano execution, graph replay and fresh-process restore."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from continuation import Image, Session
from nano import Nano
from profile_nano import execution_id
from qualify import checksum


def digest(tensor):
    return hashlib.sha256(
        tensor.contiguous().cpu().view(torch.uint8).numpy()
    ).hexdigest()


def step_trace(model, image, session, ids, limit):
    session.restore(image, ids)
    logits = image.logits
    tokens = []
    rows = [digest(logits)]
    for _ in range(limit):
        token = logits.argmax().item()
        tokens.append(token)
        logits = model.forward([token])[-1]
        rows.append(digest(logits))
        if token == 2:
            break
    target = hashlib.sha256()
    for key, t, live in session.components(model.position):
        target.update(key.encode())
        target.update(bytes.fromhex(digest(t if live is None else t[:live])))
    target.update(bytes.fromhex(digest(model.hidden[-1])))
    return {"ids": tokens, "logits": rows, "state": target.hexdigest()}


def extension(ids, prefix):
    if prefix == len(ids):
        return ids
    content = ids[ids.index(3) + 1 : -1]
    n = prefix - len(ids)
    return ids[:1] + (content * (1 + n // len(content)))[:n] + ids[1:]


def validate_quantization():
    from experts import fused_mxfp8, mxfp8

    torch.manual_seed(836)
    peaks = torch.arange(0x7F80, device="cuda").short().view(torch.bfloat16)
    for scale in (1, 2**-8, 2**-16):
        x = (
            (torch.rand(len(peaks), 32, device="cuda") * 2 - 1)
            * peaks[:, None].float()
            * scale
        )
        x[:, 0] = peaks.float()
        x = x.bfloat16()
        if not torch.equal(
            mxfp8(x).view(torch.int16), fused_mxfp8(x).view(torch.int16)
        ):
            raise AssertionError("MXFP8 activation mismatch")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["baseline", "write", "read"])
    parser.add_argument("root", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--prefix", type=int, nargs="*", default=[2045, 4096])
    parser.add_argument("--repeats", type=int, default=2)
    a = parser.parse_args()
    prompts = [p["ids"] for p in json.loads(a.prompts.read_text())]
    if a.repeats < 1 or any(not len(prompts[-1]) <= n <= 409600 - 64 for n in a.prefix):
        parser.error("invalid repeat count or prefix")
    prompts.extend([extension(prompts[-1], n) for n in a.prefix])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    mode = "triton" if a.action == "baseline" else "graph"
    if mode == "graph":
        validate_quantization()
    capacity = max(32768, max(map(len, prompts)) + 64)
    profile = execution_id(a.root, mode, capacity)
    print(a.action, profile, flush=True)
    model = Nano(a.root, mode, capacity)
    for i, ids in enumerate(prompts):
        session = Session(model, None, profile)
        seed = a.folder / f"{i}.state"
        expected = a.folder / f"{i}.json"
        record = a.folder / f"{i}.digest"
        if a.action == "read":
            image = Image.load(seed, session, ids)
        else:
            image = session.feed(ids)
            if a.action == "write":
                image.save(seed)
        trace = step_trace(model, image, session, ids, 64)
        if a.action == "baseline":
            with expected.open("x") as f:
                json.dump(trace, f)
        elif trace != json.loads(expected.read_text()):
            raise AssertionError(
                f"prefix {len(ids)} changed logits, tokens or final state"
            )
        session.restore(image, ids)
        session.feed([7, 11, 23])
        for rep in range(a.repeats):
            session.restore(image, ids)
            start = time.perf_counter()
            actual = session.generate(64, defer=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            capture_start = time.perf_counter()
            session.publish()
            capture_ms = (time.perf_counter() - capture_start) * 1000
            if actual != trace["ids"] or digest(session.logits) != trace["logits"][-1]:
                raise AssertionError("session generation mismatch")
            final = checksum(session.current)
            if a.action == "write" and rep == 0:
                with record.open("x") as f:
                    f.write(final)
            elif a.action != "baseline" and record.read_text() != final:
                raise AssertionError("restored image digest mismatch")
            print(
                json.dumps(
                    {
                        "action": a.action,
                        "prefix": len(ids),
                        "rep": rep,
                        "count": len(actual),
                        "decode_seconds": elapsed,
                        "capture_ms": capture_ms,
                        "tps": len(actual) / elapsed,
                        "checked_logits": len(trace["logits"]),
                        "state": final,
                        "peak": torch.cuda.max_memory_allocated(),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
