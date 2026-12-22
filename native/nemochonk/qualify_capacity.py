"""Offline retrieval after a real checkpoint restore on a certified Exact profile."""

import argparse
import gc
import json
import tempfile
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from chat import Response
from continuation import Image
from mtp import Draft
from nano import Nano
from nano_device import Session
from profile_nano import execution_id, install_draft
from qualify_reconstruction import predict, prompt, stamp
from qualify_roofline import check, guard, state
from roofline.context_probe import INTRO, QUERY, make_ids, score


def fixture(tok, length):
    vocab = tok.instruct_tokenizer.tokenizer

    def encode(text):
        return vocab.encode(text, bos=False, eos=False)

    query = encode(QUERY)
    template = prompt(tok, QUERY)
    (start,) = (
        i for i in range(len(template)) if template[i : i + len(query)] == query
    )
    return make_ids(encode, template[:start] + encode(INTRO), template[start:], length)


def cold_restore(session, ids, folder):
    """Save, displace the model state, reload and check the full consumed prefix."""
    start = stamp()
    snapshot = session.publish()
    expected = state(session)
    check(snapshot.position == len(ids), "incorrect published position")
    path = Path(folder) / "probe.image"
    guard()
    snapshot.save(path)
    size = path.stat().st_size
    saved = stamp()
    fresh = Session(session.model, session.draft, session.profile)
    del snapshot
    # Release the old materialization before loading the same pages again.
    session.current = None
    gc.collect()
    torch.cuda.empty_cache()
    fresh.feed(ids[:128], defer=True)
    begin = stamp()
    fresh.restore(Image.load(path, fresh, ids), ids)
    restored = stamp()
    check(state(fresh) == expected, "reloaded state mismatch")
    return fresh, {
        "position": len(ids),
        "bytes": size,
        "save_and_hash_s": saved - start,
        "load_s": restored - begin,
        "free_bytes": guard(),
    }


def read_back(session, vocab, limit):
    before = stamp()
    answer, calls = predict(session, limit)
    elapsed = stamp() - before
    check(
        answer and torch.isfinite(session.logits).all(),
        "missing output or nonfinite logits",
    )
    parser = Response(vocab.id_to_byte_piece, set())
    text = "".join(parser.add(t) for t in answer)
    result = dict(
        output=len(answer),
        seconds=elapsed,
        windows=calls,
        stopped=answer[-1] == 2,
        free_bytes=guard(),
        **score(text),
    )
    print("retrieval", result, flush=True)
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--capacity", type=int, choices=(400000, 800000, 1048576), required=True
    )
    args = p.parse_args()
    check(not args.out.exists(), "use a fresh output path")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    vocab = tok.instruct_tokenizer.tokenizer
    short, _ = fixture(tok, 4096)
    ids, offsets = fixture(tok, args.capacity - 1024)
    profile = execution_id(args.root, "strata-humming", args.capacity)
    model = Nano(args.root, "strata-humming", args.capacity)
    check(model.math == "exact", "requires a certified Exact profile")
    draft = Draft(model, args.root)
    install_draft(draft)
    session = Session(model, draft, profile)
    session.feed(short, defer=True)
    control = read_back(session, vocab, 1024)
    session = Session(model, draft, profile)
    prefix = 262144
    elapsed = 0
    with tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as folder:
        for start in range(0, len(ids), 8192):
            end = min(start + 8192, len(ids))
            before = stamp()
            session.feed(ids[start:end], defer=True)
            elapsed += stamp() - before
            check(model.position == end, "prefix position")
            if end % 32768 == 0 or end == len(ids):
                print("prefill", end, round(elapsed, 3), guard(), flush=True)
            if end == prefix:
                session, checkpoint = cold_restore(session, ids[:end], folder)
                print("checkpoint", checkpoint, flush=True)
    long = read_back(session, vocab, 1024)
    row = {
        "profile": profile,
        "capacity": args.capacity,
        "prompt": len(ids),
        "offsets": offsets,
        "checkpoint": checkpoint,
        "feed_s": elapsed,
        "short": control,
        "long": long,
    }
    with args.out.open("x") as f:
        json.dump(row, f, indent=2, allow_nan=False)
    check(control["in_order"] and long["in_order"], "wrong or incomplete retrieval")
    print("PASS ordered retrieval and restore", flush=True)


if __name__ == "__main__":
    main()
