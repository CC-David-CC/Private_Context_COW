"""Compare two isolated Nano processes on the same prompts and token prefixes."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from safetensors import safe_open
from safetensors.torch import save_file

from continuation import Image, Session
from mtp import Draft
from nano import Nano
from profile_nano import execution_id

PROMPTS = [
    "Explain why leaves change color in autumn. Give three examples.",
    "Write Python code that merges two sorted lists. Explain the running time.",
    "A baker has 37 trays with 17 rolls each. Explain the total step by step.",
    "Write a friendly invitation to the town garden club. Include the schedule.",
    "Describe the water cycle in Spanish for a student who is eight.",
    "Read this record. " + "Green, red, orange, white, blue. " * 120
    + "Summarize the pattern and count each color.",
]


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def prompt(tokenizer, text):
    request = ChatCompletionRequest.model_validate(
        dict(messages=[dict(role="user", content=text)], reasoning_effort="low")
    )
    return tokenizer.encode_chat_completion(request).tokens


def predict(session, count):
    ids = []
    windows = 0
    while len(ids) < count:
        tokens = session.generate(count - len(ids), one_window=True, defer=True)
        if not tokens:
            break
        windows += 1
        ids.extend(tokens)
        if ids[-1] == 2:
            break
    return ids, windows


def replay(model, draft, profile, ids, folder, baseline):
    session = Session(model, draft, profile)
    session.feed(ids, defer=True)
    image = session.publish()
    path = folder / "reference.image"
    if baseline:
        image.save(path)
    else:
        try:
            Image.load(path, session, ids)
        except ValueError:
            pass
        else:
            raise AssertionError("Cross-profile restore was accepted")
    expected, _ = predict(session, 16)
    reference = session.logits
    restored = Session(model, draft, profile)
    restored.restore(Image.loads(image.dumps(), restored, ids), ids)
    actual, _ = predict(restored, 16)
    if actual != expected or not torch.equal(reference, restored.logits):
        raise AssertionError("Same-profile replay mismatch")
    print("replay passed", len(actual), flush=True)


def forced(model, profile, ids, count, reference):
    s = Session(model, None, profile)
    s.feed(ids, defer=True)
    rows = []
    for n in range(count):
        logits = s.logits
        rows.append(logits.detach().float().cpu())
        token = (rows[-1] if reference is None else reference[n]).argmax().item()
        if token == 2:
            break
        s.feed([token], defer=True)
    matrix = torch.stack(rows)
    if not torch.isfinite(matrix).all():
        raise AssertionError("Nonfinite scores")
    return matrix


def timings(model, draft, profile, batch, mode, repeats):
    samples = []
    outputs = []
    for i in range(repeats + 1):
        generated, elapsed, prefill, windows = 0, 0.0, 0.0, 0
        trial = []
        for ids in batch:
            s = Session(model, draft, profile)
            start = stamp()
            s.feed(ids, defer=True)
            mid = stamp()
            tokens, calls = predict(s, 64)
            end = stamp()
            prefill += mid - start
            elapsed += end - mid
            generated += len(tokens)
            windows += calls
            trial.append(tokens)
        if i == 0:
            outputs = trial
            continue
        if outputs != trial:
            raise AssertionError("Nondeterministic generation within profile")
        samples.append((generated / elapsed, sum(map(len, batch)) / prefill))
        print(mode, i, generated, windows, *[round(x, 3) for x in samples[-1]], flush=True)
    return dict(
        tokens=generated, windows=windows, trials=samples,
        decode=statistics.median(x for x, y in samples),
        prefill=statistics.median(y for x, y in samples),
        outputs=outputs,
    )


@torch.inference_mode()
def main(args):
    baseline = args.mode == "reference"
    if baseline == ("PCC_NANO_RECONSTRUCTION" in os.environ):
        raise ValueError("Set PCC_NANO_RECONSTRUCTION only for the candidate")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    batch = [prompt(tokenizer, text) for text in PROMPTS]
    print(args.mode, "input lengths", list(map(len, batch)), flush=True)
    folder = args.out
    profile = execution_id(args.root, "strata-humming", args.capacity)
    print("profile", profile, flush=True)
    model = Nano(args.root, "strata-humming", args.capacity)
    draft = Draft(model, args.root)
    print("loaded", model.arena_bytes, torch.cuda.mem_get_info()[0], flush=True)
    replay(model, draft, profile, batch[0], folder, baseline)
    result = dict(profile=profile, capacity=args.capacity, arena=model.arena_bytes)
    scores = {}
    kl = []
    top = []
    for i, ids in enumerate(batch):
        ref = None
        if not baseline:
            with safe_open(folder / "reference.safetensors", framework="pt") as data:
                ref = data.get_tensor(str(i))
        logits = forced(model, profile, ids, 48, ref)
        if baseline:
            scores[str(i)] = logits
        else:
            a = ref.double().log_softmax(-1)
            b = logits.double().log_softmax(-1)
            kl.extend((a.exp() * (a - b)).sum(-1).tolist())
            top.extend((a.argmax(-1) == b.argmax(-1)).tolist())
    if baseline:
        save_file(scores, folder / "reference.safetensors")
    else:
        result.update(kl_mean=statistics.mean(kl), kl_max=max(kl),
                      matched=sum(top), rows=len(top))
        print("quality", result, flush=True)
    for name, helper in (("mtp", draft), ("target", None)):
        result[name] = timings(model, helper, profile, batch, name, args.repeats)
        print(name, "median", result[name]["decode"], result[name]["prefill"], flush=True)
    with (folder / (args.mode + ".json")).open("x") as f:
        json.dump(result, f)
    if not baseline and not (
        result["kl_mean"] < 0.001 and result["kl_max"] < 0.01
        and result["matched"] >= 0.99 * result["rows"]
    ):
        raise AssertionError("Exceeds the predeclared prediction drift limits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=["reference", "candidate"])
    parser.add_argument("--capacity", type=int, default=400000)
    parser.add_argument("--repeats", type=int, default=5)
    main(parser.parse_args())
