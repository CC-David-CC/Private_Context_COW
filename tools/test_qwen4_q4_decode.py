"""Compare deterministic token IDs from the native Q4 worker and its pinned reference."""
import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic

from _paths import ENGINE
from qwen4_q4_worker import worker_command
from qwen4_tokenizer import Qwen4Tokenizer

sys.path.insert(0, str(ENGINE))
from serve.server import StrataEngine


def run(worker, args, prompts, log):
    cmd = worker_command(worker, args.bundle.resolve(), args.capacity, 1, 0)
    env = {**os.environ, "STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_DATA_DIR": str(log.parent / log.stem)}
    engine = StrataEngine(cmd[0], [*cmd[2:], "--deterministic", "--prompt-cache", "0"], log=str(log), env=env)
    results = []
    try:
        for prompt in prompts:
            ids, arrivals = [], []
            for token in engine.generate(prompt, args.tokens, {"temperature": 0, "strata_checkpoint": False}, Event()):
                if token is not None:
                    ids.append(token)
                    arrivals.append(monotonic())
            done = engine.last
            if (len(ids) < 2 or done["generated"] != len(ids) or done["prompt_read"] != len(prompt)
                    or done["drafts_offered"] or done["reused"]):
                raise RuntimeError(f"Unexpected generation receipt: {done}")
            results.append((ids, (len(ids) - 1) / (arrivals[-1] - arrivals[0])))
    finally:
        engine.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "reference", "bundle", "tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=400000)
    parser.add_argument("--long-prompt-tokens", type=int, default=24576)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args()
    tokenizer = Qwen4Tokenizer(args.tokenizer)

    def render(text):
        return tokenizer.chat.render_tokens([{"role": "user", "content": text}], reasoning_effort="low",
                                            add_generation_prompt=True, preserve_thinking=True)

    prompts = [render(f"Write a Python function named {name} with type hints, examples, and three tests.")
               for name in ("total", "unique", "flatten")]
    if args.long_prompt_tokens:
        long = render("Explain copy-on-write and KV cache residency. " * args.long_prompt_tokens)
        if not 256 <= args.long_prompt_tokens <= len(long):
            parser.error("invalid long prompt size")
        prompts.append(long[:128] + long[-(args.long_prompt_tokens - 128):])
    if args.tokens < 2 or max(map(len, prompts)) + args.tokens + 8 > args.capacity:
        parser.error("the prompt and output must fit the capacity")
    with TemporaryDirectory(prefix="pcc-q4-parity-") as directory:
        path = Path(directory)
        ref = run(args.reference.resolve(), args, prompts, path / "reference.log")
        actual = run(args.worker.resolve(), args, prompts, path / "pcc.log")
        if (path / "pcc.log").read_text().count("pcc qwen4: serial decode committed") != len(prompts):
            raise RuntimeError("PCC serial decode receipt missing")
    for prompt, (expected, _), (observed, _) in zip(prompts, ref, actual):
        if expected != observed:
            index = next((i for i, pair in enumerate(zip(expected, observed)) if pair[0] != pair[1]),
                         min(len(expected), len(observed)))
            raise RuntimeError(f"Greedy output diverged at token {index} for {len(prompt)} input tokens")
    print(json.dumps({"prompt_lengths": list(map(len, prompts)), "matching_tokens": [len(ids) for ids, _ in actual],
                      "short_reference_tps": median(speed for _, speed in ref[:3]),
                      "short_pcc_tps": median(speed for _, speed in actual[:3])}))


if __name__ == "__main__":
    main()
