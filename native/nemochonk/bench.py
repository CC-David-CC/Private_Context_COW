"""Paired greedy decode experiment using tokenized prompts."""

import argparse
import json
import time

import torch

from mtp import Draft, generate
from nano import Nano


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("library")
    parser.add_argument("prompts")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--check-windows", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.limit < 2:
        parser.error("Use at least one repeat and two output tokens")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    with open(args.prompts) as f:
        prompts = json.load(f)
    model = Nano(args.model, args.library)
    draft = Draft(model, args.model)
    arenas = model.arena_bytes + draft.arena_bytes
    print("loaded", arenas + torch.cuda.memory_allocated(), torch.cuda.mem_get_info())
    for mode in (None, draft):
        print("warmup", bool(mode), generate(model, prompts[0]["ids"], 12, mode))
    from test_mtp import check_boundaries

    passed = list(check_boundaries(model, draft, prompts[0]["ids"]))
    print("rollback", passed)
    if not all(passed):
        raise AssertionError("the forced verification boundaries diverged")
    for rep in range(args.repeats):
        for j, prompt in enumerate(prompts):
            pair = []
            for mode in (None, draft) if rep % 2 == 0 else (draft, None):
                start = time.perf_counter()
                y, dt, acc = generate(model, prompt["ids"], args.limit, mode)
                total = time.perf_counter() - start
                pair.append(y)
                print(
                    json.dumps(
                        {
                            "rep": rep,
                            "prompt": j,
                            "mtp": bool(mode),
                            "n": len(y),
                            "prefix": len(prompt["ids"]),
                            "seconds": dt,
                            "elapsed": total,
                            "tps": (len(y) - 1) / dt,
                            "accepted": sum(x[0] for x in acc),
                            "proposed": sum(x[1] for x in acc),
                            "rounds": acc,
                            "ids": y,
                        }
                    )
                )
            print("identical", pair[0] == pair[1])
            if pair[0] != pair[1]:
                raise AssertionError("greedy token mismatch")
            if args.check_windows and rep == 0:
                from windows import compare_windows

                if not compare_windows(model, prompt["ids"], pair[0][:-1]):
                    raise AssertionError("verification state or logit mismatch")
    print("peak", arenas + torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
