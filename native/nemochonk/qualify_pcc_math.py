"""Compare identical PCC prefill schedules before and after cancellation."""

import argparse
import json
import sys
import tempfile
from concurrent.futures import CancelledError
from pathlib import Path

import torch
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from qualify_reconstruction import predict, prompt
from qualify_roofline import PANEL, check, tensor_digest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experimental/branching_context/src")
)
from pcc_backend import open_model


def replay_pcc(api, ids, baseline):
    result = {}
    outputs = {}
    for split in (True, False):
        label = "split" if split else "whole"
        first, tail = (ids[:-1], ids[-1:]) if split else (ids, [])
        plain = Session(
            api.backend.model, api.backend.draft, api.profile["execution_profile_id"]
        )
        plain.feed(first, defer=True)
        if tail:
            plain.feed(tail, defer=True)
        direct, _ = predict(plain, 16)
        result[label + "-direct"] = [
            tensor_digest(torch.tensor(direct)),
            tensor_digest(plain.logits),
        ]
        from context_time_travel.real import BranchingModel

        with tempfile.TemporaryDirectory() as folder:
            branch = BranchingModel(folder, api.backend, api.profile)
            root = branch.create(first)

            def ask(n, branch=branch, root=root, tail=tail, **kw):
                return branch.run_greedy_request(
                    root, tail, n, stream="qualification", **kw
                )

            before = ask(16)
            observed = []
            try:
                ask(
                    16,
                    on_token=observed.append,
                    cancelled=lambda observed=observed: bool(observed),
                )
            except CancelledError:
                check(len(observed) == 1, "cancelled after one token")
            else:
                raise AssertionError("cancellation ignored")
            full = ask(16)
            tokens = list(full["tokens"])
            check(
                tokens == list(before["tokens"]) and observed == tokens[:1],
                "cancel replay",
            )
            frontier = branch.next_logits(full["snapshot"])
            prefix = ask(5)
            branch.checkpoint(prefix["snapshot"])
            branch.cache.clear()
            resumed = branch.run_greedy_request(
                prefix["snapshot"], [], 11, stream="qualification"
            )
            check(prefix["tokens"] + resumed["tokens"] == full["tokens"], "PCC resume")
            check(frontier == branch.next_logits(resumed["snapshot"]), "PCC frontier")
            result[label + "-api"] = [
                tensor_digest(torch.tensor(tokens)),
                tensor_digest(torch.tensor(frontier, dtype=torch.float32)),
            ]
            outputs[label] = tokens
            print(
                label,
                "direct equal",
                direct == tokens,
                "direct matches single feed",
                direct == baseline,
                "API matches single feed",
                tokens == baseline,
                "cancel and resume passed",
                flush=True,
            )
    print(
        "whole vs split equal choices",
        sum(x == y for x, y in zip(outputs["whole"], outputs["split"], strict=True)),
        flush=True,
    )
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--capacity", type=int, choices=(400000, 800000, 1048576), default=400000
    )
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    ids = prompt(tok, PANEL[0])
    baseline = json.loads((args.reference / "evidence.json").read_text())["tokens-0"][
        :16
    ]
    with tempfile.TemporaryDirectory() as folder:
        api = open_model(
            args.root,
            "strata-humming",
            folder,
            capacity=args.capacity,
            draft=True,
            serving=True,
        )
        try:
            report = replay_pcc(api, ids, baseline)
        finally:
            api.backend.close()
    with args.out.open("x") as f:
        json.dump(report, f, sort_keys=True)
    print("PASS baseline", flush=True)


if __name__ == "__main__":
    main()
