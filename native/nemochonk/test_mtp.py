"""Force each greedy verification boundary on the original model."""

import json
import sys

import torch


def state(model):
    image = {}
    for block in model.blocks:
        for i, value in enumerate(model.cache[block.layer]):
            live = value if block.kind == "M" else value[: model.position]
            image[block.layer, i] = live.clone()
    image["hidden"] = model.hidden[-1].clone()
    return image


@torch.inference_mode()
def check_boundaries(model, draft, prompt):
    model.reset()
    first = model.forward(prompt)[-1].argmax().item()
    tokens = [first]
    states = []
    for _ in range(4):
        tokens.append(model.forward(tokens[-1:])[-1].argmax().item())
        states.append(state(model))
    for keep in range(1, 5):
        model.reset()
        model.forward(prompt)
        trial = tokens[:4]
        if keep < 4:
            trial[keep] = (trial[keep] + 1) % 262144
        actual, pending = draft.verify(trial)
        assert actual == keep and pending == tokens[keep], (actual, keep, pending)
        assert model.position == len(prompt) + keep
        image = state(model)
        reference = states[keep - 1]
        changed = [
            k
            for k in image
            if not torch.equal(
                image[k].view(torch.uint8), reference[k].view(torch.uint8)
            )
        ]
        print("boundary", keep, "state differences", len(changed), changed[:4])
        follow = model.forward([pending])[-1]
        model.reset()
        model.forward(prompt)
        for t in tokens[: keep + 1]:
            control = model.forward([t])[-1]
        print("next logits max", (follow - control).abs().max().item())
        yield not changed and torch.equal(follow, control)


if __name__ == "__main__":
    from mtp import Draft
    from nano import Nano

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    model = Nano(sys.argv[1], sys.argv[2])
    draft = Draft(model, sys.argv[1])
    with open(sys.argv[3]) as f:
        prompt = json.load(f)[0]["ids"]
    assert all(list(check_boundaries(model, draft, prompt)))
