import torch

from test_mtp import state


@torch.inference_mode()
def compare_windows(model, prompt, tokens):
    model.reset()
    model.forward(prompt)
    for a in range(0, len(tokens), 4):
        prefix = state(model)
        start = model.position
        trial = tokens[a : a + 4]
        logits = []
        for t in trial:
            logits.append(model.forward([t]))
        expected = state(model)
        model.position = start
        for block in model.blocks:
            if block.kind == "M":
                for j, tensor in enumerate(model.cache[block.layer]):
                    tensor.copy_(prefix[block.layer, j])
        actual = model.forward(trial)
        snapshot = state(model)
        changed = [
            k
            for k in snapshot
            if not torch.equal(
                snapshot[k].view(torch.uint8), expected[k].view(torch.uint8)
            )
        ]
        print(
            "window",
            a,
            "state differences",
            len(changed),
            changed[:2],
            "max logit delta",
            (torch.cat(logits) - actual).abs().max().item(),
        )
        if changed or not torch.equal(torch.cat(logits), actual):
            return False
    return True
