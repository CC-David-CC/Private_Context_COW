"""Compare FP32 recurrence, convolution, gated output and every rollback position."""

import torch

import _nano_strata as native  # isort: skip
from nano_gdp import window
from qualify_ops import same, timing


def case(count, stage):
    rows = max(count, 4)

    def bf(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    raw, gate = bf(rows, 18432).split([16896, 1536], -1)
    conv = bf(16896, 4)
    weight = bf(1536)
    g = -torch.rand(rows, 24, device="cuda")
    beta = torch.rand(rows, 72, device="cuda")
    history = bf(3, 16896)
    state = torch.randn(24, 64, 128, device="cuda")

    def run(op):
        h = history.clone()
        s = state.clone()
        slots = tuple(t.new_full((4, *t.shape), 17) for t in (h, s)) if stage else None
        out = op(raw, conv, g, beta, h, s, gate, weight, count, slots)
        return h, s, out, *(slots or ())

    for name, a, b in zip(
        ("history", "state", "out", "saved_h", "saved_s")
        if stage
        else ("history", "state", "out"),
        run(native.window),
        run(window),
        strict=True,
    ):
        same((count, stage, name), a, b)
    if stage:
        _, _, _, hs, ss = run(native.window)
        if not (hs[count:] == 17).all() or not (ss[count:] == 17).all():
            raise AssertionError("inactive rollback slots overwritten")
        for i in range(count):
            h = history.clone()
            s = state.clone()
            window(raw, conv, g, beta, h, s, gate, weight, i + 1)
            same(("rollback conv", i), hs[i], h)
            same(("rollback state", i), ss[i], s)
    if count == 4 and stage:
        h, s = history.clone(), state.clone()
        for n, slots in ((0, None), (5, None), (4, (hs[:3], ss)), (4, (hs, ss[:3]))):
            try:
                native.window(raw, conv, g, beta, h, s, gate, weight, n, slots)
            except RuntimeError as error:
                if "invalid Nano" not in str(error):
                    raise
            else:
                raise AssertionError("invalid staging request accepted")
            same("rejected history", h, history)
            same("rejected state", s, state)
    if not stage and count in (1, 4, 256):

        def step(op):
            return op(raw, conv, g, beta, history, state, gate, weight, count, None)

        print(
            "window microseconds",
            count,
            "Triton",
            timing(lambda: step(window)),
            "CUDA",
            timing(lambda: step(native.window)),
            flush=True,
        )


@torch.inference_mode()
def main():
    torch.manual_seed(315)
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (1, 2, 3, 4, 16, 128, 256):
            case(n, False)
            if n <= 4:
                case(n, True)
            print(n, "matched", flush=True)


if __name__ == "__main__":
    main()
