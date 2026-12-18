"""Compare Strata three-stream operations with the tiled text path on SM120."""

from functools import partial

import torch

from nano_gdp import wide_read, wide_write
from qualify_ops import native, same, timing


@torch.inference_mode()
def main():
    torch.manual_seed(7361)
    cases = 0
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (1, 2, 3, 4, 17, 64, 255, 256):
            streams = torch.randn(n, 3, 3072, device="cuda", dtype=torch.bfloat16)
            weight = torch.randn_like(streams[0, 0])
            update = torch.randn(n, 3072, device="cuda")
            for broadcast in (True, False):
                s = (
                    streams[:, :1].contiguous().expand(-1, 3, -1)
                    if broadcast
                    else streams
                )
                for case in range(10):
                    a, b = torch.randn(2, 3, device="cuda") * (1 + case)
                    if case == 0:
                        a.zero_()
                        b.zero_()
                    if case == 1:
                        a[:] = torch.tensor([100.0, -100.0, 0.0], device="cuda")
                    same(
                        (n, broadcast, case, "read"),
                        native.wide_read(s, a, weight),
                        wide_read(s, a, weight),
                    )
                    for u in (update, update.bfloat16()):
                        same(
                            (n, broadcast, case, u.dtype),
                            native.wide_write(s, u, a, b),
                            wide_write(s, u, a, b),
                        )
                    cases += 3
            if n in (4, 256):
                for label, ref, cuda, args in (
                    ("read", wide_read, native.wide_read, (s, a, weight)),
                    ("write", wide_write, native.wide_write, (s, update, a, b)),
                ):
                    print(
                        label,
                        n,
                        "Triton us",
                        timing(partial(ref, *args)),
                        "CUDA us",
                        timing(partial(cuda, *args)),
                        flush=True,
                    )
        for call in (
            partial(native.wide_read, s[:, :2], a, weight),
            partial(native.wide_read, s[:, :, ::2], a, weight),
            partial(native.wide_read, s.float(), a, weight),
            partial(native.wide_read, s, a[:2], weight),
            partial(native.wide_read, s, a, s.flatten()[1:3073]),
            partial(
                native.wide_write,
                s,
                streams.flatten()[1 : 1 + update.numel()].view_as(update),
                a,
                b,
            ),
            partial(native.wide_write, s, update[:-1], a, b),
            partial(native.wide_write, s, update.half(), a, b),
            partial(native.wide_write, s, update, a, b[:2]),
        ):
            try:
                call()
            except RuntimeError as exc:
                if "invalid Nano" not in str(exc):
                    raise
            else:
                raise AssertionError("malformed residual input accepted")
    print(cases, "byte comparisons matched and 9 malformed layouts rejected")


if __name__ == "__main__":
    main()
