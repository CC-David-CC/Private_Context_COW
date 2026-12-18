"""Check Strata dense projections against the existing torch schedule on SM120."""

from functools import partial

import torch
from torch.nn import functional as F

from qualify_ops import native, same, timing


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(315)
    count = 0
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.zeros((4, 32), device="cuda", dtype=torch.bfloat16)
        for left, right in (
            (x[:0], x),
            (x, x[:, :16].contiguous()),
            (x.float(), x),
            (x.half(), x.half()),
            (x.cpu(), x),
            (x.T, x.T),
            (x.expand(257, 4, 32), x),
            (x.repeat(65, 1), x),
            (x.new_empty(1, 12289), x.new_empty(1, 12289)),
            (x, x.new_empty(262145, 32)),
        ):
            try:
                native.dense(left, right, False)
            except RuntimeError:
                continue
            raise AssertionError("invalid dense input accepted")
        for n, k, fp32 in [
            (n, k, False)
            for n, k in [
                (18432, 3072),
                (96, 3072),
                (3072, 1536),
                (12288, 3072),
                (3072, 12288),
                (4, 3072),
                (128, 3072),
                (512, 3072),
                (256, 3072),
                (3072, 4096),
                (4096, 3072),
                (768, 3072),
                (3072, 768),
                (3072, 6144),
                (262144, 3072),
            ]
        ] + [(512, 3072, True)]:
            wide = n == 262144
            dtype = torch.float32 if fp32 else torch.bfloat16
            w = torch.randn(n, k, device="cuda", dtype=dtype)
            for m in range(1 if wide else 4, 257):
                x = torch.randn(m, k, device="cuda", dtype=dtype)
                ref = (
                    partial(torch.mm, x, w.T, out_dtype=torch.float32)
                    if wide
                    else partial(F.linear, x, w)
                )
                run = partial(native.dense, x, w, wide)
                actual = run()
                want = ref()
                same((m, n, k, dtype), actual, want)
                count += 1
                if m in (4, 256) and n in (18432, 3072, 262144):
                    print(
                        "us",
                        m,
                        n,
                        k,
                        "torch",
                        timing(ref),
                        "CUDA",
                        timing(run),
                        flush=True,
                    )
        print(count, "matched, 10 invalid inputs rejected", flush=True)


if __name__ == "__main__":
    main()
