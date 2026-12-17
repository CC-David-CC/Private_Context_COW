"""Compare native Nano GDP with a saved FLA and independent FP64 fixture."""

import ctypes as C
import sys
from pathlib import Path

import torch


def main(library, fixture):
    lib = C.CDLL(str(Path(library).resolve()))
    step = lib.nano_gdp_step
    step.argtypes = [C.c_void_p] * 9
    step.restype = C.c_int
    f = torch.load(fixture, map_location="cuda", weights_only=True)
    n = len(f["ids"])
    for name, shape, dtype in [
        ("x", (n, 16896), torch.bfloat16),
        ("conv", (16896, 4), torch.bfloat16),
        ("g", (n, 24), torch.float32),
        ("beta", (n, 24, 3), torch.float32),
        ("state", (24, 64, 128), torch.float32),
        ("history", (3, 16896), torch.bfloat16),
        ("out", (n, 24, 64), torch.bfloat16),
    ]:
        assert (
            f[name].shape == shape
            and f[name].dtype == dtype
            and f[name].is_contiguous()
        ), name
    assert n > 21
    work = torch.empty_like(f["x"][0])
    stream = torch.cuda.current_stream().cuda_stream

    def run(begin, end, h, s):
        out = torch.empty_like(f["out"][begin:end])
        for i in range(begin, end):
            args = (
                f["x"][i],
                f["conv"],
                f["g"][i],
                f["beta"][i],
                h,
                s,
                work,
                out[i - begin],
            )
            rc = step(*(a.data_ptr() for a in args), stream)
            if rc:
                raise RuntimeError(f"CUDA launch error {rc}")
        return out, h, s

    h0, s0 = (torch.zeros_like(f[k]) for k in ("history", "state"))
    y, h, s = run(0, n, h0.clone(), s0.clone())
    assert torch.equal(h, f["history"])
    for name, actual, limit in (("out", y, 0.001), ("state", s, 0.00001)):
        for ref in (name, "oracle" if name == "out" else "oracle_state"):
            diff = (actual.double() - f[ref].double()).abs()
            print(name, ref, "max", diff.max().item(), "mean", diff.mean().item())
            assert diff.max().item() <= limit
    for cut in [1, 3, 21, n - 1]:
        _, hc, sc = run(0, cut, h0.clone(), s0.clone())
        checkpoint = (hc.cpu(), sc.cpu())
        resumed = run(cut, n, *(v.cuda() for v in checkpoint))
        for actual, expected in zip(resumed, (y[cut:], h, s)):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        print("byte-identical reload", cut)
        if cut == 21:
            for bad in ((h0.clone(), sc.clone()), (hc.clone(), s0.clone())):
                assert not torch.equal(run(cut, cut + 1, *bad)[0], y[cut : cut + 1])
            print("omitted convolution and omitted recurrence each detected")


if __name__ == "__main__":
    main(*sys.argv[1:])
