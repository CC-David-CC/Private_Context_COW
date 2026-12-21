"""Streaming read proxy, isolated. Count input bytes only."""
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def read(x, y, block: tl.constexpr):
    i = tl.program_id(0)
    v = tl.load(x + i * block + tl.arange(0, block))
    tl.store(y + i, tl.sum(v, axis=0))


for size in (512, 2048):
    n = size * 2**18
    x = torch.full((n,), 1.0, device="cuda")
    for block in (1024, 4096):
        x.fill_(1.0)
        y = x.new_empty(n // block)
        for _ in range(10):
            read[(len(y),)](x, y, block)
        assert (y == block).all().item()
        torch.manual_seed(123)
        x.uniform_()
        read[(len(y),)](x, y, block)
        torch.testing.assert_close(y, x.view(-1, block).sum(1), rtol=1e-5, atol=1e-4)
        rates = []
        for _ in range(7):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for j in range(50):
                read[(len(y),)](x, y, block)
            b.record()
            b.synchronize()
            rates.append(round(50 * n * 4 / (a.elapsed_time(b) * 1e9), 4))
        print(size, block, statistics.median(rates), rates)
        del y
    del x
