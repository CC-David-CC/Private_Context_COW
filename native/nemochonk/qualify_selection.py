"""Check causal sparse selection against a stable sort on SM120."""

from functools import partial

import torch

from qualify_ops import native, same, timing


def reference(scores):
    rows, cols = scores.shape
    result = []
    for row in range(rows):
        length = cols - rows + row + 1
        if length <= 2048:
            ids = torch.arange(2048, device="cuda", dtype=torch.int32)
            ids[length:] = -1
        else:
            ids = (
                scores[row, :length].argsort(descending=True, stable=True)[:2048].int()
            )
        result.append(ids)
    return torch.stack(result)


def tiled(scores):
    rows = len(scores)
    rank = scores.clone()
    mask = torch.ones((rows, rows), device="cuda", dtype=torch.bool).triu_(1)
    rank[:, -rows:].masked_fill_(mask, -torch.inf)
    return rank.argsort(dim=1, descending=True, stable=True)[:, :2048].int()


@torch.inference_mode()
def main():
    torch.manual_seed(47336)
    cases = 0
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows, n in (
            (256, 2049),
            (4, 2050),
            (1, 4095),
            (3, 4096),
            (4, 4097),
            (128, 8192),
            (64, 32768),
            (32, 131072),
            (16, 400000),
            (1, 400000),
            (4, 400000),
            (1, 1048576),
            (16, 1048576),
        ):
            scores = torch.zeros(rows, n, device="cuda")
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = native.select_prefix(scores)
            for case in range(7):
                if case == 0:
                    scores[:, 1::2] = -0.0
                elif case == 1:
                    scores.random_(-5, 6)
                elif case == 2:
                    scores.fill_(-torch.inf)
                    scores[:, ::597] = torch.inf
                elif case == 3:
                    scores.fill_(-1)
                    scores[:, -2047:] = 1
                elif case == 4:
                    scores.normal_()
                    scores[:, ::11] = torch.nan
                elif case == 5:
                    scores.view(torch.int32).random_(0x3F800000, 0x3F800100)
                else:
                    scores.normal_()
                expected = reference(scores)
                for repeat in range(3):
                    actual.fill_(-2)
                    graph.replay()
                    same((rows, n, case, repeat), actual, expected)
                    cases += 1
            if n > 4096:
                ref = tiled if rows > 4 else reference
                print(
                    "us",
                    rows,
                    n,
                    "torch",
                    timing(partial(ref, scores)),
                    "CUDA",
                    timing(partial(native.select_prefix, scores)),
                    flush=True,
                )
        for bad in (
            scores.half(),
            scores[:, ::2],
            scores[:0],
            scores[:1, :2048],
            torch.empty(257, 2049, device="cuda"),
            torch.empty(1, 1048577, device="cuda"),
        ):
            try:
                native.select_prefix(bad)
            except RuntimeError as exc:
                if "invalid Nano" not in str(exc):
                    raise
            else:
                raise AssertionError("invalid scores accepted")
    print(cases, "graph replays matched and 6 malformed inputs rejected")


if __name__ == "__main__":
    main()
