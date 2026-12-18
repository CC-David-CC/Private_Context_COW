"""Compare native FP32 scores and causal selections to the tiled torch path."""

from functools import partial

import torch

from nano import pack_rows, unpack_rows
from qualify_ops import native, same, timing
from qualify_selection import reference


def scores(q, w, keys):
    return ((q @ keys.T).relu_() * w[..., None]).sum(1)


def tiled(q, w, packed, tile):
    keys = native.unpack_index(packed)
    rows = len(q)
    out = []
    for start in range(0, rows, tile):
        stop = min(start + tile, rows)
        length = len(keys) - rows + stop
        rank = scores(q[start:stop], w[start:stop], keys[:length])
        out.append(native.select_prefix(rank))
    return torch.cat(out)


@torch.inference_mode()
def main():
    torch.manual_seed(496)
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows, n, tile in (
            (1, 2049, 128),
            (4, 2050, 128),
            (256, 2303, 256),
            (127, 4097, 128),
            (256, 8192, 128),
            (65, 8193, 64),
            (4, 32768, 64),
            (256, 32768, 64),
            (255, 65536, 64),
            (64, 65537, 32),
            (33, 196608, 32),
            (17, 196609, 16),
            (4, 400000, 16),
            (16, 400001, 16),
            (16, 1048576, 16),
        ):
            raw = torch.randn(n, 128, device="cuda", dtype=torch.bfloat16)
            packed = pack_rows(raw, 1e-10)
            keys = native.unpack_index(packed)
            q = torch.randn(rows * 4, 128, device="cuda", dtype=torch.bfloat16)
            rounded = native.round_query(q.view(rows, 512))
            q = unpack_rows(pack_rows(q, 1e-10), 128).view(rows, 4, 128)
            same((rows, n, "query"), rounded, q)
            w = torch.randn(rows, 4, device="cuda")
            for start in range(0, rows, tile):
                stop = min(start + tile, rows)
                end = n - rows + stop
                ref = scores(q[start:stop], w[start:stop], keys[:end])
                actual = native.rank_index(
                    q[start:stop], w[start:stop], packed[:end], stop - start, True
                )
                same((rows, n, start, "scores"), actual, ref)
            if n - rows >= 2048:
                ref = tiled(q, w, packed, tile)
            else:
                ref = reference(scores(q, w, keys))
            actual = native.rank_index(q, w, packed, rows, False)
            same((rows, n, "positions"), actual, ref)
            if rows == 4:
                for active in (1, 2, 3):
                    expected = reference(scores(q, w, keys)[:active])
                    same(
                        (n, active),
                        native.rank_index(q, w, packed, active, False),
                        expected,
                    )
            if n in (32768, 400000, 400001, 1048576):
                print(
                    rows,
                    n,
                    "torch us",
                    timing(partial(tiled, q, w, packed, tile)),
                    "native us",
                    timing(partial(native.rank_index, q, w, packed, rows, False)),
                    flush=True,
                )
        for call in (
            partial(native.round_query, q),
            partial(native.round_query, raw[:1]),
            partial(native.rank_index, q, w, packed, 0, False),
            partial(native.rank_index, q, w, packed, rows - 1, False),
            partial(native.rank_index, q, w[:1], packed, rows, False),
            partial(native.rank_index, q, w, packed[:2048], rows, False),
            partial(native.rank_index, q.double(), w, packed, rows, False),
            partial(
                native.rank_index,
                q.repeat(2, 1, 1),
                w.repeat(2, 1),
                packed,
                rows * 2,
                True,
            ),
        ):
            try:
                call()
            except RuntimeError as exc:
                if "invalid Nano" not in str(exc):
                    raise
            else:
                raise AssertionError("malformed input accepted")
        print(
            "cuBLAS",
            native.blas_version(),
            "scores and positions matched, 8 invalid inputs rejected",
        )


if __name__ == "__main__":
    main()
