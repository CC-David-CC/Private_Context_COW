"""Compare native MQA partitions, cache bytes and final outputs with the tiled path."""

from functools import partial

import torch

import _nano_strata as native  # isort: skip
from nano import pack_rows
from nano_sparse import _merge, _partial, attend, unpack_index, write_index
from qualify_ops import same, timing


def bf(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


def cache_check():
    for n in (1, 3, 4, 256, 16385):
        raw = bf(n, 512)
        raw[0, :128] = 0
        raw[0, 128:256] = 448
        raw[0, 256:384] = -449
        raw[0, 384:] = 0.015625
        cache = torch.full((n + 2, 528), 17, device="cuda", dtype=torch.uint8)
        native.write_kv(raw, cache[1:-1])
        same(("kv", n), cache[1:-1], pack_rows(raw))
        key = bf(n, 128)
        key[0] = 1
        w, b = bf(128), bf(128)
        index = torch.full((n + 2, 132), 17, device="cuda", dtype=torch.uint8)
        expected = index.clone()
        native.write_index(key, w, b, index[1:-1])
        write_index(key, w, b, expected[1:-1])
        same(("index", n), index, expected)
        same(("unpack", n), native.unpack_index(index[1:-1]), unpack_index(index[1:-1]))
        if not (cache[[0, -1]] == 17).all():
            raise AssertionError("cache write out of bounds")
    print("cache bytes and expanded index matched", flush=True)


def check_layouts():
    raw = bf(1, 512)
    q = bf(1, 16, 256)
    ids = torch.zeros((1, 128), dtype=torch.int32, device="cuda")
    guard = torch.full((529,), 17, dtype=torch.uint8, device="cuda")
    kv = guard[:528].view(1, 528)
    key = guard[:132].view(1, 132)
    w = bf(128)
    cases = (
        (native.attend, q.float(), kv, ids),
        (native.attend, q, kv, ids.long()),
        (native.attend, q, kv, ids[:, :-1]),
        (native.attend, q, kv, ids.repeat(1, 17)),
        (native.attend, q.repeat(257, 1, 1), kv, ids.repeat(257, 1)),
        (native.attend, q, key, ids),
        (native.attend, q, raw[:, :-1], ids),
        (native.unpack_index, guard[1:133].view(1, 132)),
        (native.write_kv, raw, guard[1:].view(1, 528)),
        (native.write_kv, raw.repeat(2, 1), kv),
        (native.write_index, raw[:, :128], w[:-1], w, key),
        (native.write_index, raw[:, :128], w, w, kv),
    )
    for fn, *args in cases:
        try:
            fn(*args)
        except RuntimeError as exc:
            if "invalid Nano" not in str(exc):
                raise
        else:
            raise AssertionError(f"{fn.__name__} accepted malformed input")
    if not (guard == 17).all():
        raise AssertionError("rejected write modified cache")
    print(len(cases), "invalid layouts rejected", flush=True)


def check(cache, rows, splits):
    packed = cache.dtype == torch.uint8
    q = bf(rows, 16, 256)
    ids = torch.randint(
        len(cache), (rows, 128 * splits), device="cuda", dtype=torch.int32
    )
    ids[:, ::17] = -1
    ids[:, ::23] = len(cache)
    if rows > 1:
        ids[0] = -1
        ids[-1, :2] = len(cache) - 1
    out, parts, lse = native.attention_parts(q, cache, ids)
    a, b, y = (torch.empty_like(t) for t in (parts, lse, out))
    _partial[(rows, splits)](
        q, cache, ids, a, b, len(cache), splits, packed, num_stages=1
    )
    _merge[(rows, 2)](a, b, y, splits)
    for label, actual, expected in (
        ("parts", parts, a),
        ("lse", lse, b),
        ("output", out, y),
    ):
        same((packed, rows, splits, label), actual, expected)
    if splits == 16 and rows in (1, 4, 256):
        print(
            "microseconds",
            packed,
            rows,
            "Triton",
            timing(partial(attend, q, cache, ids)),
            "CUDA",
            timing(partial(native.attend, q, cache, ids)),
            flush=True,
        )


@torch.inference_mode()
def main():
    torch.manual_seed(624)
    with torch.cuda.stream(torch.cuda.Stream()):
        cache_check()
        check_layouts()
        kv = bf(65536, 512)
        for cache in (kv, pack_rows(kv)):
            for splits in range(1, 17):
                check(cache, 4, splits)
            for n in (1, 2, 3, 256):
                check(cache, n, 16)
            print(cache.dtype, "exact parts, normalization and outputs", flush=True)


if __name__ == "__main__":
    main()
