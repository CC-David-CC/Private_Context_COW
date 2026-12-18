"""Real Nano state geometry on CPU with synthetic contents, no model execution."""

from types import SimpleNamespace

import torch

from continuation import Image, Session, storage_bytes

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def geometry(capacity):
    blocks = [
        SimpleNamespace(layer=i, kind=k) for i, k in enumerate(PATTERN) if k in "M*"
    ]
    cache = {}
    for b in blocks:
        if b.kind == "M":
            cache[b.layer] = (
                torch.zeros(3, 16896, dtype=torch.bfloat16),
                torch.zeros(24, 64, 128),
            )
        else:
            cache[b.layer] = tuple(
                torch.zeros(capacity, d, dtype=torch.uint8) for d in (528, 132)
            )
    # Stride-zero view supplies weight dimensions. No embedding or head is loaded.
    shape = torch.zeros(1, dtype=torch.bfloat16).expand(262144, 3072)
    model = SimpleNamespace(
        blocks=blocks,
        capacity=capacity,
        cache=cache,
        embed=shape,
        out=shape,
        staging=None,
        reset=lambda: None,
    )
    draft = SimpleNamespace(
        target=model,
        cache={
            -1: (
                torch.zeros(capacity, 512, dtype=torch.bfloat16),
                torch.zeros(capacity, 132, dtype=torch.uint8),
            )
        },
    )
    return Session(model, draft, "b" * 64)


def test_full_geometry():
    torch.set_num_threads(2)
    s = geometry(32768)
    n = 32767
    s.model.position = n
    s.draft.position = n - 1
    s.model.hidden = torch.arange(3072, dtype=torch.bfloat16).unsqueeze(0)
    ids = tuple(range(n))
    for i, (_, tensor, _) in enumerate(s.components(n)):
        tensor.fill_(i + 1)
    parent = s._capture(ids, torch.arange(262144, dtype=torch.float32))
    expected = (
        32 * (3 * 16896 * 2 + 24 * 64 * 128 * 4)
        + 8 * 660 * n
        + 1156 * (n - 1)
        + 6144
        + 262144 * 4
    )
    assert storage_bytes(parent, parent.fork()) == {"private": 0, "shared": expected}
    s.restore(parent, ids)
    for _, t, rows in s.components(n):
        if rows is None:
            t.zero_()
        else:
            t[rows].fill_(23)
    s.model.position += 1
    s.draft.position += 1
    child = s._capture(ids + (11,), torch.zeros(262144))
    shared = (n // 64) * 64 * 8 * 660 + ((n - 1) // 64) * 64 * 1156
    footprint = storage_bytes(parent, child)
    assert footprint == {"private": 2 * (expected - shared) + 6436, "shared": shared}
    data = parent.dumps()
    print(
        "synthetic Nano layout, bytes",
        dict(parent=expected, serialized=len(data), **footprint),
    )
    restored = Image.loads(data, s, ids)
    s.restore(restored, ids)
    for i, (_, t, rows) in enumerate(s.components(n)):
        assert torch.all(t[:rows] == i + 1)
    assert torch.equal(parent.logits, s.logits)
    assert torch.equal(
        s.model.hidden, torch.arange(3072, dtype=torch.bfloat16).unsqueeze(0)
    )


def test_long_checkpoint_crosses_signed_32_bit_offset():
    from continuation import _descriptors

    with torch.device("meta"):
        session = geometry(1048576)
    for n in (400000, 409568, 409600, 524288, 1048544, 1048576):
        size = sum(
            torch.Size(shape).numel() * dtype.itemsize
            for _, shape, dtype in _descriptors(session, n)
        )
        assert (
            size
            == 32 * (3 * 16896 * 2 + 24 * 64 * 128 * 4)
            + 5280 * n
            + 1156 * (n - 1)
            + 6144
            + 262144 * 4
        )
        assert size > 2**31


def test_resident_rehash_and_bulk_transfer_are_independent_of_append_history():
    import hashlib

    torch.set_num_threads(2)
    s = geometry(300)
    ids = tuple(range(259))
    logits = torch.arange(262144, dtype=torch.float32)
    s.model.hidden = torch.arange(3072, dtype=torch.bfloat16).unsqueeze(0)
    for i, (_, tensor, _) in enumerate(s.components(len(ids))):
        tensor.fill_(i + 1)
    for n in (67, 128, 259):
        s.model.position = n
        s.draft.position = n - 1
        s.current = s._capture(ids[:n], logits)
    image = s.current
    assert len(image) > 16 << 20
    assert [len(t) for t in image._parts["5/kv"]] == [64, 64, 128, 3]
    encoded = image.dumps()
    # The disk representation still consists of the logical 64-row pages
    # in canonical order followed by the ordinary SHA-256 trailer.
    check = hashlib.sha256(image._header)
    for _, t in image._items():
        check.update(memoryview(t.view(torch.uint8).numpy()))
    assert encoded[-32:] == check.digest()
    restored = Image.loads(encoded, s, ids)
    assert [len(t) for t in restored._parts["5/kv"]] == [256, 3]
    expected = image.identity
    assert restored.identity == expected
    assert restored.dumps() == encoded
    # Simulate silent mutation of each class of live memory. An old
    # digest cached by object identity would miss these corruptions.
    for key in (
        "logits",
        "hidden",
        "0/conv",
        "0/state",
        "5/kv",
        "5/index",
        "draft/kv",
        "draft/index",
    ):
        part = restored._parts[key]
        for run in part if isinstance(part, tuple) else [part]:
            byte = run.view(torch.uint8).flatten()[-1]
            byte.bitwise_xor_(1)
            assert restored.identity != expected
            byte.bitwise_xor_(1)
    assert restored.identity == expected
