"""CPU coverage of the compact target format and its opt-in boundary."""

import pytest
import torch

from pack_reconstruction import encode, expand, names


def test_scaled_round_trip():
    # One positive, one negative and two signed zeros per scale group.
    values = torch.tensor([0.0, -0.0, 1.25, -448.0] * 32).reshape(2, 64)
    scales = torch.tensor([[0.25, 0.5], [1.0, 2.0]])
    w = (values * scales.repeat_interleave(32, 1)).bfloat16()
    codes = encode(w, scales)
    assert codes.dtype == torch.uint8
    assert torch.equal(expand(codes, scales).view(torch.uint8), w.view(torch.uint8))
    assert codes.nbytes + scales.nbytes == w.nbytes * 9 // 16


@pytest.mark.parametrize("v", [0.0, -1.0, float("inf"), float("nan")])
def test_reject_invalid_scale(v):
    with pytest.raises(ValueError):
        encode(torch.ones(1, 32, dtype=torch.bfloat16), torch.full((1, 1), v))


def test_reject_invalid_layout():
    with pytest.raises(ValueError):
        encode(torch.ones(2, 65, dtype=torch.bfloat16), torch.ones(2, 2))
    with pytest.raises(ValueError):
        expand(torch.ones(1, 32, dtype=torch.uint8), torch.ones(1, 3))
    with pytest.raises(ValueError, match="Missing matrix"):
        names({"layers.0.test.qscale_weight"})
    with pytest.raises(ValueError, match="104"):
        names({"mtp_layers.0.test.qscale_weight", "mtp_layers.0.test.weight"})


def test_reject_wrong_artifact(monkeypatch, tmp_path):
    import reconstruction as rec

    path = tmp_path / "reconstruction.safetensors"
    path.write_bytes(b"123")
    for bad in ("relative", "", str(path)):
        monkeypatch.setenv(rec.ENV, bad)
        with pytest.raises(ValueError):
            rec.location()
    monkeypatch.setattr(rec, "FILE_BYTES", 3)
    with pytest.raises(ValueError, match="pinned"):
        rec.location()
    monkeypatch.setattr(rec, "PAYLOAD", rec.digest(path))
    assert rec.location() == path
    path.write_bytes(b"456")
    with pytest.raises(ValueError, match="pinned"):
        rec.location()
    with pytest.raises(ValueError, match="original"):
        rec.verify_base({})


def test_dispatch_only_small_batches():
    from nano import Block

    layer = object.__new__(Block)
    key = "example.weight"
    layer.mx = {key}
    layer.w = {key: torch.eye(2)}
    layer.ops = None
    layer.quantize = lambda x: x * 2
    layer.packed = {key: lambda x: x + 1}
    for count in (1, 2, 3, 4, 5, 16):
        x = torch.ones(count, 2)
        assert torch.equal(layer.linear(x, "example"), x * (3 if count <= 4 else 2))
