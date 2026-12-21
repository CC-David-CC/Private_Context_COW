"""CPU contract checks for the optional draft file and offline alternatives."""

import hashlib
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

import int8_companion as companion
import nano_draft8
import pack_int8_draft as exporter
from profile_nano import math_mode
from qualify_eight_bit import encode


def test_file_gate(tmp_path, monkeypatch):
    path = tmp_path / "fixture"
    path.write_bytes(b"example")
    monkeypatch.setenv(companion.ENV, str(path))
    with pytest.raises(ValueError, match="absolute path"):
        companion.payload()
    monkeypatch.setattr(companion, "SIZE", 7)
    monkeypatch.setattr(companion, "SHA256", hashlib.sha256(b"example").hexdigest())
    assert companion.payload() == b"example"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        companion.payload()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(companion.ENV, path.name)
    with pytest.raises(ValueError, match="absolute path"):
        companion.payload()


def test_reject_wrong_tensors():
    tensors = {companion.CODES: torch.zeros(2, 32, dtype=torch.int8)}
    with pytest.raises(ValueError, match="inventory"):
        companion.unpack(save(tensors))
    tensors[companion.SCALES] = torch.ones(2)
    with pytest.raises(ValueError, match="layout"):
        companion.unpack(save(tensors))


def test_configuration(monkeypatch):
    monkeypatch.setenv("PCC_NANO_RECONSTRUCTION", "fixture")
    monkeypatch.setenv(companion.ENV, "fixture")
    monkeypatch.setenv("PCC_NANO_MATH", "exact")
    monkeypatch.delenv("PCC_NANO_DRAFT_HEAD", raising=False)
    with pytest.raises(ValueError, match="requires PCC_NANO_DRAFT_HEAD"):
        math_mode("strata-humming")
    monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", "int8")
    assert math_mode("strata-humming") == "exact"
    for mode in ("fast90", "fast95"):
        monkeypatch.setenv("PCC_NANO_MATH", mode)
        with pytest.raises(ValueError, match="requires PCC_NANO_MATH"):
            math_mode("strata-humming")


def test_load_only_private_draft(monkeypatch):
    weight = torch.ones(4, 8, dtype=torch.bfloat16)
    codes = torch.ones_like(weight, dtype=torch.int8)
    scales = torch.ones(len(weight))
    target = SimpleNamespace(
        position=0, math="exact", fast_head=None, out=weight, embed=None
    )
    draft = SimpleNamespace(position=0, target=target)
    monkeypatch.setenv(companion.ENV, "fixture")
    monkeypatch.setattr(companion, "payload", lambda: b"fixture")
    monkeypatch.setattr(companion, "unpack", lambda _: (codes, scales))
    monkeypatch.setattr(nano_draft8, "reserve", lambda: None)
    monkeypatch.setattr(nano_draft8, "DraftGraphs", lambda d: d.target.fast_head)
    nano_draft8.install(draft)
    assert target.fast_head is None and target.out is weight
    assert draft.accelerator is draft.proposal_head
    assert draft.proposal_head.codes is codes and draft.proposal_head.scale is scales
    with pytest.raises(ValueError, match="target output"):
        companion.Prepacked(weight.float())


def test_exporter_rejects_different_base_and_clobber(tmp_path):
    original = tmp_path / exporter.SHARD
    original.write_bytes(b"not the base")
    with pytest.raises(FileExistsError):
        exporter.build(tmp_path, original, "cpu")
    out = tmp_path / "draft.safetensors"
    with pytest.raises(ValueError, match="original Mistral"):
        exporter.build(tmp_path, out, "cpu")
    assert original.read_bytes() == b"not the base" and not out.exists()


def test_cpu_matches_cuda_scalar_reciprocal():
    w = torch.tensor([[0, 0, 0], [175, -175, 87.5]], dtype=torch.bfloat16)
    out = exporter.cpu_tensors(w)
    assert out[companion.SCALES].tolist() == [
        1.0,
        (torch.tensor(175.0) * (1 / 127)).item(),
    ]
    assert out[companion.CODES].tolist() == [[0, 0, 0], [127, -127, 64]]


def test_block_rounding():
    w = torch.zeros(2, 64)
    w[0, :5] = torch.tensor([127, -127, 0.5, -0.5, 1.5])
    w[0, -1] = 254
    codes, scales = encode(w, "q8_block")
    assert scales.dtype == torch.float16
    assert scales.tolist() == [[1, 2], [0, 0]]
    assert codes[0, :5].tolist() == [127, -127, 1, -1, 2]
    assert codes[0, -1] == 127 and not codes[1].any()
    fp, exponents = encode(w, "mxfp8")
    assert exponents.dtype == torch.uint8
    assert exponents[0].tolist() == [126, 127]
    assert not fp[1].float().any()


@pytest.mark.parametrize("kind", ["fp8", "fp8_dot"])
def test_row_fp8(kind):
    codes, scale = encode(torch.tensor([[0.0, 0.0], [-224.0, 224.0]]), kind)
    assert scale.tolist() == [1, 0.5]
    assert codes.float().tolist() == [[0.0, 0.0], [-448.0, 448.0]]
    with pytest.raises(ValueError):
        encode(torch.ones(2, 32), "int4")
