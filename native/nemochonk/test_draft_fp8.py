from types import SimpleNamespace

import pytest
import torch

import nano_draft_fp8 as fp
import profile_nano
from pack_reconstruction import expand


class Fixture:
    def __init__(self, codes, scale):
        self.codes, self.scale = codes, scale
        self.tiled = False

    def tile(self):
        self.tiled = True


def test_four_copies_keep_bf16_and_scales(monkeypatch):
    source = torch.arange(16).repeat(2, 2).bfloat16()
    source[0, 0] = -0.0
    shapes = dict.fromkeys(fp.MATRICES, (2, 32))
    monkeypatch.setattr(fp, "MATRICES", shapes)
    seen = []

    def read(name):
        seen.append(name)
        return torch.full((2, 1), 0.125)

    release = SimpleNamespace(read=read)
    block = SimpleNamespace(
        layer=-1, packed={}, mx=set(shapes), w=dict.fromkeys(shapes, source)
    )
    scaled = fp.build(block, release, Fixture)
    assert scaled.w is block.w and not block.packed
    assert set(scaled.packed) == set(shapes)
    assert seen == [
        "mtp_layers.0." + k.removesuffix(".weight") + ".qscale_weight" for k in shapes
    ]
    for p in scaled.packed.values():
        assert p.tiled
        assert torch.equal(
            expand(p.codes, p.scale).view(torch.int16), source.view(torch.int16)
        )
    with pytest.raises(ValueError, match="fresh"):
        fp.build(scaled, release, Fixture)
    block.layer = 1
    with pytest.raises(ValueError, match="fresh"):
        fp.build(block, release, Fixture)


def test_reject_changed_weights():
    with pytest.raises(ValueError, match="bitwise"):
        fp.checked_codes(
            torch.full((2, 32), 1.03125, dtype=torch.bfloat16), torch.ones(2, 1)
        )


@pytest.mark.parametrize("layout", [None, "lookup12", "lookup12-long"])
def test_only_approved_graph_layout(monkeypatch, layout):
    for k, v in {
        "MATH": "exact",
        "DRAFT_HEAD": "int8-64k",
        "DRAFT_SCALES": "/weights",
        "RECONSTRUCTION": "payload",
    }.items():
        monkeypatch.setenv("PCC_NANO_" + k, v)
    if layout is None:
        monkeypatch.delenv("PCC_NANO_OUTPUT_LAYOUT", raising=False)
    else:
        monkeypatch.setenv("PCC_NANO_OUTPUT_LAYOUT", layout)
    with pytest.raises(ValueError, match="SCALES"):
        profile_nano.math_mode("strata-humming")
