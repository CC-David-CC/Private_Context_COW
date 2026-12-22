"""CPU checks for Strata ranges. See build_strata.sh --test for CUDA controls."""

from types import SimpleNamespace

import pytest

from strata_release import WorkspaceOps, plan, ranges


def test_independent_blas_owners():
    module = SimpleNamespace(GraphDense=object, route=object(), dense=object())
    target, draft = WorkspaceOps(module), WorkspaceOps(module)
    assert target.dense is not draft.dense
    assert target.dense is not module.dense
    assert target.route is draft.route is module.route
    with pytest.raises(AttributeError):
        _ = target.missing


def test_expert_order_and_scale_units():
    rows = {}
    for expert in (10, 2, 0, 1):
        for projection in (2, 1):
            key = f"layers.5.experts.{expert}.w{projection}.weight"
            rows[key] = ("U8", [4096, 384], "x.safetensors", 200, 1572864)
            rows[key + "_scale"] = ("U8", [4096, 24], "x.safetensors", 100, 98304)
    rows["q.weight"] = ("BF16", [2, 32], "x.safetensors", 0, 128)
    rows["q.qscale_weight"] = ("F32", [2, 1], "x.safetensors", 128, 8)
    lines = plan(rows).splitlines()
    assert lines[0] == "strata-nano-ranges-v1"
    assert len(lines) == len(rows) + 1
    grouped = [line.split() for line in lines[1:17]]
    for i, (projection, suffix) in enumerate(
        ((1, "weight"), (1, "weight_scale"), (2, "weight"), (2, "weight_scale"))
    ):
        block = grouped[4 * i : 4 * i + 4]
        assert [line[0] for line in block] == [
            f"layers.5.experts.{expert}.w{projection}.{suffix}"
            for expert in (0, 1, 2, 10)
        ]
        for line in block:
            if suffix == "weight":
                assert line[2] == "MXFP4_PAIR" and line[-3:] == [
                    "1",
                    "32",
                    line[0] + "_scale",
                ]
            else:
                assert line[2] == "E8M0" and line[-3:] == ["0", "0", "-"]
    assert (
        lines[-1]
        == "q.weight device MX_BF16 x.safetensors 0 2 2 32 1 32 q.qscale_weight"
    )


def test_reject_unpinned_inventory(tmp_path):
    file = tmp_path / "x.safetensors"
    release = SimpleNamespace(shards=[file.name])
    for size, reason in [(2, "shard ranges"), (100_000_001, "header length")]:
        file.write_bytes(size.to_bytes(8, "little") + b"{}")
        with pytest.raises(ValueError, match=reason):
            ranges(tmp_path, release)
