"""Checkpoint identities must distinguish the arithmetic and exact source files."""

import sys
from types import SimpleNamespace

import pytest

import profile_nano


def test_execution_binds_runtime(tmp_path, monkeypatch):
    root = tmp_path / "weights"
    root.mkdir()
    for i in range(1, 5):
        (root / f"consolidated-{i:05d}-of-00004.safetensors").write_bytes(bytes([i]))
    for filename in (
        "params.json",
        "tekken.json",
        "consolidated.safetensors.index.json",
    ):
        (root / filename).write_bytes(b"{}")
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="fixture"))
    monkeypatch.setattr(profile_nano.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        profile_nano.torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(
            name="mock", major=12, minor=0, multi_processor_count=1
        ),
    )
    monkeypatch.setattr(
        profile_nano.subprocess, "check_output", lambda *a, **k: "fixture"
    )
    module = tmp_path / "module.so"
    module.write_bytes(b"stub")
    original = profile_nano.digest
    release, identity = profile_nano.identities(root, module, 32768)
    triton_release, triton_id = profile_nano.identities(root, "triton", 32768)
    assert release == triton_release and identity != triton_id
    assert profile_nano.execution_id(root, "triton", 32768) == triton_id
    graph_release, graph_id = profile_nano.identities(root, "graph", 32768)
    wide_id = profile_nano.execution_id(root, "wide", 32768)

    def strata_id(binary, version=1, *, profile="strata", humming="0.1.20"):
        with monkeypatch.context() as m:
            m.setitem(
                sys.modules,
                "_nano_strata",
                SimpleNamespace(blas_version=lambda: version),
            )
            m.setattr(
                profile_nano,
                "digest",
                lambda path: (
                    binary if path.name == "_nano_strata.so" else original(path)
                ),
            )
            m.setitem(sys.modules, "humming", SimpleNamespace(__version__=humming))
            return profile_nano.execution_id(root, profile, 32768)

    assert strata_id("a" * 64) not in (wide_id, strata_id("b" * 64))
    assert strata_id("a" * 64) != strata_id("a" * 64, 2)
    fast = strata_id("a" * 64, profile="strata-humming")
    assert fast != strata_id("a" * 64)
    with monkeypatch.context() as m:
        import nano_qualification

        m.setitem(
            sys.modules,
            "reconstruction",
            SimpleNamespace(
                PAYLOAD="fixture", location=lambda: None, verify_base=lambda _: None
            ),
        )
        m.setenv("PCC_NANO_RECONSTRUCTION", "fixture")
        m.delenv("PCC_NANO_QUALIFICATION", raising=False)
        seen = []
        for mode in ("fast90", "fast95", "exact"):
            m.setenv("PCC_NANO_MATH", mode)
            with pytest.raises(ValueError, match="missing PCC_NANO_QUALIFICATION"):
                strata_id("a" * 64, profile="strata-humming")
            with m.context() as stub:
                stub.setattr(
                    nano_qualification,
                    "require_qualification",
                    lambda name, profile, capacity: seen.append((name, profile)),
                )
                identity_seen = strata_id("a" * 64, profile="strata-humming")
                assert seen[-1] == (mode, identity_seen)
                if mode == "exact":
                    stub.setenv("PCC_NANO_DRAFT_HEAD", "int8")
                    other = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, other)
                    assert other != identity_seen
                    stub.setenv("PCC_NANO_INT8_RECONSTRUCTION", "/fixture")
                    bundled = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, bundled)
                    assert bundled not in {identity_seen, other}
                    stub.setenv("PCC_NANO_DRAFT_HEAD", "int8-64k")
                    limited = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, limited)
                    assert limited not in {identity_seen, other, bundled}
                    stub.setenv("PCC_NANO_OUTPUT_LAYOUT", "planes12")
                    packed = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, packed)
                    assert packed not in {identity_seen, other, bundled, limited}
                    stub.setenv("PCC_NANO_OUTPUT_LAYOUT", "lookup12")
                    lookup = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, lookup)
                    assert lookup not in {
                        identity_seen,
                        other,
                        bundled,
                        limited,
                        packed,
                    }
                    stub.setenv("PCC_NANO_OUTPUT_LAYOUT", "lookup12-long")
                    extended = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, extended)
                    assert extended not in {
                        identity_seen,
                        other,
                        bundled,
                        limited,
                        packed,
                        lookup,
                    }
                    stub.setenv("PCC_NANO_OUTPUT_LAYOUT", "lookup12-index")
                    indexed = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, indexed)
                    stub.setenv("PCC_NANO_DRAFT_SCALES", str(root))
                    compact = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, compact) and compact != indexed
                    stub.setenv("PCC_NANO_DRAFT_GRAPH", "1")
                    replayed = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, replayed) and replayed not in {
                        compact,
                        indexed,
                    }
                    stub.setenv("PCC_NANO_DEVICE_WINDOW", "1")
                    pipeline = strata_id("a" * 64, profile="strata-humming")
                    assert seen.pop() == (mode, pipeline) and pipeline != replayed
                    stub.delenv("PCC_NANO_DEVICE_WINDOW")
                    stub.delenv("PCC_NANO_DRAFT_GRAPH")
                    for invalid in ("", ".", str(root.parent)):
                        stub.setenv("PCC_NANO_DRAFT_SCALES", invalid)
                        with pytest.raises(
                            ValueError, match="absolute model directory"
                        ):
                            strata_id("a" * 64, profile="strata-humming")
                    assert indexed not in {
                        extended,
                        lookup,
                        packed,
                        identity_seen,
                        limited,
                        other,
                        bundled,
                    }
        assert len({profile for _, profile in seen}) == 3
    assert fast != strata_id("b" * 64, profile="strata-humming")
    with pytest.raises(ValueError, match="0.1.20"):
        strata_id("a" * 64, profile="strata-humming", humming="0.1.19")
    assert wide_id not in (identity, triton_id, graph_id)
    assert graph_release == release and graph_id not in (triton_id, identity)
    assert profile_nano.execution_id(root, "graph", 409600) != graph_id
    monkeypatch.setattr(
        profile_nano,
        "digest",
        lambda path: "0" * 64 if path.name == "nano_graph.py" else original(path),
    )
    assert profile_nano.execution_id(root, "graph", 32768) != graph_id
    assert profile_nano.execution_id(root, "wide", 32768) != wide_id
    assert profile_nano.execution_id(root, "triton", 32768) == triton_id
    for filename in (
        "nano_gdp.py",
        "experts.py",
        "nano_sparse.py",
        "continuation.py",
        "mtp.py",
    ):

        def changed(path, name=filename):
            return "0" * 64 if path.name == name else original(path)

        monkeypatch.setattr(profile_nano, "digest", changed)
        assert profile_nano.execution_id(root, "triton", 32768) != triton_id
