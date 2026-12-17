"""Checkpoint identities must distinguish the arithmetic and exact source files."""

import sys
from types import SimpleNamespace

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
