"""Bind numerical checkpoints to the exact release files and execution environment."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identities(root, library, capacity):
    import triton

    folder = Path(__file__).parent
    files = [
        Path(root) / f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)
    ]
    files += [
        Path(root) / n
        for n in ("params.json", "tekken.json", "consolidated.safetensors.index.json")
    ]
    release_names = [f.name for f in files]
    files += [
        folder / n
        for n in (
            "nano.py",
            "nano_sparse.py",
            "nano_gdp.py",
            "experts.py",
            "mtp.py",
            "weights.py",
            "continuation.py",
        )
    ]
    if str(library) in ("graph", "wide", "strata", "strata-humming"):
        files.append(folder / "nano_graph.py")
    if str(library) in ("strata", "strata-humming"):
        files.extend([folder / "strata_release.py", folder / "_nano_strata.so"])
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    contract = {
        "files": {f.name: digest(f) for f in files},
        "cuda_module": str(library)
        if str(library) in ("triton", "graph", "wide", "strata", "strata-humming")
        else digest(library),
        "device": [gpu.name, gpu.major, gpu.minor, gpu.multi_processor_count],
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines(),
        "capacity": capacity,
        "matmul": torch.get_float32_matmul_precision(),
        "reduced_bf16": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "env": {
            name: os.getenv(name)
            for name in (
                "CUBLAS_WORKSPACE_CONFIG",
                "NVIDIA_TF32_OVERRIDE",
                "CUDA_VISIBLE_DEVICES",
            )
        },
    }

    def fingerprint(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

    if str(library) in ("strata", "strata-humming"):
        import _nano_strata

        contract["cublas"] = _nano_strata.blas_version()

    if str(library) == "strata-humming":
        import humming

        if humming.__version__ != "0.1.20":
            raise ValueError("strata-humming requires Humming 0.1.20")
        contract["humming"] = humming.__version__
        contract["files"]["fast_experts.py"] = digest(folder / "fast_experts.py")

    if "PCC_NANO_RECONSTRUCTION" in os.environ:
        if str(library) != "strata-humming":
            raise ValueError("Nano reconstruction requires strata-humming")
        from reconstruction import PAYLOAD, location, verify_base

        location()
        verify_base(contract["files"])
        contract["reconstruction"] = PAYLOAD
        for name in ("reconstruction.py", "pack_reconstruction.py"):
            contract["files"][name] = digest(folder / name)

    release = {name: contract["files"][name] for name in release_names}
    return fingerprint(release), fingerprint(contract)


def execution_id(root, library, capacity):
    return identities(root, library, capacity)[1]
