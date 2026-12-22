"""Bind numerical checkpoints to the exact release files and execution environment."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch


def install_draft(draft):
    from nano_shortlist import install

    if "PCC_NANO_DRAFT_SCALES" in os.environ:
        from nano_draft_fp8 import install as pack_draft

        pack_draft(draft, os.environ["PCC_NANO_DRAFT_SCALES"])
    if "PCC_NANO_DEVICE_WINDOW" in os.environ:
        from nano_device import install_scored

        scores = install_scored(draft)
    else:
        install(draft)
    layout = os.getenv("PCC_NANO_OUTPUT_LAYOUT")
    if layout is None:
        return
    if layout == "planes12":
        from nano_planes import install_windows
    elif layout == "lookup12":
        from nano_lookup import install_windows
    elif layout == "lookup12-long":
        from nano_lookup_long import install_windows
    elif layout == "lookup12-index":
        from nano_index import install_windows
    else:
        raise ValueError("unsupported packed layout")
    if "PCC_NANO_DRAFT_GRAPH" in os.environ:
        from nano_draft_graphs import attach, prepare

        # Finish all auxiliary captures before creating the target lookup windows.
        prepare(draft)
        install_windows(draft)
        attach(draft)
        if "PCC_NANO_DEVICE_WINDOW" in os.environ:
            from nano_device import Pipeline

            draft.pipeline = Pipeline(draft, scores)
    else:
        install_windows(draft)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def math_mode(library):
    mode = os.environ.get("PCC_NANO_MATH")
    head = os.getenv("PCC_NANO_DRAFT_HEAD")
    layout = os.environ.get("PCC_NANO_OUTPUT_LAYOUT")
    if layout is not None and (
        layout not in ("planes12", "lookup12", "lookup12-long", "lookup12-index")
        or head != "int8-64k"
        or mode != "exact"
    ):
        raise ValueError(
            "planes12, lookup12, lookup12-long or lookup12-index requires Exact with int8-64k"
        )
    if "PCC_NANO_DRAFT_SCALES" in os.environ and layout != "lookup12-index":
        raise ValueError("PCC_NANO_DRAFT_SCALES requires lookup12-index")
    if "PCC_NANO_DRAFT_GRAPH" in os.environ and (
        os.environ["PCC_NANO_DRAFT_GRAPH"] != "1"
        or "PCC_NANO_DRAFT_SCALES" not in os.environ
    ):
        raise ValueError("PCC_NANO_DRAFT_GRAPH requires 1 and draft scales")
    if "PCC_NANO_DEVICE_WINDOW" in os.environ and (
        os.environ["PCC_NANO_DEVICE_WINDOW"] != "1"
        or os.getenv("PCC_NANO_DRAFT_GRAPH") != "1"
    ):
        raise ValueError("PCC_NANO_DEVICE_WINDOW requires 1 and draft graph replay")
    supported = head in ("int8", "int8-64k")
    if "PCC_NANO_INT8_RECONSTRUCTION" in os.environ and not supported:
        raise ValueError(
            "PCC_NANO_INT8_RECONSTRUCTION requires PCC_NANO_DRAFT_HEAD=int8 or int8-64k"
        )
    if head is not None and (not supported or mode != "exact"):
        raise ValueError("INT8 draft selection requires PCC_NANO_MATH=exact")
    if mode is None:
        if "PCC_NANO_MIN_TOP1" in os.environ:
            raise ValueError("PCC_NANO_MIN_TOP1 requires PCC_NANO_MATH")
        return None
    if mode not in ("exact", "fast95", "fast90"):
        raise ValueError("PCC_NANO_MATH requires exact, fast95 or fast90")
    if str(library) != "strata-humming" or "PCC_NANO_RECONSTRUCTION" not in os.environ:
        raise ValueError("Nano math profiles require reconstruction and strata-humming")
    return mode


def identities(root, library, capacity, *, qualifying=False):
    mode = math_mode(library)
    if "PCC_NANO_DRAFT_SCALES" in os.environ:
        source = Path(os.environ["PCC_NANO_DRAFT_SCALES"])
        if not source.is_absolute() or source.resolve() != Path(root).resolve():
            raise ValueError(
                "draft scales must come from the same absolute model directory"
            )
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

    if mode:
        contract["math"] = mode
        if "PCC_NANO_DRAFT_SCALES" in os.environ:
            contract["draft_projections"] = "scaled-fp8-v1"
            contract["files"]["nano_draft_fp8.py"] = digest(
                folder / "nano_draft_fp8.py"
            )
        if "PCC_NANO_DRAFT_GRAPH" in os.environ:
            contract["draft_graph"] = "live-attention-v1"
            contract["files"]["nano_draft_graphs.py"] = digest(
                folder / "nano_draft_graphs.py"
            )
        if "PCC_NANO_DEVICE_WINDOW" in os.environ:
            contract["device_window"] = "verified-text-v1"
            contract["files"]["nano_device.py"] = digest(folder / "nano_device.py")
        if "PCC_NANO_OUTPUT_LAYOUT" in os.environ:
            contract["output_layout"] = os.environ["PCC_NANO_OUTPUT_LAYOUT"]
            packed_files = ["nano_planes.py", "roofline/bf16_planes.py"]
            if contract["output_layout"] in (
                "lookup12",
                "lookup12-long",
                "lookup12-index",
            ):
                packed_files.extend(["nano_lookup.py", "roofline/lut_planes.py"])
            if contract["output_layout"] in ("lookup12-long", "lookup12-index"):
                packed_files.append("nano_lookup_long.py")
            if contract["output_layout"] == "lookup12-index":
                packed_files.append("nano_index.py")
            for file in packed_files:
                contract["files"][file] = digest(folder / file)
        if "PCC_NANO_DRAFT_HEAD" in os.environ:
            contract["draft_head"] = os.environ["PCC_NANO_DRAFT_HEAD"]
            if contract["draft_head"] == "int8-64k":
                contract["files"]["nano_shortlist.py"] = digest(
                    folder / "nano_shortlist.py"
                )
            contract["files"]["nano_draft8.py"] = digest(folder / "nano_draft8.py")
            if "PCC_NANO_INT8_RECONSTRUCTION" in os.environ:
                from int8_companion import SHA256

                contract["draft_payload"] = SHA256
                contract["files"]["int8_companion.py"] = digest(
                    folder / "int8_companion.py"
                )
        for name in ("nano_speed.py", "nano_head.py"):
            contract["files"][name] = digest(folder / name)
    release = {name: contract["files"][name] for name in release_names}
    numerical = fingerprint(contract)
    if mode and not qualifying:
        from nano_qualification import require_qualification

        require_qualification(mode, numerical, capacity)
    return fingerprint(release), numerical


def execution_id(root, library, capacity):
    return identities(root, library, capacity)[1]
