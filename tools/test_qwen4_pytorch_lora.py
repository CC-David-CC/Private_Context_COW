"""Exercise retry, data binding and corruption refusal on bounded PCC training fixtures."""

import argparse
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from tools.pcc_native_training import sha256
from tools.qwen4_pytorch_lora import load_candidate, read_candidate, train


def refuses(call, error, message):
    try:
        call()
    except error as exc:
        if message not in str(exc):
            raise
    else:
        raise AssertionError(f"Expected refusal containing {message!r}")


def durable_retry(features, first, versions):
    # Both directory entries can be visible after a writer died before fsync.
    sync = os.fsync
    synced = []
    parents = [first.parent, versions]

    def record_sync(fd):
        sync(fd)
        descriptor = os.fstat(fd)
        synced.extend(
            path for path in parents if os.path.samestat(path.stat(), descriptor)
        )

    with patch.object(os, "fsync", record_sync):
        retry = train(
            features, first, versions, steps=1, seed=1729, learning_rate=0.002
        )
    assert all(path in synced for path in parents)
    assert synced.index(first.parent) <= synced.index(versions)
    return retry


def interrupt_writer(features, first, version, boundary):
    sync = os.fsync
    directory = boundary.stat()
    versions = version.parent

    def interrupt(fd):
        published = first.is_dir() and (boundary != versions or version.is_file())
        if published and os.path.samestat(os.fstat(fd), directory):
            os.kill(os.getpid(), signal.SIGKILL)
        sync(fd)

    with patch.object(os, "fsync", interrupt):
        train(features, first, versions, steps=1, seed=1729, learning_rate=0.002)


def verify_process_death(features, jobs):
    clean = json.loads((jobs / "full.json").read_bytes())
    first_id = json.loads((jobs / "first.json").read_bytes())["candidate_sha256"]
    cases = []
    for boundary in ("jobs", "versions"):
        with tempfile.TemporaryDirectory(dir=jobs) as tmp:
            root = Path(tmp)
            parent, versions = root / "jobs", root / "versions"
            parent.mkdir(mode=0o700)
            versions.mkdir(mode=0o700)
            first = parent / "first"
            version = versions / (first_id + ".json")
            writer = multiprocessing.get_context("spawn").Process(
                target=interrupt_writer,
                args=(features, first, version, root / boundary),
            )
            writer.start()
            writer.join(120)
            if writer.is_alive():
                writer.kill()
                writer.join()
                raise TimeoutError(f"Writer did not reach {boundary} fsync")
            assert writer.exitcode == -signal.SIGKILL
            assert version.exists() == (boundary == "versions")
            assert not list(versions.glob(".pending-*.json"))
            state = sha256(first / "checkpoint.json")
            assert state == sha256(jobs / "first/checkpoint.json")
            retry = durable_retry(features, first, versions)
            assert (
                retry["completed_steps"] == 1
                and sha256(first / "checkpoint.json") == state
            )
            assert Path(retry["version"]) == version
            cmd = [
                sys.executable,
                "-m",
                "tools.qwen4_pytorch_lora",
                str(features),
                str(parent / "resumed"),
                str(versions),
                "--steps",
                "1",
                "--resume",
                str(version),
                "--resume-sha256",
                retry["version_sha256"],
            ]
            resumed = json.loads(subprocess.check_output(cmd, text=True))
            for key in ("candidate_sha256", "optimizer_sha256", "completed_steps"):
                assert resumed[key] == clean[key]
            assert resumed["metrics"]["updates"] == clean["metrics"]["updates"][1:]
            assert (
                resumed["metrics"]["holdout_after"] == clean["metrics"]["holdout_after"]
            )
            cases.append(boundary)
    print(json.dumps(dict(recovered_before_directory_fsync=cases)))


def verify(features, jobs):
    saved = json.loads((jobs / "first.json").read_bytes())
    version = Path(saved["version"])
    value, _, first = read_candidate(version, saved["version_sha256"])
    output_before = sha256(first / "checkpoint.json")
    retry = durable_retry(features, first, version.parent)
    assert retry["version_sha256"] == saved["version_sha256"]
    assert sha256(first / "checkpoint.json") == output_before
    with tempfile.TemporaryDirectory(dir=jobs) as tmp:
        root = Path(tmp)
        copied = root / "first"
        shutil.copytree(first, copied)
        local = dict(
            value,
            candidate_path=str(copied / "adapter_model.safetensors"),
            optimizer_state_path=str(copied / "optimizer.safetensors"),
        )
        local_version = root / (value["candidate_sha256"] + ".json")
        local_version.write_text(json.dumps(local))
        local_sha = sha256(local_version)
        parent = (local_version, local_sha)

        def next_step(source, seed=1729):
            return train(
                source,
                root / "out",
                root / "versions",
                steps=1,
                seed=seed,
                learning_rate=0.002,
                parent=parent,
            )

        refuses(
            lambda: read_candidate(local_version, "0" * 64),
            ValueError,
            "manifest digest",
        )
        refuses(
            lambda: next_step(features, seed=1730),
            ValueError,
            "same base, ordered data",
        )
        changed = root / "features"
        shutil.copytree(features, changed)
        manifest = json.loads((changed / "features.json").read_bytes())
        manifest["examples"].reverse()
        (changed / "features.json").write_text(json.dumps(manifest))
        refuses(lambda: next_step(changed), ValueError, "same base, ordered data")
        with (copied / "optimizer.safetensors").open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
        refuses(lambda: next_step(features), ValueError, "payload digest")
        assert not (root / "out").exists()
        # An explicitly selected serving adapter needs only the verified PEFT files.
        (copied / "optimizer.safetensors").unlink()
        selected = load_candidate(local_version, local_sha, weights_only=True)
        original = {k: v.clone() for k, v in selected.weights.items()}
        with (copied / "adapter_model.safetensors").open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
        refuses(
            lambda: read_candidate(local_version, local_sha, weights_only=True),
            ValueError,
            "payload digest",
        )
        assert all(weight.equal(original[k]) for k, weight in selected.weights.items())
    print(
        json.dumps(
            dict(
                identical_retry=True,
                retry_synced_both_directories=True,
                changed_seed_refused=True,
                reordered_data_refused=True,
                corrupted_moments_refused=True,
                corrupted_adapter_refused=True,
                incorrect_version_hash_refused=True,
                only_completed_state_published=True,
                serving_without_optimizer_verified=True,
                loaded_weights_retain_verified_bytes=True,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--crash-publication", action="store_true")
    args = parser.parse_args()
    if args.crash_publication:
        verify_process_death(args.features, args.jobs)
    else:
        verify(args.features, args.jobs)
