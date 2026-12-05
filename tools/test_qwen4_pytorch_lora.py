"""Exercise retry, data binding and corruption refusal on bounded PCC training fixtures."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from tools.pcc_native_training import sha256
from tools.qwen4_pytorch_lora import read_candidate, train


def refuses(call, error, message):
    try:
        call()
    except error as exc:
        if message not in str(exc):
            raise
    else:
        raise AssertionError(f"Expected refusal containing {message!r}")


def verify(features, jobs):
    saved = json.loads((jobs / "first.json").read_bytes())
    version = Path(saved["version"])
    value, _, first = read_candidate(version, saved["version_sha256"])
    output_before = sha256(first / "checkpoint.json")
    # Re-delivering the same completed request preserves both published artifacts.
    retry = train(
        features, first, version.parent, steps=1, seed=1729, learning_rate=0.002
    )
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
        read_candidate(local_version, local_sha, weights_only=True)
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
    print(
        json.dumps(
            dict(
                identical_retry=True,
                changed_seed_refused=True,
                reordered_data_refused=True,
                corrupted_moments_refused=True,
                corrupted_adapter_refused=True,
                incorrect_version_hash_refused=True,
                only_completed_state_published=True,
                serving_without_optimizer_verified=True,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("jobs", type=Path)
    args = parser.parse_args()
    verify(args.features, args.jobs)
