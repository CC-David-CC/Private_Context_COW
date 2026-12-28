"""Run upstream's allocation-failure test against the original and PCC Qwen4 headers."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native.qwen4_q4.cache_overlay import HEADER, ORIGINAL, prepare


TEST_SHA256 = "7687a292ba2c799cc05d16c1eddf448361af45eb1ec6d5bd341116cce12b4027"
FIXED_SHA256 = "3c688276f9c7ea017609d90fab9c5f988b74b12d1d489c210a694533b6187dae"


def same(path, pin):
    if sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f"Source hash mismatch for {path.name}")


def qualify(engine, released, cxx):
    inc = engine / "include"
    test = released / "src/core/conversation_cache_publication_test.cpp"
    same(test, TEST_SHA256)
    same(inc / HEADER, ORIGINAL)
    with tempfile.TemporaryDirectory(prefix="q4-cache-") as tmp:
        out = Path(tmp)
        folder = out / "include"
        header = prepare(inc, folder)
        same(header, FIXED_SHA256)
        mtime = header.stat().st_mtime_ns
        if prepare(inc, folder).stat().st_mtime_ns != mtime:
            raise RuntimeError("Repeated configuration rewrote the overlay")
        for mode, includes in (("original", [inc]), ("fixed", [folder, inc])):
            binary = out / mode
            subprocess.run([cxx, "-O1", "-std=c++20", *("-I"+str(p) for p in includes),
                            str(test), "-o", str(binary)], check=True, timeout=120)
            probe = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
            print(mode, probe.stdout.rstrip(), flush=True)
            if mode == "original":
                if probe.returncode != 1 or "allocation failure" not in probe.stdout:
                    raise RuntimeError("The original failure was not reproduced. Check the allocator.")
            elif probe.returncode or "all consistent: PASS" not in probe.stdout:
                raise RuntimeError(f"Cache publication failed with status {probe.returncode}")
        same(inc / HEADER, ORIGINAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pinned_engine", type=Path)
    parser.add_argument("v0237_engine", type=Path)
    parser.add_argument("--cxx", default="c++")
    args = parser.parse_args()
    qualify(args.pinned_engine, args.v0237_engine, args.cxx)
