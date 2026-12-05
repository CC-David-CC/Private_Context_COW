"""Run PCC's native Qwen4 UD-Q4_K_XL worker using a local packed model bundle."""
import argparse
import os
from pathlib import Path


def worker_command(worker, bundle, capacity, repeats, depth):
    model = bundle / "model"
    trunk = model / "trunk40.gguf"
    args = [worker, "--serve", "--pack", model / "pack", "--native", trunk,
            "--native-dense-gguf", trunk, "--ple-gguf", bundle / "engram" / "BF16.gguf",
            "--ple-io", "mmap", "--expert-profile", model / "profile.bin", "--expert-cache", "auto",
            "--prefill", "auto", "--kv", "int8", "--kv-resident", "20480", "--max-context", str(capacity),
            "--suffix-draft", "0", "--lookup-max-t", "0", "--spec", str(max(2, depth + 1)),
            "--pool-workers", "4", "--vram-reserve-mib", "512", "--conversation-cache-mib", "0"]
    if repeats:
        args += ["--loop-adapter", bundle / "adapter" / "Qwen4-35B-A3B-Loop.safetensors",
                 "--loop-passes", str(repeats + 1), "--loop-coda", "universal",
                 "--loop-cd-think-ids", "248068", "248069"]
    if depth:
        args += ["--mtp", model / "mtp-rt", "--mtp-max-t", str(depth + 1), "--spec-min-p", "0.5"]
    return [os.fspath(arg) for arg in args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=400000)
    parser.add_argument("--loop-repeats", type=int, choices=(0, 1, 2), default=1)
    parser.add_argument("--mtp-depth", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    if args.capacity < 1:
        parser.error("--capacity must be positive")
    command = worker_command(args.worker.resolve(strict=True), args.bundle.resolve(strict=True),
                             args.capacity, args.loop_repeats, args.mtp_depth)
    os.environ.setdefault("STRATA_ROUTE_TAIL_SKIP", "0")
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
