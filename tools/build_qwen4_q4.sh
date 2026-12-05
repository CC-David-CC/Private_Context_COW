#!/usr/bin/env bash
# Build PCC's Qwen4 Q4 worker for an Ada GPU. CUDACXX selects the CUDA toolkit.
set -euo pipefail
build_dir=$(realpath -m "${1:-build-qwen4-q4}")
pcc_source=$(cd "$(dirname "$0")/../native/qwen4_q4" && pwd)
revision=209be8e612f987e3f1ccb76f74e2dd16368106eb
mkdir -p "$build_dir"
if [[ -n ${PCC_STRATA_CHECKOUT:-} ]]; then
    source_dir=$(realpath "$PCC_STRATA_CHECKOUT")
else
    source_dir="$build_dir/deps/Strata"
    if [[ ! -e "$source_dir/.git" ]]; then
        git init --quiet "$source_dir"
    fi
    if ! git -C "$source_dir" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$source_dir" fetch --quiet --depth=1 https://github.com/Niko1221/Strata.git "$revision"
    fi
    git -C "$source_dir" checkout --quiet --detach "$revision"
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]] ||
   ! git -C "$source_dir" diff --quiet HEAD -- engine; then
    echo "PCC Q4 needs the unmodified Strata engine at $revision" >&2
    exit 1
fi
cmake -S "$source_dir/engine" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF \
    -DPCC_Q4_SOURCE_DIR="$pcc_source" -DCMAKE_PROJECT_INCLUDE="$pcc_source/register.cmake"
cmake --build "$build_dir" --target pcc-qwen4-q4 --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
