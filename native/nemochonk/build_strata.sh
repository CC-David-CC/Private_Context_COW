#!/usr/bin/env bash
# Build the optional Linux SM120 loader with the runner's Python and torch headers.
set -eu
cd "$(dirname "$0")"
python_bin=${PYTHON:-python3}
cuda=${CUDA_HOME:-/usr/local/cuda}
inc=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("include"))')
torch_inc=$("$python_bin" -c 'import torch; print(torch.__path__[0]+"/include")')
core=../../src/core
"$cuda/bin/nvcc" -std=c++20 -arch=sm_120 -shared --cudart shared -Xcompiler=-fPIC,-fvisibility=hidden \
    -I../../include -I"$inc" -I"$torch_inc" -Xlinker -rpath -Xlinker "$cuda/lib64" \
    strata_weights.cpp "$core"/{device.cu,checkpoint_weights.cpp,conversation_memory.cpp} -o _nano_strata.so
if [[ ${1:-} == --test ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    "$python_bin" -c 'import sys; sys.stdout.buffer.write(bytes(range(256)))' >"$tmp/fixture.safetensors"
    "$cuda/bin/nvcc" -std=c++20 -arch=sm_120 -I../../include strata_ranges_test.cpp \
        "$core"/{device.cu,checkpoint_weights.cpp,conversation_memory.cpp} -o "$tmp/ranges_test"
    "$tmp/ranges_test" "$tmp"
fi
