#!/usr/bin/env bash
# Build the optional Linux SM120 loader with the runner's Python and torch headers.
set -eu
cd "$(dirname "$0")"
python_bin=${PYTHON:-python3}
cuda=${CUDA_HOME:-/usr/local/cuda}
inc=$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("include"))')
torch_inc=$("$python_bin" -c 'import torch; print(torch.__path__[0]+"/include")')
torch_lib="$(dirname "$torch_inc")/lib"
core=../../src/core
"$cuda/bin/nvcc" -std=c++20 -gencode=arch=compute_120a,code=sm_120a -shared --cudart shared -Xcompiler=-fPIC,-fvisibility=hidden \
    -I../../include -I"$inc" -I"$torch_inc" -Xlinker -rpath -Xlinker "$cuda/lib64" \
    -L"$torch_lib" -Xlinker -rpath -Xlinker "$torch_lib" \
    strata_weights.cpp strata_bindings.cpp strata_ops.cu strata_gdp.cu strata_sparse.cu strata_select.cu "$core"/{device.cu,checkpoint_weights.cpp,conversation_memory.cpp} \
    -ltorch_python -ltorch_cpu -ltorch_cuda -L"$cuda/lib64" -lcublas -lc10_cuda -lc10 -o _nano_strata.so
if [[ ${1:-} == --test ]]; then
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    "$python_bin" -c 'import sys; sys.stdout.buffer.write(bytes(range(256)))' >"$tmp/fixture.safetensors"
    "$cuda/bin/nvcc" -std=c++20 -arch=sm_120 -I../../include strata_ranges_test.cpp \
        "$core"/{device.cu,checkpoint_weights.cpp,conversation_memory.cpp} -o "$tmp/ranges_test"
    "$tmp/ranges_test" "$tmp"
    "$python_bin" -B qualify_blas.py
fi
