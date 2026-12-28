#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PCC_STRATA_CHECKOUT:?set the pinned Strata source directory}"
: "${GGML_INCLUDE:?set the ggml/include path}" "${GGML_LIB:?set the ggml library directory}"
engine="$PCC_STRATA_CHECKOUT/engine"
"${CXX:-g++}" -std=c++20 -O3 -Wall -fPIC -shared -fopenmp -DSTRATA_WITH_LOOP \
    -I"$engine/include" -I"$GGML_INCLUDE" native.cpp "$engine/src/core/conversation_file.cpp" \
    -L"$GGML_LIB" -Wl,-rpath,"$GGML_LIB" -lggml-cpu -lggml-base -o pcc_cpu.so
