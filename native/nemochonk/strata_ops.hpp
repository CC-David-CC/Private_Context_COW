#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace strata::nano {
void quantize(const void* input, void* output, int count, cudaStream_t stream);
void route(const float* logits, const float* bias, float* weights, int64_t* ids, int rows,
           cudaStream_t stream);
void project(const void* x, const uint8_t* packed, const uint8_t* scales, const int64_t* ids,
             void* out, int picks, bool first, cudaStream_t stream);
void activate(const void* x, void* out, int count, cudaStream_t stream);
void combine(const void* down, const float* weights, void* out, int rows, cudaStream_t stream);
void gdp(const void* raw, int stride, const void* conv, const float* g, const float* beta,
         void* history, float* state, const void* gate, int gate_stride, const void* weight,
         void* mixed, void* out, void* hs, float* ss, int count, cudaStream_t stream);
} // namespace strata::nano
