#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace strata::nano {
void reduce_index(const float* dots, const float* weights, float* rank, int rows, int length,
                  cudaStream_t stream);
size_t selection_bytes(int rows, int cols);
cudaError_t select_prefix(const float* rank, int* out, void* tmp, int rows, int cols, cudaStream_t stream);
void read_streams(const void* streams, const float* logits, const void* weight, void* out,
                  int rows, bool broadcast, cudaStream_t stream);
void write_streams(const void* streams, const void* update, const float* write, const float* retention,
                   void* out, int rows, bool broadcast, bool wide, cudaStream_t stream);
void quantize(const void* input, void* output, int count, cudaStream_t stream);
void route(const float* logits, const float* bias, float* weights, int64_t* ids, int rows,
           cudaStream_t stream);
constexpr int job_words = 6;
void project(const void* x, const uint8_t* packed, const uint8_t* scales, const int64_t* ids,
             void* out, int picks, bool first, int* queue, cudaStream_t stream);
void activate(const void* x, void* out, int count, cudaStream_t stream);
void combine(const void* down, const float* weights, void* out, int rows, cudaStream_t stream);
void gdp(const void* raw, int stride, const void* conv, const float* g, const float* beta,
         void* history, float* state, const void* gate, int gate_stride, const void* weight,
         void* mixed, void* out, void* hs, float* ss, int count, cudaStream_t stream);
void attend(const void* q, const void* cache, const int* ids, float* parts, float* lse, void* output,
            int rows, int splits, int capacity, bool packed, cudaStream_t stream);
void pack_cache(const void* input, const void* weight, const void* bias, uint8_t* out, int count,
                cudaStream_t stream);
void round_query(const void* input, float* output, int heads, cudaStream_t stream);
void unpack_index(const uint8_t* input, float* result, int count, cudaStream_t stream);
} // namespace strata::nano
