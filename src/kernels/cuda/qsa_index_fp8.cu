#include "strata/kernels/qsa_index_fp8.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int dim = 128;
constexpr int heads = 4;
constexpr int group_size = 4;
constexpr int rotary_pairs = 32;
constexpr int columns = 8;
constexpr int warps = 4;
constexpr int rows_per_block = columns * warps;

__device__ float round_bf16(float value) { return f32_from_bf16(bf16_from_f32(value)); }
__device__ uint8_t encode(float value) { return __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3); }

__device__ float warp_sum(float value) {
    #pragma unroll
    for (int shift = 16; shift; shift /= 2) value += __shfl_xor_sync(0xffffffffu, value, shift);
    return value;
}

__global__ void append(const QsaFp8Indexer cache, const float* raw, const float* norm,
                       const int32_t* step, float epsilon) {
    const int pos = step[kStepPos];
    const int slot = pos % group_size;
    const int i = threadIdx.x;
    const float incoming = round_bf16(raw[i]);
    if (slot < group_size - 1) {
        cache.tail[slot * dim + i] = incoming;
        return;
    }
    __shared__ float norm_sums[4];
    __shared__ float normalized[dim];
    const float mean = round_bf16(((cache.tail[i] + cache.tail[dim + i]) +
                                  (cache.tail[2 * dim + i] + incoming)) / 4.0f);
    const float sum = warp_sum(mean * mean);
    if (i % 32 == 0) norm_sums[i / 32] = sum;
    __syncthreads();
    const float squared_sum = (norm_sums[0] + norm_sums[1]) + (norm_sums[2] + norm_sums[3]);
    normalized[i] = mean * rsqrtf(squared_sum / dim + epsilon) * norm[i];
    __syncthreads();
    float value = normalized[i];
    if (i < 2 * rotary_pairs) {
        const int pair = i % rotary_pairs;
        const int offset = (pos - slot) * rotary_pairs + pair;
        float even, odd;
        rope_neox_pair(normalized[pair], normalized[pair + rotary_pairs], cache.cos_tab[offset],
                       cache.sin_tab[offset], even, odd);
        value = i < rotary_pairs ? even : odd;
    }
    const uint64_t row = uint64_t(pos / group_size) * dim + i;
    cache.pooled[row] = encode(value);
    cache.pooled[row + dim] = 0;
    if (i == 0) *cache.block_position = pos - slot;
}

__global__ void prepare_query(const float* query, uint8_t* packed, int completed, bool incomplete, float* scores) {
    const int i = threadIdx.x;
    for (int at = i; at < heads * dim; at += blockDim.x) packed[at] = encode(query[at]);
    if (i == 0) scores[completed] = incomplete ? 1e9f : 0.0f;
}

__global__ void index_scores(const uint32_t* query, const uint32_t* keys, float* scores, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const int lane = threadIdx.x % 32;
    const int group = lane / 4;
    const int thread = lane % 4;
    const int tile = (blockIdx.x * warps + threadIdx.x / 32) * columns;
    if (tile >= rows) return;
    const uint32_t* q = group < heads ? query + group * dim / 4 : nullptr;
    const uint32_t* k = tile + group < rows ? keys + uint64_t(tile + group) * dim / 4 : nullptr;
    float score0 = 0, score1 = 0, padded0 = 0, padded1 = 0;
    // m16n8k32 computes four query heads against eight compressed keys.
    // Inactive query lanes and out-of-range key columns contain exact zero.
    #pragma unroll
    for (int d = 0; d < dim / 4; d += 8) {
        const uint32_t q0 = q ? q[d + thread] : 0;
        const uint32_t q1 = q ? q[d + 4 + thread] : 0;
        const uint32_t k0 = k ? k[d + thread] : 0;
        const uint32_t k1 = k ? k[d + 4 + thread] : 0;
        const uint32_t zero = 0;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(score0), "+f"(score1), "+f"(padded0), "+f"(padded1)
            : "r"(q0), "r"(zero), "r"(q1), "r"(zero), "r"(k0), "r"(k1));
    }
    score0 = fmaxf(0, score0);
    score1 = fmaxf(0, score1);
    constexpr unsigned active = 0xffffffffu;
    score0 += __shfl_xor_sync(active, score0, 8);
    score1 += __shfl_xor_sync(active, score1, 8);
    score0 += __shfl_xor_sync(active, score0, 4);
    score1 += __shfl_xor_sync(active, score1, 4);
    const int output = tile + 2 * thread;
    if (group == 0) {
        if (output < rows) scores[output] = score0;
        if (output + 1 < rows) scores[output + 1] = score1;
    }
#else
    (void)query; (void)keys; (void)scores; (void)rows;
    __trap();
#endif
}

void check_launch() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace

bool qsa_fp8_index_supported() {
    cudaFuncAttributes attributes{};
    return cudaFuncGetAttributes(&attributes, index_scores) == cudaSuccess &&
           attributes.binaryVersion >= 89 && attributes.ptxVersion >= 89;
}

void qsa_fp8_index_append(const QsaFp8Indexer& cache, const float* raw, const float* norm,
                          const int32_t* step, float epsilon, void* stream) {
    append<<<1, dim, 0, static_cast<cudaStream_t>(stream)>>>(cache, raw, norm, step, epsilon);
    check_launch();
}

void qsa_fp8_index_score(const uint8_t* pooled, const float* query, uint8_t* query_codes,
                         int completed, bool incomplete, float* scores, void* stream) {
    const auto queue = static_cast<cudaStream_t>(stream);
    prepare_query<<<1, dim, 0, queue>>>(query, query_codes, completed, incomplete, scores);
    if (completed > 0) {
        index_scores<<<(completed + rows_per_block - 1) / rows_per_block, warps * 32, 0, queue>>>(
            reinterpret_cast<const uint32_t*>(query_codes), reinterpret_cast<const uint32_t*>(pooled), scores, completed);
    }
    check_launch();
}

} // namespace strata::kernels
