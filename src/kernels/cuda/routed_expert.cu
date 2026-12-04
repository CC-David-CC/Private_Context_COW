#include "strata/kernels/routed_expert.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/fp8_bits.hpp"

#include <cuda_runtime.h>
#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_fp8.h>
#endif
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int lanes = 32;
constexpr int rows_per_block = 4;
constexpr int fp8_block = 128;

template<bool fp8>
__device__ float value(const void* matrix, const float* scale, int row, int column, int width) {
    const size_t index = size_t(row) * width + column;
    if constexpr (fp8) {
        const int blocks = (width + fp8_block - 1) / fp8_block;
        const size_t scale_index = size_t(row / fp8_block) * blocks + column / fp8_block;
        return f32_from_e4m3fn(static_cast<const uint8_t*>(matrix)[index]) * scale[scale_index];
    }
    return f32_from_bf16(static_cast<const uint16_t*>(matrix)[index]);
}

__device__ float reduce(float sum) {
    for (int shift = lanes / 2; shift; shift /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, shift, lanes);
    return sum;
}

template<bool fp8>
__global__ void gate_up(const RoutedExpertWeights* experts, const int* ids, const float* input,
                        int hidden, int intermediate, float* scratch) {
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / lanes;
    const int slot = blockIdx.y;
    if (row >= intermediate) return;
    const auto& expert = experts[ids[slot]];
    float gate = 0;
    float up = 0;
    for (int i = lane; i < hidden; i += lanes) {
        const float x = input[i];
        gate = fmaf(x, value<fp8>(expert.matrix[0], expert.scale[0], row, i, hidden), gate);
        up = fmaf(x, value<fp8>(expert.matrix[1], expert.scale[1], row, i, hidden), up);
    }
    gate = reduce(gate);
    up = reduce(up);
    if (lane == 0) scratch[size_t(slot) * intermediate + row] = (gate / (1.0f + expf(-gate))) * up;
}

template<bool fp8>
__global__ void down(const RoutedExpertWeights* experts, const int* ids, const float* scratch,
                     int hidden, int intermediate, float* parts) {
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / lanes;
    const int slot = blockIdx.y;
    if (row >= hidden) return;
    const auto& expert = experts[ids[slot]];
    const auto* middle = scratch + size_t(slot) * intermediate;
    float result = 0;
    for (int i = lane; i < intermediate; i += lanes)
        result = fmaf(middle[i], value<fp8>(expert.matrix[2], expert.scale[2], row, i, intermediate), result);
    result = reduce(result);
    if (lane == 0) parts[size_t(slot) * hidden + row] = result;
}

template<bool fp8>
void launch(const RoutedExpertWeights* experts, const int* ids, const float* input,
            int hidden, int intermediate, int k, float* scratch, float* parts, cudaStream_t stream) {
    const dim3 gate_grid((intermediate + rows_per_block - 1) / rows_per_block, k);
    const dim3 down_grid((hidden + rows_per_block - 1) / rows_per_block, k);
    gate_up<fp8><<<gate_grid, lanes * rows_per_block, 0, stream>>>(experts, ids, input, hidden, intermediate, scratch);
    down<fp8><<<down_grid, lanes * rows_per_block, 0, stream>>>(experts, ids, scratch, hidden, intermediate, parts);
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
__device__ float2 native_e4m3_pair(uint8_t lo, uint8_t hi) {
    const auto pair = static_cast<__nv_fp8x2_storage_t>(uint16_t(lo) | (uint16_t(hi) << 8));
    return __half22float2(static_cast<__half2>(__nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3)));
}

// The 128-wide scale tiles and the existing warp reduction preserve the
// arithmetic order. Convert two weights with one Blackwell FP8 instruction.
__global__ void gate_up_native_fp8(const RoutedExpertWeights* experts, const int* ids, const float* input,
                                  int hidden, int intermediate, float* scratch) {
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / lanes;
    const int slot = blockIdx.y;
    if (row >= intermediate) return;
    const auto& expert = experts[ids[slot]];
    const auto* gate_bytes = static_cast<const uint8_t*>(expert.matrix[0]) + size_t(row) * hidden;
    const auto* up_bytes = static_cast<const uint8_t*>(expert.matrix[1]) + size_t(row) * hidden;
    const size_t scale_row = size_t(row / fp8_block) * (hidden / fp8_block);
    float gate = 0;
    float up = 0;
    for (int base = 0; base < hidden; base += fp8_block) {
        const auto tile = scale_row + base / fp8_block;
        const float gs = expert.scale[0][tile], us = expert.scale[1][tile];
        for (int i = base + lane; i < base + fp8_block; i += lanes) {
            const auto weights = native_e4m3_pair(gate_bytes[i], up_bytes[i]);
            const float x = input[i];
            gate = fmaf(x, weights.x * gs, gate);
            up = fmaf(x, weights.y * us, up);
        }
    }
    gate = reduce(gate);
    up = reduce(up);
    if (lane == 0) scratch[size_t(slot) * intermediate + row] = (gate / (1.0f + expf(-gate))) * up;
}

__global__ void down_native_fp8(const RoutedExpertWeights* experts, const int* ids, const float* scratch,
                               int hidden, int intermediate, float* parts) {
    const int lane = threadIdx.x % lanes;
    const int row = blockIdx.x * rows_per_block + threadIdx.x / lanes;
    const int slot = blockIdx.y;
    if (row >= hidden) return;
    const auto& expert = experts[ids[slot]];
    const auto* weights = static_cast<const uint8_t*>(expert.matrix[2]) + size_t(row) * intermediate;
    const auto* middle = scratch + size_t(slot) * intermediate;
    const size_t scale_row = size_t(row / fp8_block) * (intermediate / fp8_block);
    float result = 0;
    for (int base = 0; base < intermediate; base += fp8_block) {
        const float scale = expert.scale[2][scale_row + base / fp8_block];
        for (int i = base + lane; i < base + fp8_block; i += 2 * lanes) {
            const auto pair = native_e4m3_pair(weights[i], weights[i + lanes]);
            result = fmaf(middle[i], pair.x * scale, result);
            result = fmaf(middle[i + lanes], pair.y * scale, result);
        }
    }
    result = reduce(result);
    if (lane == 0) parts[size_t(slot) * hidden + row] = result;
}
#endif

void launch_native_fp8(const RoutedExpertWeights* experts, const int* ids, const float* input,
                       int hidden, int intermediate, int k, float* scratch, float* parts, cudaStream_t stream) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    static const bool supported = [] {
        cudaFuncAttributes details{};
        return cudaFuncGetAttributes(&details, gate_up_native_fp8) == cudaSuccess && details.binaryVersion >= 120;
    }();
    if (!supported || hidden % fp8_block || intermediate % fp8_block)
        throw std::runtime_error("native FP8 expert conversion requires a Blackwell sm_120 kernel and 128-wide tiles");
    const dim3 gate_grid((intermediate + rows_per_block - 1) / rows_per_block, k);
    const dim3 down_grid((hidden + rows_per_block - 1) / rows_per_block, k);
    gate_up_native_fp8<<<gate_grid, lanes * rows_per_block, 0, stream>>>(experts, ids, input, hidden, intermediate, scratch);
    down_native_fp8<<<down_grid, lanes * rows_per_block, 0, stream>>>(experts, ids, scratch, hidden, intermediate, parts);
#else
    throw std::runtime_error("native FP8 expert conversion requires a CUDA build");
#endif
}

} // namespace

void routed_expert_parts(const RoutedExpertWeights* experts, bool fp8, const int* ids,
                         const float* input, int hidden, int intermediate, int k,
                         float* scratch, float* parts, void* stream) {
    const auto cs = static_cast<cudaStream_t>(stream);
    static const bool native_fp8 = [] {
        const auto* value = std::getenv("STRATA_QWEN4_FP8_NATIVE");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (fp8 && native_fp8) launch_native_fp8(experts, ids, input, hidden, intermediate, k, scratch, parts, cs);
    else if (fp8) launch<true>(experts, ids, input, hidden, intermediate, k, scratch, parts, cs);
    else launch<false>(experts, ids, input, hidden, intermediate, k, scratch, parts, cs);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace strata::kernels
