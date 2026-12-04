#include "strata/kernels/routed_expert.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/fp8_bits.hpp"

#include <cuda_runtime.h>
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

} // namespace

void routed_expert_parts(const RoutedExpertWeights* experts, bool fp8, const int* ids,
                         const float* input, int hidden, int intermediate, int k,
                         float* scratch, float* parts, void* stream) {
    const auto cs = static_cast<cudaStream_t>(stream);
    if (fp8) launch<true>(experts, ids, input, hidden, intermediate, k, scratch, parts, cs);
    else launch<false>(experts, ids, input, hidden, intermediate, k, scratch, parts, cs);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace strata::kernels
