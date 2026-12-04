#include "strata/kernels/ngram_gather.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/fp8_bits.hpp"

#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::kernels {
namespace {

__global__ void gather_embedding(NgramDeviceRows rows, int width, bool fp8, float scale, float* output) {
    const int head = blockIdx.x;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        output[head * width + j] = fp8 ? f32_from_e4m3fn(rows.value[head][j]) * scale
            : f32_from_bf16(reinterpret_cast<const uint16_t*>(rows.value[head])[j]);
    }
}

} // namespace

void ngram_gather_device(NgramDeviceRows rows, int width, bool fp8, float scale, float* output, void* stream) {
    gather_embedding<<<PLE_N_HEADS, 128, 0, static_cast<cudaStream_t>(stream)>>>(rows, width, fp8, scale, output);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace strata::kernels
