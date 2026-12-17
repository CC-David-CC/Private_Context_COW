// Single-token Mistral 5 Nano Gated DeltaProduct. All arrays are contiguous.
// The caller owns separate writable state and history for each live sequence.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using bf = __nv_bfloat16;
constexpr int heads = 24, keys = 128, values = 64, updates = 3;
constexpr int qsize = heads * keys, ksize = updates * qsize;
constexpr int channels = qsize + ksize + heads * updates * values;

__global__ void causal_silu(const bf* x, const bf* weight, bf* history, bf* mixed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels) return;
    const bf* w = weight + 4 * i;
    float v = 0;
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        v = fmaf(float(history[j * channels + i]), float(w[j]), v);
    }
    v = fmaf(float(x[i]), float(w[3]), v);
    history[i] = history[channels + i];
    history[channels + i] = history[2 * channels + i];
    history[2 * channels + i] = x[i];
    mixed[i] = bf(v / (1.0f + expf(-v)));
}

__device__ float sum_warp(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// Each warp owns one complete row of the [head, value, key] FP32 state.
// Apply decay once, then three ordered updates, then one query read.
__global__ void recurrent(const bf* mixed, const float* log_decay, const float* beta,
                          float* state, bf* output) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int h = row / values;
    const bf* k = mixed + qsize + h * updates * keys;
    const bf* v = mixed + qsize + ksize + h * updates * values;
    float s[4];
    const float decay = expf(log_decay[h]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = state[row * keys + lane + 32 * j] * decay;
    #pragma unroll
    for (int u = 0; u <= updates; ++u) {
        const bool read = u == updates;
        const bf* input = read ? mixed + h * keys : k + u * keys;
        float a[4], norm = 0, dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] = float(input[lane + 32 * j]);
            norm = fmaf(a[j], a[j], norm);
        }
        const float length = sqrtf(sum_warp(norm) + 1e-6f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j] /= length;
            if (read) a[j] *= 0.08838834764831845f; // 1 / sqrt(128)
            dot = fmaf(s[j], a[j], dot);
        }
        dot = sum_warp(dot);
        if (read) {
            if (!lane) output[row] = bf(dot);
        } else {
            const float residual = (float(v[u * values + row % values]) - dot)
                                   * beta[h * updates + u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) s[j] = fmaf(residual, a[j], s[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) state[row * keys + lane + 32 * j] = s[j];
}
} // namespace

// x and workspace [16896], weight [16896,4], log_decay [24], beta [24,3]
// after sigmoid, history [3,16896] oldest first, state [24,64,128], output [24,64].
extern "C" int nano_gdp_step(const bf* x, const bf* weight, const float* log_decay,
                             const float* beta, bf* history, float* state,
                             bf* workspace, bf* output, cudaStream_t stream) {
    if (!x || !weight || !log_decay || !beta || !history || !state || !workspace || !output)
        return cudaErrorInvalidValue;
    causal_silu<<<(channels + 255) / 256, 256, 0, stream>>>(x, weight, history, workspace);
    if (auto rc = cudaGetLastError(); rc != cudaSuccess) return rc;
    recurrent<<<heads * values / 8, 256, 0, stream>>>(workspace, log_decay, beta, state, output);
    return cudaGetLastError();
}
