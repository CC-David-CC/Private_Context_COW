// Windowed Gated DeltaProduct with per-token rollback slots for verification.
#include "strata_ops.hpp"
#include <cuda_bf16.h>

namespace strata::nano {
namespace {
using bf = __nv_bfloat16;
constexpr int channels = 16896, state_size = 24 * 64 * 128;

__device__ float exponent(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
    return y;
}

__device__ float divide(float x, float y) {
    float v;
    asm("div.full.f32 %0, %1, %2;" : "=f"(v) : "f"(x), "f"(y));
    return v;
}

__device__ float reduce(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

// Round the last two products separately before the two fused adds.
// Reversing the FMA operands changes FP32 recurrence even with identical BF16 output.
__device__ float dot(const float* a, const float* b) {
    const float even = __fmaf_rn(a[0], b[0], __fmul_rn(a[2], b[2]));
    const float odd = __fmaf_rn(a[1], b[1], __fmul_rn(a[3], b[3]));
    return reduce(even + odd);
}

template<bool Stage>
__global__ void mix(const bf* raw, int stride, const bf* conv, bf* history,
                    bf* mixed, bf* saved, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    bf a = history[i], b = history[i + channels], c = history[i + 2 * channels];
    const bf* w = conv + i * 4;
    for (int t = 0; t < count; ++t) {
        const bf x = raw[t * stride + i];
        float v = __fmul_rn(float(a), float(w[0])) + __fmul_rn(float(b), float(w[1]));
        v = __fmaf_rn(float(c), float(w[2]), v);
        v = __fmaf_rn(float(x), float(w[3]), v);
        mixed[t * channels + i] = bf(divide(v, 1.0f + exponent(-v)));
        a = b;
        b = c;
        c = x;
        if (Stage) {
            bf* slot = saved + t * 3 * channels + i;
            slot[0] = a;
            slot[channels] = b;
            slot[2 * channels] = c;
        }
    }
    history[i] = a;
    history[channels + i] = b;
    history[2 * channels + i] = c;
}

// Four warps share a head, one complete value row per warp. Each lane
// owns four adjacent key columns. FP32 state stays live across the window.
template<bool Stage>
__global__ void recur(const bf* __restrict__ mixed, const float* __restrict__ g,
                      const float* __restrict__ beta, float* __restrict__ state,
                      bf* __restrict__ out, float* __restrict__ saved, int count) {
    const int head = blockIdx.y, row = blockIdx.x * 4 + threadIdx.y, col = 4 * threadIdx.x;
    const int at = (head * 64 + row) * 128 + col;
    float s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = state[at + j];
    for (int t = 0; t < count; ++t) {
        const float decay = exponent(g[t * 24 + head]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s[j] = __fmul_rn(s[j], decay);
        const bf* m = mixed + t * channels;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int index = head * 3 + u;
            const bf* src = m + (u == 3 ? head * 128 : 3072 + index * 128) + col;
            float a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = float(src[j]);
            float length;
            asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(length) : "f"(dot(a, a) + 1e-6f));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = divide(a[j], length);
                if (u == 3) a[j] *= 0.08838834764831845f;
            }
            const float value = dot(s, a);
            if (u == 3) {
                if (col == 0) out[t * 1536 + head * 64 + row] = bf(value);
            } else {
                const float v = float(m[12288 + index * 64 + row]);
                const float gain = __fmul_rn(v - value, beta[t * 72 + index]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) s[j] = __fmaf_rn(gain, a[j], s[j]);
            }
        }
        if (Stage) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) saved[t * state_size + at + j] = s[j];
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) state[at + j] = s[j];
}

__global__ void normalize(bf* out, const bf* gate, int stride, const bf* w) {
    const int t = blockIdx.x, col = blockIdx.y * 64 + threadIdx.x * 2;
    float x[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float z = float(gate[t * stride + col + j]);
        x[j] = float(out[t * 1536 + col + j]) * (z * divide(1, 1 + exponent(-z)));
    }
    const float sum = reduce(__fmaf_rn(x[0], x[0], __fmul_rn(x[1], x[1])));
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(__fadd_rn(sum / 64, 1e-5f)));
    #pragma unroll
    for (int j = 0; j < 2; ++j) out[t * 1536 + col + j] = bf(x[j] * inv * float(w[col + j]));
}
} // namespace

void gdp(const void* raw, int stride, const void* conv, const float* g, const float* beta,
         void* history, float* state, const void* gate, int gate_stride, const void* weight,
         void* mixed, void* out, void* hs, float* ss, int count, cudaStream_t stream) {
    auto launch = [&]<bool Stage>() {
        mix<Stage><<<66, 256, 0, stream>>>(static_cast<const bf*>(raw), stride, static_cast<const bf*>(conv),
            static_cast<bf*>(history), static_cast<bf*>(mixed), static_cast<bf*>(hs), count);
        recur<Stage><<<dim3(16, 24), dim3(32, 4), 0, stream>>>(static_cast<const bf*>(mixed), g, beta, state,
            static_cast<bf*>(out), ss, count);
    };
    if (hs) launch.operator()<true>();
    else launch.operator()<false>();
    normalize<<<dim3(count, 24), 32, 0, stream>>>(static_cast<bf*>(out), static_cast<const bf*>(gate),
                                                gate_stride, static_cast<const bf*>(weight));
}
} // namespace strata::nano
