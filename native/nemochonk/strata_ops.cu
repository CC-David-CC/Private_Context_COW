// SM120 Nano forward operators. No host readback or stream synchronization.
#include "strata_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

namespace strata::nano {
namespace {
using bf16 = __nv_bfloat16;
constexpr unsigned mask = 0xffffffffu;

// MXFP8 activations. Each warp shares a power-of-two scale across 32 values.
__global__ void quant_kernel(const bf16* x, bf16* y, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return; // count is a multiple of 32
    const float value = __bfloat162float(x[i]);
    const int bits = __reduce_max_sync(mask, __float_as_int(fabsf(value)));
    // 448 = 1.75 * 2^8. Compare the significand directly at exact powers.
    const int biased = max(1, (bits >> 23) - 8 + ((bits & 0x7fffff) > 0x600000));
    const float scale = __int_as_float(biased << 23);
    const auto code = __nv_fp8_e4m3(__fdiv_rn(value, scale));
    y[i] = __float2bfloat16_rn(__fmul_rn(float(code), scale));
}

__device__ float divide(float a, float b) {
    float result;
    asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ float sigmoid(float x) {
    float exponent;
    asm("ex2.approx.f32 %0, %1;" : "=f"(exponent) : "f"(__fmul_rn(x, -1.4426950408889634f)));
    return divide(1.0f, __fadd_rn(exponent, 1.0f));
}

// The bias affects selection only. Break ties on the lowest original ID.
// Keep 16 candidates in registers per lane, one warp per token.
__global__ void route_kernel(const float* logits, const float* bias, float* weights, int64_t* ids) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    logits += row * 512;
    float keys[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = lane + j * 32;
        keys[j] = sigmoid(logits[i]) + bias[i];
    }
    int selected = 0;
    for (int step = 0; step < 10; ++step) {
        float best = -CUDART_INF_F;
        int id = 512;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (keys[j] > best) {
                best = keys[j];
                id = lane + j * 32;
            }
        }
        // Signed integer ordering of finite floats. Both zeros compare equal.
        const int bits = __float_as_int(best == 0 ? 0.0f : best);
        const int key = bits ^ ((bits >> 31) & 0x7fffffff);
        const int highest = __reduce_max_sync(mask, key);
        const int winner = __reduce_min_sync(mask, key == highest ? id : 512);
        if (lane == step) selected = winner;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            if (lane + j * 32 == winner) keys[j] = -CUDART_INF_F;
    }
    const float value = lane < 10 && selected < 512 ? sigmoid(logits[selected]) : 0.0f;
    float total = value;
    #pragma unroll
    for (int i = 8; i; i >>= 1) total += __shfl_xor_sync(mask, total, i);
    if (lane < 10) {
        ids[row * 10 + lane] = selected;
        weights[row * 10 + lane] = divide(value, total) * 3.16f;
    }
}

__device__ unsigned decode(unsigned short code) {
    unsigned w;
    asm("{ .reg .b8 lo,hi; mov.b16 {lo,hi}, %1; cvt.rn.bf16x2.e2m1x2 %0, lo; }"
        : "=r"(w) : "h"(code));
    return w;
}

__device__ float dot2(unsigned w, unsigned x) {
    return __uint_as_float(x << 16) * __uint_as_float(w << 16) +
           __uint_as_float(x & 0xffff0000u) * __uint_as_float(w & 0xffff0000u);
}

// One warp scans each expert. Compact its picks in token order, then
// emit chunks to a queue. Each chunk owns distinct output rows.
template<int G>
struct Job {
    int expert, count, picks[G];
};

template<int G>
__global__ void schedule(const int64_t* ids, int count, Job<G>* jobs, int* size) {
    __shared__ int picks[2560];
    const int lane = threadIdx.x;
    const int expert = blockIdx.x;
    int n = 0;
    for (int i = lane; i < ((count + 31) & ~31); i += 32) {
        const int64_t raw = i < count ? ids[i] : -1;
        const bool hit = i < count && (expert == 512 ? (raw < 0 || raw >= 512) : raw == expert);
        const unsigned members = __ballot_sync(mask, hit);
        if (hit) picks[n + __popc(members & ((1u << lane) - 1))] = i;
        n += __popc(members);
    }
    if (!n) return;
    __syncwarp();
    const int groups = (n + G - 1) / G;
    // Queue order can vary. Each projection scatters to the original pick
    // and keeps the single-token reduction order, including repeated IDs.
    const int offset = lane ? 0 : atomicAdd(size, groups);
    const int start = __shfl_sync(mask, offset, 0);
    for (int j = lane; j < groups; j += 32) {
        Job<G> job;
        job.expert = expert;
        job.count = min(G, n - j * G);
        #pragma unroll
        for (int i = 0; i < G; ++i)
            job.picks[i] = picks[j * G + min(i, job.count - 1)];
        jobs[start + j] = job;
    }
}

template<bool First, int G, int W, int Active>
__device__ __forceinline__ void body(const uint2* x, const uint16_t* packed, const uint8_t* scales,
                        const Job<G>* jobs, bf16* out) {
    constexpr int n = First ? 4096 : 768;
    constexpr int k = First ? 768 : 4096;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * W + threadIdx.x / 32;
    Job<G> job = jobs[blockIdx.y];
    if (job.expert == 512) {
        if (!lane) for (int j = 0; j < job.count; ++j)
            out[job.picks[j] * n + row] = __float2bfloat16(CUDART_NAN_F);
        return;
    }
    const int base = job.expert * n + row;
    packed += base * (k / 4);
    scales += base * (k / 32);
    double acc[Active] = {};
    #pragma unroll 4
    for (int i = 0; i < k / 4; i += 32) {
        const int col = i + lane;
        const uint16_t codes = packed[col];
        const unsigned lo = decode(codes), hi = decode(codes >> 8);
        const float scale = __uint_as_float(unsigned(scales[col / 8]) << 23);
        #pragma unroll
        for (int j = 0; j < Active; ++j) {
            int pick = job.picks[j];
            const uint2 a = x[(First ? pick / 10 : pick) * (k / 4) + col];
            const float subtotal = dot2(lo, a.x) + dot2(hi, a.y);
            acc[j] += double(subtotal) * double(scale);
        }
    }
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        #pragma unroll
        for (int j = 0; j < Active; ++j) acc[j] += __shfl_xor_sync(mask, acc[j], i);
    }
    #pragma unroll
    for (int j = 0; j < Active; ++j)
        if (!lane && j < job.count) out[job.picks[j] * n + row] = __float2bfloat16_rn(__double2float_rn(acc[j]));
}

template<bool First, int G, int W>
__global__ void grouped(const uint2* x, const uint16_t* packed, const uint8_t* scales,
                        const Job<G>* jobs, const int* size, bf16* out) {
    if (blockIdx.y >= *size) return;
    static_assert(G == 4);
    const int active = jobs[blockIdx.y].count;
    if (active == 1) return body<First, G, W, 1>(x, packed, scales, jobs, out);
    if (active == 2) return body<First, G, W, 2>(x, packed, scales, jobs, out);
    if (active == 3) return body<First, G, W, 3>(x, packed, scales, jobs, out);
    return body<First, G, W, G>(x, packed, scales, jobs, out);
}

// The source expert is picked entirely on device, including CUDA graph replay.
// Four products per lane share an E8M0 exponent. Preserve the grouped FP32
// subtotal, FP64 lane accumulation and butterfly tree of the wide profile.
template<bool First>
__global__ void projection_kernel(const uint2* x, const uint16_t* packed,
                                  const uint8_t* scales, const int64_t* ids, bf16* out) {
    constexpr int n = First ? 4096 : 768;
    constexpr int k = First ? 768 : 4096;
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int pick = blockIdx.y;
    const int64_t expert = ids[pick];
    auto* result = out + pick * n + row;
    if (expert < 0 || expert >= 512) {
        if (!lane) *result = __float2bfloat16(CUDART_NAN_F);
        return;
    }
    const int base = int(expert) * n + row;
    x += (First ? pick / 10 : pick) * (k / 4);
    packed += base * (k / 4);
    scales += base * (k / 32);
    double acc = 0;
    #pragma unroll
    for (int i = 0; i < k / 4; i += 32) {
        const int col = i + lane;
        const uint16_t codes = packed[col];
        const uint2 a = x[col];
        const float scale = __uint_as_float(unsigned(scales[col / 8]) << 23);
        const float subtotal = dot2(decode(codes), a.x) + dot2(decode(codes >> 8), a.y);
        acc += double(subtotal) * double(scale);
    }
    #pragma unroll
    for (int i = 16; i; i >>= 1) acc += __shfl_xor_sync(mask, acc, i);
    if (!lane) *result = __float2bfloat16_rn(__double2float_rn(acc));
}
} // namespace

void quantize(const void* input, void* output, int count, cudaStream_t stream) {
    quant_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const bf16*>(input), static_cast<bf16*>(output), count);
}

void route(const float* logits, const float* bias, float* weights, int64_t* ids, int rows,
           cudaStream_t stream) {
    route_kernel<<<rows, 32, 0, stream>>>(logits, bias, weights, ids);
}

void project(const void* x, const uint8_t* packed, const uint8_t* scales, const int64_t* ids,
             void* out, int picks, bool first, int* queue, cudaStream_t stream) {
    if (queue) {
        constexpr int G = 4, W = 8;
        static_assert(sizeof(Job<G>) == job_words * sizeof(int));
        auto* jobs = reinterpret_cast<Job<G>*>(queue + 1);
        schedule<G><<<513, 32, 0, stream>>>(ids, picks, jobs, queue);
        // At most G-1 unused slots per expert plus the invalid-ID bucket.
        const int limit = min(picks, (picks + 513 * (G - 1)) / G);
        const dim3 groups((first ? 4096 : 768) / W, limit);
        if (first)
            grouped<true, G, W><<<groups, W * 32, 0, stream>>>(
                static_cast<const uint2*>(x), reinterpret_cast<const uint16_t*>(packed),
                scales, jobs, queue, static_cast<bf16*>(out));
        else
            grouped<false, G, W><<<groups, W * 32, 0, stream>>>(
                static_cast<const uint2*>(x), reinterpret_cast<const uint16_t*>(packed),
                scales, jobs, queue, static_cast<bf16*>(out));
        return;
    }
    constexpr int warps = 4;
    const dim3 grid((first ? 4096 : 768) / warps, picks);
    if (first)
        projection_kernel<true><<<grid, warps * 32, 0, stream>>>(
            static_cast<const uint2*>(x), reinterpret_cast<const uint16_t*>(packed),
            scales, ids, static_cast<bf16*>(out));
    else
        projection_kernel<false><<<grid, warps * 32, 0, stream>>>(
            static_cast<const uint2*>(x), reinterpret_cast<const uint16_t*>(packed),
            scales, ids, static_cast<bf16*>(out));
}
namespace {
__global__ void activation_kernel(const bf16* x, bf16* out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float t = 16.0f * tanhf(__bfloat162float(x[i]) / 16.0f);
        out[i] = __float2bfloat16_rn(t > 0 ? __fmul_rn(t, t) : 0.0f);
    }
}

__global__ void combine_kernel(const bf16* down, const float* weights, bf16* out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    // FP32 product materialization and four independent partials match
    // the contiguous torch reduction over the ten selected experts.
    float sums[4] = {};
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const int pick = row * 10 + i;
        sums[i % 4] = __fadd_rn(sums[i % 4], __fmul_rn(__bfloat162float(down[pick * 768 + col]), weights[pick]));
    }
    const float sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    out[row * 768 + col] = __float2bfloat16_rn(sum);
}
} // namespace

void activate(const void* x, void* out, int count, cudaStream_t stream) {
    activation_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const bf16*>(x), static_cast<bf16*>(out), count);
}

void combine(const void* down, const float* weights, void* out, int rows, cudaStream_t stream) {
    combine_kernel<<<dim3(6, rows), 128, 0, stream>>>(
        static_cast<const bf16*>(down), weights, static_cast<bf16*>(out));
}

namespace {
// Match the tiled reader's BF16 rounding points and reduction order. Each
// lane owns eight adjacent features. Twelve warps cover all 3072 features.
struct alignas(16) Features {
    bf16 v[8];
};

__global__ void residual_read(const Features* streams, const float* logits, const Features* weight,
                              Features* out, int step) {
    __shared__ float sums[12];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int index = blockIdx.x * 384 + t;
    streams += index + blockIdx.x * 2 * step;
    float v[8] = {};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const Features a = streams[i * step];
        const float w = float(bf16(__fdiv_rn(1.f, __fadd_rn(1.f, expf(-logits[i])))));
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __fmaf_rn(w, float(a.v[j]), v[j]);
    }
    float sq[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = float(bf16(v[j]));
        sq[j] = __fmul_rn(v[j], v[j]);
    }
    const float even = (sq[0] + sq[2]) + (sq[4] + sq[6]);
    const float odd = (sq[1] + sq[3]) + (sq[5] + sq[7]);
    float sum = even + odd;
    #pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_xor_sync(mask, sum, i);
    if (!lane) sums[warp] = sum;
    __syncthreads();
    sum = lane < 12 ? sums[lane] : 0.f;
    #pragma unroll
    for (int i = 8; i; i >>= 1) sum += __shfl_xor_sync(mask, sum, i);
    const float mean = __fadd_rn(__fdiv_rn(__shfl_sync(mask, sum, 0), 3072.f), 1e-5f);
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(mean));
    const Features w = weight[t];
    Features y;
    #pragma unroll
    for (int j = 0; j < 8; ++j) y.v[j] = bf16(__fmul_rn(v[j], inv) * float(w.v[j]));
    out[index] = y;
}

template<class T>
struct alignas(2 * sizeof(T)) Pair {
    T x, y;
};

template<class Update>
__global__ void residual_write(const Pair<bf16>* streams, const Pair<Update>* update, const float* write,
                               const float* retention, Pair<bf16>* out, int step) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    const auto u = update[row * 1536 + col];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const float r = __fmaf_rn(sigmoid(-retention[i]), -0.1f, 1.f);
        const float w = 2.f * sigmoid(write[i]);
        const auto s = streams[row * 1536 + (2 * row + i) * step + col];
        out[(row * 3 + i) * 1536 + col] = {
            bf16(__fmaf_rn(float(u.x), w, __fmul_rn(float(s.x), r))),
            bf16(__fmaf_rn(float(u.y), w, __fmul_rn(float(s.y), r)))};
    }
}
} // namespace

void read_streams(const void* streams, const float* logits, const void* weight, void* out,
                  int rows, bool broadcast, cudaStream_t stream) {
    residual_read<<<rows, 384, 0, stream>>>(
        static_cast<const Features*>(streams), logits, static_cast<const Features*>(weight),
        static_cast<Features*>(out), broadcast ? 0 : 384);
}

void write_streams(const void* streams, const void* update, const float* write, const float* retention,
                   void* out, int rows, bool broadcast, bool wide, cudaStream_t stream) {
    const dim3 grid(12, rows);
    if (wide)
        residual_write<<<grid, 128, 0, stream>>>(
            static_cast<const Pair<bf16>*>(streams), static_cast<const Pair<float>*>(update), write, retention,
            static_cast<Pair<bf16>*>(out), broadcast ? 0 : 1536);
    else
        residual_write<<<grid, 128, 0, stream>>>(
            static_cast<const Pair<bf16>*>(streams), static_cast<const Pair<bf16>*>(update), write, retention,
            static_cast<Pair<bf16>*>(out), broadcast ? 0 : 1536);
}
} // namespace strata::nano
