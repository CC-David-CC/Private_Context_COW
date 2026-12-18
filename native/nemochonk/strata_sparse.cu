// Selected-row MQA for Nano. A block owns one query and 128 selected rows.
// Use the same two sequential 64-row softmax updates as the tiled reference.
#include "strata_ops.hpp"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

namespace strata::nano {
namespace {
using bf = __nv_bfloat16;
using u32 = unsigned;
constexpr u32 full = 0xffffffff;

__device__ float divide(float x, float y) {
    float z;
    asm("div.full.f32 %0, %1, %2;" : "=f"(z) : "f"(x), "f"(y));
    return z;
}

__device__ float power(float x) {
    float z;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(z) : "f"(x));
    return z;
}

__device__ float exponent(float x) {
    float z;
    asm("ex2.approx.f32 %0, %1;" : "=f"(z) : "f"(x * 1.4426950408889634f));
    return z;
}

__device__ u32 pair(bf a, bf b) {
    return u32(__bfloat16_as_ushort(a)) | (u32(__bfloat16_as_ushort(b)) << 16);
}

__device__ void mma(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<bool Packed>
__device__ u32 load_pair(const unsigned char* __restrict__ cache, int id, int col) {
    // Masked scores are discarded before the maximum. Keep the load in bounds.
    id = max(id, 0);
    if constexpr (Packed) {
        const auto* src = cache + id * 528 + col;
        const auto codes = *reinterpret_cast<const unsigned short*>(src);
        u32 result;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(codes));
        return result;
    } else {
        return reinterpret_cast<const u32*>(cache)[id * 256 + col / 2];
    }
}

// A padded value must contribute zero even if the first live row is nonfinite.
__device__ __align__(16) unsigned char zeros[1024] = {};

template<bool Packed>
__device__ bf value(const unsigned char* row, int col) {
    if constexpr (Packed)
        return bf(float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[256 + col]));
    else
        return reinterpret_cast<const bf*>(row)[256 + col];
}

template<bool Packed>
__device__ int fragment_start(int tile, int lane) {
    return Packed ? tile / 2 * 32 + tile % 2 * 2 + lane * 4 : 16 * tile + lane * 2;
}

template<bool Max>
__device__ float reduce(float x, float* scratch, int head) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    #pragma unroll
    for (int i = 2; i; i >>= 1) {
        float y = __shfl_xor_sync(full, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (lane % 4 == 0) scratch[head * 4 + warp] = x;
    __syncthreads();
    x = scratch[head * 4 + lane % 4];
    #pragma unroll
    for (int i = 2; i; i >>= 1) {
        float y = __shfl_xor_sync(full, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

template<bool Packed>
__global__ void partial(const u32* __restrict__ q, const unsigned char* __restrict__ cache, const int* __restrict__ ids,
                        float* __restrict__ output, float* __restrict__ lse, int capacity) {
    __shared__ int selected[64];
    __shared__ float scales[4][64];
    __shared__ float scratch[2][64];
    __shared__ u32 prob[2][16][32];

    const int block = blockIdx.y * gridDim.x + blockIdx.x;
    const int tid = threadIdx.x, warp = tid / 32, group = tid % 32 / 4, lane = tid % 4;
    q += blockIdx.y * 2048 + group * 128;
    float accum[8][4] = {};
    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, den[2] = {};
    #pragma unroll 2
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
        if (tid < 64) {
            const int id = ids[block * 128 + 64 * half + tid];
            const bool valid = id >= 0 && id < capacity;
            selected[tid] = valid ? id : -1;
            if constexpr (Packed) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    scales[i][tid] = valid ? reinterpret_cast<const float*>(cache + id * 528 + 512)[i] : 0;
            }
        }
        __syncthreads();
        float score[2][4] = {}, second[2][4] = {};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            // FP8 conversion groups four consecutive K elements per lane.
            // Preserve the order of the two MMA instructions in each group.
            const int col = fragment_start<Packed>(j, lane);
            constexpr int delta = Packed ? 16 : 8;
            const auto* a = q + col / 2;
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int id = selected[warp * 8 + group + 32 * t];
                mma(Packed && j >= 8 ? second[t] : score[t],
                    a[0], a[1024], a[delta / 2], a[1024 + delta / 2], load_pair<Packed>(cache, id, col),
                    load_pair<Packed>(cache, id, col + delta));
            }
        }
        float decay[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = group + h * 8;
            float high = peak[h];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = warp * 8 + 2 * lane + (i / 2) * 32 + i % 2;
                float& v = score[i / 2][h * 2 + i % 2];
                if constexpr (Packed)
                    v = __fmaf_rn(v, scales[0][col], __fmul_rn(second[i / 2][h * 2 + i % 2], scales[1][col]));
                v = selected[col] < 0 ? -CUDART_INF_F : __fmul_rn(v, 0.09016844005556021f);
                high = fmaxf(high, v);
            }
            high = reduce<true>(high, scratch[0], head);
            const float shift = high == -CUDART_INF_F ? 0.0f : high;
            decay[h] = power(peak[h] - shift);
            peak[h] = high;
            float sums[2] = {};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int col = warp * 8 + 2 * lane + t * 32;
                const float p = power(score[t][2 * h] - shift);
                const float r = power(score[t][2 * h + 1] - shift);
                sums[0] += p;
                sums[1] += r;
                #pragma unroll
                for (int side = 0; side < 2; ++side)
                    prob[side][head][col / 2] = pair(bf(Packed ? p * scales[2 + side][col] : p),
                                                      bf(Packed ? r * scales[2 + side][col + 1] : r));
            }
            den[h] = __fmaf_rn(den[h], decay[h], reduce<false>(sums[0] + sums[1], scratch[1], head));
        }
        __syncthreads();
        // Each lane reuses these 16 row pointers for all eight output tiles.
        // Only the probabilities need to move between warps.
        const unsigned char* ref[4][4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = fragment_start<Packed>(k, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int id = selected[r + (i / 2) * (Packed ? 16 : 8) + i % 2];
                ref[k][i] = id < 0 ? zeros : cache + id * (Packed ? 528 : 1024);
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int side = j / 4, col = side * 128 + warp * 32 + (j % 4) * 8 + group;
            #pragma unroll
            for (int i = 0; i < 4; ++i) accum[j][i] *= decay[i / 2];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = fragment_start<Packed>(k, lane);
                constexpr int span = Packed ? 16 : 8;
                const auto* a = prob[side][group] + r / 2;
                const auto* b = prob[side][group + 8] + r / 2;
                u32 v[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    v[i] = pair(value<Packed>(ref[k][2 * i], col), value<Packed>(ref[k][2 * i + 1], col));
                }
                mma(accum[j], a[0], b[0], a[span / 2], b[span / 2], v[0], v[1]);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int dest = block * 16 + group + h * 8;
        const float norm = den[h] > 0 ? den[h] : 1;
        if (!warp && !lane) lse[dest] = (peak[h] + log2f(norm)) * 0.6931471805599453f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = (j / 4) * 128 + warp * 32 + (j % 4) * 8 + 2 * lane;
            output[dest * 256 + col] = divide(accum[j][h * 2], norm);
            output[dest * 256 + col + 1] = divide(accum[j][h * 2 + 1], norm);
        }
    }
}

__global__ void merge(const float* parts, const float* __restrict__ lse, bf* __restrict__ output, int splits) {
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    float high = -CUDART_INF_F, total = 0, sum = 0;
    for (int s = 0; s < splits; ++s) {
        const int index = ((head / 16) * splits + s) * 16 + head % 16;
        const float z = lse[index];
        const float peak = fmaxf(high, z);
        const float shift = peak == -CUDART_INF_F ? 0 : peak;
        const float a = exponent(high - shift), b = exponent(z - shift);
        sum = __fmaf_rn(sum, a, __fmul_rn(parts[index * 256 + col], b));
        total = __fmaf_rn(total, a, b);
        high = peak;
    }
    output[head * 256 + col] = bf(divide(sum, total > 0 ? total : 1.0f));
}
} // namespace

void attend(const void* q, const void* cache, const int* ids, float* parts, float* lse, void* output,
            int rows, int splits, int capacity, bool packed, cudaStream_t stream) {
    const dim3 grid(splits, rows);
    if (packed)
        partial<true><<<grid, 128, 0, stream>>>(static_cast<const u32*>(q), static_cast<const unsigned char*>(cache),
                                                ids, parts, lse, capacity);
    else
        partial<false><<<grid, 128, 0, stream>>>(static_cast<const u32*>(q), static_cast<const unsigned char*>(cache),
                                                 ids, parts, lse, capacity);
    merge<<<rows * 16, 256, 0, stream>>>(parts, lse, static_cast<bf*>(output), splits);
}

namespace {
__device__ float warp_sum(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(full, x, i);
    return x;
}

// The index key has a BF16 rounding point after normalization. KV rows
// contain four independent groups of 128 and do not use a scale floor.
template<bool Index>
__global__ void pack(const bf* input, const bf* weight, const bf* bias, unsigned char* out) {
    const int group = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int offset = group * 128 + col;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = float(input[offset + i]);
    if constexpr (Index) {
        const float mean = warp_sum((v[0] + v[2]) + (v[1] + v[3])) / 128;
        #pragma unroll
        for (float& x : v) x -= mean;
        const float even = __fmaf_rn(v[0], v[0], __fmul_rn(v[2], v[2]));
        const float odd = __fmaf_rn(v[1], v[1], __fmul_rn(v[3], v[3]));
        const float var = __fadd_rn(warp_sum(even + odd) / 128, 1e-6f);
        float inv;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(var));
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = float(bf(__fmaf_rn(__fmul_rn(v[i], inv), float(weight[col + i]), float(bias[col + i]))));
    }
    float peak = Index ? 1e-10f : 0;
    #pragma unroll
    for (float x : v) peak = fmaxf(peak, fabsf(x));
    peak = __int_as_float(__reduce_max_sync(full, __float_as_int(peak)));
    const float ratio = divide(peak, 448.0f);
    const float scale = __uint_as_float((__float_as_uint(ratio) + 0x7fffff) & 0x7f800000);
    unsigned char* row = out + (Index ? group * 132 : group / 4 * 528);
    const int part = Index ? 0 : group % 4;
    if (!col) reinterpret_cast<float*>(row + (Index ? 128 : 512))[part] = scale;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float value = scale > 0 ? divide(v[i], scale) : 0;
        row[128 * part + col + i] = __nv_fp8_e4m3(value).__x;
    }
}

// The query is already projected. Preserve a separate power-of-two E4M3
// scale per head without writing and rereading a temporary packed cache.
__global__ void query_round(const bf* input, float* output) {
    const int base = blockIdx.x * 128 + threadIdx.x * 4;
    float peak = 1e-10f, v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = float(input[base + j]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
    peak = __int_as_float(__reduce_max_sync(full, __float_as_int(peak)));
    const float ratio = __fdiv_rn(peak, 448.f);
    const float scale = __uint_as_float((__float_as_uint(ratio) + 0x7fffff) & 0x7f800000);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        output[base + j] = __fmul_rn(float(__nv_fp8_e4m3(__fdiv_rn(v[j], scale))), scale);
}

__global__ void unpack(const unsigned char* bytes, float* result, int count) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int col = (threadIdx.x % 32) * 4;
    if (row >= count) return;
    const auto* src = bytes + row * 132;
    const float scale = *reinterpret_cast<const float*>(src + 128);
    const float4 raw = static_cast<float4>(*reinterpret_cast<const __nv_fp8x4_e4m3*>(src + col));
    reinterpret_cast<float4*>(result)[row * 32 + col / 4] =
        make_float4(raw.x * scale, raw.y * scale, raw.z * scale, raw.w * scale);
}
} // namespace

void pack_cache(const void* input, const void* weight, const void* bias, uint8_t* out, int count,
                cudaStream_t stream) {
    if (weight)
        pack<true><<<count, 32, 0, stream>>>(static_cast<const bf*>(input), static_cast<const bf*>(weight),
                                            static_cast<const bf*>(bias), out);
    else
        pack<false><<<count * 4, 32, 0, stream>>>(static_cast<const bf*>(input), nullptr, nullptr, out);
}

void round_query(const void* input, float* output, int heads, cudaStream_t stream) {
    query_round<<<heads, 32, 0, stream>>>(static_cast<const bf*>(input), output);
}

void unpack_index(const uint8_t* input, float* result, int count, cudaStream_t stream) {
    unpack<<<(count + 3) / 4, 128, 0, stream>>>(input, result, count);
}
} // namespace strata::nano
