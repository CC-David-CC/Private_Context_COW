#include "strata/kernels/kv_nvfp4.hpp"

#include "strata/kernels/fp8_bits.hpp"

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <climits>
#include <stdexcept>

namespace strata::kernels {
namespace {

__device__ float finite_magnitude(float value) {
    return isnan(value) ? CUDART_INF_F : fabsf(value);
}

__device__ uint8_t encode_e2m1(float value, float scale) {
    const float magnitude = fabsf(value);
    constexpr float midpoint[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
    uint8_t code = 0;
    // Each comparison crosses into the next magnitude. Ties select the
    // even code using scaled midpoints so division cannot move a tie.
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        const float threshold = midpoint[i] * scale;
        code += magnitude > threshold || ((i & 1) && magnitude == threshold);
    }
    return code | (static_cast<uint32_t>(__float_as_int(value)) >> 28 & 8);
}

__device__ void pack_row(const float* row, uint8_t* out, int head_dim) {
    constexpr int lanes_per_scale = nvfp4_scale_group / 2;
    const int i = threadIdx.x;
    const float lo = row[2 * i], hi = row[2 * i + 1];
    float amax = fmaxf(finite_magnitude(lo), finite_magnitude(hi));
    const auto active = __activemask();
    for (int step = lanes_per_scale / 2; step > 0; step /= 2)
        amax = fmaxf(amax, __shfl_xor_sync(active, amax, step, lanes_per_scale));
    const float scale_f32 = fminf(fmaxf(amax * (1.0f / 6.0f), 0x1p-9f), 448.0f);
    const uint8_t code = __nv_cvt_float_to_fp8(scale_f32, __NV_SATFINITE, __NV_E4M3);
    const float scale = f32_from_e4m3fn(code);
    out[i] = encode_e2m1(lo, scale) | (encode_e2m1(hi, scale) << 4);
    if (i % lanes_per_scale == 0)
        out[head_dim / 2 + i / lanes_per_scale] = isfinite(amax) ? code : 0x7f;
}

__global__ void pack_rows(const float* input, uint8_t* packed, int head_dim, uint64_t row_bytes) {
    pack_row(input + uint64_t(blockIdx.x) * head_dim, packed + uint64_t(blockIdx.x) * row_bytes, head_dim);
}

__global__ void append_step(uint8_t* k_pool, uint8_t* v_pool, const int32_t* table, const int32_t* step,
                            const float* k, const float* v, int heads, int page_size, int head_dim,
                            uint64_t row_bytes) {
    const int pos = step[kStepPos];
    const int page = table[pos / page_size];
    if (page < 0) return;
    const int head = blockIdx.x;
    const uint64_t row = (uint64_t(page) * heads + head) * page_size + pos % page_size;
    const bool value = blockIdx.y != 0;
    pack_row((value ? v : k) + uint64_t(head) * head_dim,
             (value ? v_pool : k_pool) + row * row_bytes, head_dim);
}

__global__ void unpack_rows(const uint8_t* packed, float* output, int head_dim, uint64_t row_bytes) {
    const auto* row = packed + uint64_t(blockIdx.x) * row_bytes;
    auto* out = output + uint64_t(blockIdx.x) * head_dim;
    const auto i = threadIdx.x;
    const float scale = f32_from_e4m3fn(row[head_dim / 2 + i / (nvfp4_scale_group / 2)]);
    const uint8_t codes = row[i];
    out[2 * i] = nvfp4_decode_e2m1(codes) * scale;
    out[2 * i + 1] = nvfp4_decode_e2m1(codes >> 4) * scale;
}

void check_geometry(int64_t rows, int head_dim) {
    if (rows < 0 || rows > INT_MAX || head_dim < nvfp4_scale_group || head_dim > 1024 || head_dim % nvfp4_scale_group)
        throw std::invalid_argument("invalid NVFP4 row or head extent");
}

void check_launch() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace

void kv_nvfp4_pack(const float* input, uint8_t* packed, int64_t rows, int head_dim, void* stream) {
    check_geometry(rows, head_dim);
    if (!rows) return;
    pack_rows<<<rows, head_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(input, packed, head_dim,
                                                                         kv_nvfp4_row_bytes(head_dim));
    check_launch();
}

void kv_nvfp4_unpack(const uint8_t* packed, float* output, int64_t rows, int head_dim, void* stream) {
    check_geometry(rows, head_dim);
    if (!rows) return;
    unpack_rows<<<rows, head_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(packed, output, head_dim,
                                                                           kv_nvfp4_row_bytes(head_dim));
    check_launch();
}

void kv_append_nvfp4_step(uint8_t* k_pool, uint8_t* v_pool, const int32_t* table, const int32_t* step,
                          const float* k, const float* v, const QsaShapes& shapes, void* stream) {
    const int head_dim = static_cast<int>(shapes.head_dim);
    append_step<<<dim3(shapes.n_head_kv, 2), head_dim / 2, 0, static_cast<cudaStream_t>(stream)>>>(
        k_pool, v_pool, table, step, k, v, shapes.n_head_kv, shapes.page_size, head_dim, kv_nvfp4_row_bytes(head_dim));
    check_launch();
}

} // namespace strata::kernels
