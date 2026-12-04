#pragma once

#include <cstdint>

#include "strata/kernels/qsa.hpp"

namespace strata::kernels {

inline constexpr int nvfp4_scale_group = 16;

// One head row stores packed E2M1 values followed by E4M3 scales, one per
// sixteen values. The Qwen4 checkpoint uses scale 1 at the outer tensor level.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr uint64_t kv_nvfp4_row_bytes(int head_dim) {
    return head_dim / 2 + head_dim / nvfp4_scale_group;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline float nvfp4_decode_e2m1(uint8_t value) {
    const uint8_t code = value & 7;
    const float magnitude = code <= 4 ? float(code) * 0.5f : code == 7 ? 6.0f : float(code - 2);
    return value & 8 ? -magnitude : magnitude;
}

void kv_nvfp4_pack(const float* input, uint8_t* packed, int64_t rows, int head_dim, void* stream);
void kv_nvfp4_unpack(const uint8_t* packed, float* output, int64_t rows, int head_dim, void* stream);

// Append post-rotation K and V for the device step's logical position.
void kv_append_nvfp4_step(uint8_t* k_pool, uint8_t* v_pool, const int32_t* table, const int32_t* step,
                          const float* k, const float* v, const QsaShapes& shapes, void* stream);

} // namespace strata::kernels
