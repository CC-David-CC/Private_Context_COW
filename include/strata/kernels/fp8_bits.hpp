#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_FP8_HD __host__ __device__
#else
#define STRATA_FP8_HD
#endif

namespace strata::kernels {

STRATA_FP8_HD inline float f32_from_e4m3fn(uint8_t bits) {
    const int exponent = (bits >> 3) & 15;
    const int mantissa = bits & 7;
    if (exponent == 15 && mantissa == 7) return NAN;
    const float value = exponent ? ldexpf(float(8 + mantissa), exponent - 10)
                                 : ldexpf(float(mantissa), -9);
    return bits & 128 ? -value : value;
}

} // namespace strata::kernels
#undef STRATA_FP8_HD
