#pragma once

#include "strata/kernels/ngram.hpp"

namespace strata::kernels {

struct NgramDeviceRows {
    const uint8_t* value[PLE_N_HEADS];
};

void ngram_gather_device(NgramDeviceRows rows, int width, bool fp8, float scale, float* output, void* stream);

} // namespace strata::kernels
