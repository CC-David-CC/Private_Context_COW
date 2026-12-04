#pragma once

namespace strata::kernels {

/// Contiguous row-major gate, up and down matrices. FP8 uses row-major F32
/// scales with one value per 128x128 weight block.
struct RoutedExpertWeights {
    const void* matrix[3]{};
    const float* scale[3]{};
};

/// Compute one token's selected expert outputs in router-slot order. All
/// pointers refer to device memory. The caller owns k * intermediate scratch
/// floats and k * hidden output floats.
void routed_expert_parts(const RoutedExpertWeights* experts, bool fp8, const int* ids,
                         const float* input, int hidden, int intermediate, int k,
                         float* scratch, float* parts, void* stream);

} // namespace strata::kernels
