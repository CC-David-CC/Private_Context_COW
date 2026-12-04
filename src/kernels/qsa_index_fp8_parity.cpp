// The packed E4M3 dot products are compared against decoded FP64 arithmetic.
#include "strata/kernels/qsa_index_fp8.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T>
T* upload(const std::vector<T>& data) {
    T* pointer = nullptr;
    check(cudaMalloc(&pointer, data.size() * sizeof(T)));
    check(cudaMemcpy(pointer, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return pointer;
}
} // namespace

int main() {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major < 12 || !strata::kernels::qsa_fp8_index_supported()) return 77;

    constexpr int dim = 128, heads = 4, rows = 513;
    std::mt19937 seed(727175);
    std::uniform_real_distribution<float> values(-4, 4);
    std::vector<float> query(heads * dim);
    std::vector<__nv_fp8_e4m3> pooled(rows * dim);
    for (auto& value : query) value = values(seed);
    for (auto& value : pooled) value = __nv_fp8_e4m3(values(seed));
    auto* q_device = upload(query);
    auto* k_device = upload(pooled);
    auto* q_codes = upload(std::vector<uint8_t>(query.size()));
    std::vector<float> scores(rows + 1);
    auto* scores_device = upload(scores);
    strata::kernels::qsa_fp8_index_score(reinterpret_cast<const uint8_t*>(k_device), q_device, q_codes,
                                         rows, true, scores_device, nullptr);
    check(cudaMemcpy(scores.data(), scores_device, scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (auto& value : query) value = float(__nv_fp8_e4m3(value));
    double worst = 0;
    for (int row = 0; row < rows; ++row) {
        double expected = 0;
        for (int head = 0; head < heads; ++head) {
            double dot = 0;
            for (int d = 0; d < dim; ++d)
                dot += double(query[head * dim + d]) * double(float(pooled[row * dim + d]));
            expected += std::max(dot, 0.0);
        }
        if (!std::isfinite(scores[row])) return 1;
        worst = std::max(worst, std::abs(scores[row] - expected));
    }
    std::printf("Compared %d E4M3 index scores against FP64, largest absolute error %.9g\n", rows, worst);
    check(cudaFree(q_device));
    check(cudaFree(k_device));
    check(cudaFree(q_codes));
    check(cudaFree(scores_device));
    return worst > 0.0005 || scores.back() != 1e9f;
}
