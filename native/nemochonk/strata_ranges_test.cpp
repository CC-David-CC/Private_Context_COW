// Exercise both entry points on a tiny CUDA fixture without model downloads.
#include "strata/core/checkpoint_weights.hpp"

#include <cuda_runtime.h>
#include <cstring>
#include <iostream>
#include <sstream>

using strata::core::CheckpointWeights;

namespace {
constexpr auto legacy = "strata-checkpoint-ranges-v1\n";
constexpr auto nano = "strata-nano-ranges-v1\n";
const std::string old_rows =
    "w device F8_E4M3 fixture.safetensors 0 2 2 16 1 16 s\n"
    "s device F32 fixture.safetensors 32 2 2 1 0 0 -\n";
const std::string pair =
    "p.weight device MXFP4_PAIR fixture.safetensors 0 2 2 16 1 32 p.weight_scale\n";
const std::string exponent =
    "p.weight_scale device E8M0 fixture.safetensors 32 2 2 1 0 0 -\n";
const std::string trunk =
    "q.weight device MX_BF16 fixture.safetensors 64 2 2 32 1 32 q.qscale_weight\n";
const std::string scale =
    "q.qscale_weight device F32 fixture.safetensors 192 2 2 1 0 0 -\n";

void run(const char* path, bool use_nano, const std::string& text, const std::string& error = {}) {
    std::istringstream plan(text);
    try {
        auto weights = use_nano
            ? std::make_unique<CheckpointWeights>(CheckpointWeights::NanoRanges{}, path, plan, 0, 0, true)
            : std::make_unique<CheckpointWeights>(path, plan, 0, 0, true);
        if (!error.empty()) throw std::logic_error("unexpected acceptance");
        for (const auto& [name, range] : weights->tensors()) {
            std::vector<unsigned char> bytes(range.bytes);
            if (cudaMemcpy(bytes.data(), range.device_data, range.bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::logic_error("fixture copy failed");
            for (size_t i = 0; i < bytes.size(); ++i)
                if (bytes[i] != i + range.offset) throw std::logic_error("bad fixture bytes for " + name);
        }
    } catch (const std::runtime_error& e) {
        if (error.empty() || !std::strstr(e.what(), error.c_str())) throw;
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    auto test = [&](bool mode, const std::string& text, const std::string& error = {}) {
        run(argv[1], mode, text, error);
    };
    test(false, legacy + old_rows);
    test(true, nano + scale + pair + trunk + exponent);
    test(false, nano + pair + exponent, "unrecognized");
    test(true, legacy + old_rows, "unrecognized");
    test(false, legacy + pair + exponent, "unsupported checkpoint dtype");
    test(true, nano + old_rows, "unsupported Nano dtype");
    test(true, nano + pair, "invalid Nano scale");
    test(true, nano + exponent, "orphan Nano exponent");
    test(true, nano + trunk, "invalid Nano scale");
    test(true, nano + scale, "orphan Nano trunk scale");
    test(true, nano + std::string(pair).replace(pair.find("1 32"), 4, "1 31") + exponent, "invalid Nano scale");
    test(true, nano + trunk + std::string(scale).replace(scale.find("2 1 0"), 3, "2 2"), "invalid Nano scale");
    test(true, nano + pair + std::string(exponent).replace(exponent.find("32 2"), 2, "31"), "overlapping");
    test(false, legacy + old_rows);
    std::cout << "legacy and Nano range controls passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
