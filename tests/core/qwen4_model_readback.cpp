#include "strata/core/qwen4_model.hpp"

#include <cuda_runtime.h>

#include <array>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: qwen4_model_readback CHECKPOINT MODEL_PLAN OUTPUT_DIR\n";
        return 2;
    }
    try {
        std::ifstream plan(argv[2]);
        const strata::core::Qwen4Model model(argv[1], plan, 0, 2ull << 30);
        const auto directory = std::filesystem::path(argv[3]);
        if (!std::filesystem::create_directory(directory)) throw std::runtime_error("output directory already exists");
        constexpr std::array names{
            "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "blk.0.ssm_conv1d.weight",
            "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_dt.bias", "blk.0.ssm_a",
            "blk.0.ssm_norm.weight", "blk.0.hc_attn_norm.weight", "blk.1.ple_conv1d.weight",
            "blk.1.ple_norm_conv.weight", "blk.3.indexer.q_norm.weight", "output_hc_norm.weight"};
        std::vector<char> bytes;
        for (const auto* name : names) {
            const auto* ref = model.weights().find(name);
            if (!ref || !ref->data) throw std::runtime_error(std::string("missing device weight ") + name);
            bytes.resize(ref->bytes);
            const auto status = cudaMemcpy(bytes.data(), ref->data, bytes.size(), cudaMemcpyDeviceToHost);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            std::ofstream result(directory / name, std::ios::binary);
            if (!result.write(bytes.data(), static_cast<std::streamsize>(bytes.size())))
                throw std::runtime_error(std::string("cannot record device weight ") + name);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
