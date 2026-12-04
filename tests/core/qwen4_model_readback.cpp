#include "strata/core/qwen4_model.hpp"
#include "strata/core/qwen4_ngram.hpp"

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
        const std::array<int32_t, 10> tokens{5, 123, 123, 248044, 88, 248044, 248044, 88, 1045, 248319};
        int32_t previous[2]{-1, -1};
        const auto width = model.geometry().n_embd;
        strata::core::DeviceArena buffer(width * sizeof(float));
        auto* output = static_cast<float*>(buffer.alloc(width * sizeof(float)));
        std::vector<float> host(width);
        std::ofstream embeddings(directory / "ngrams.f32", std::ios::binary);
        for (const auto token : tokens) {
            strata::core::qwen4_ngram_embedding(model, token, previous, output, nullptr);
            const auto status = cudaMemcpy(host.data(), output, width * sizeof(float), cudaMemcpyDeviceToHost);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            if (!embeddings.write(reinterpret_cast<const char*>(host.data()), width * sizeof(float)))
                throw std::runtime_error("cannot record n-gram embedding");
            previous[0] = previous[1];
            previous[1] = token;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
