#include "strata/core/layer.hpp"
#include "strata/core/qwen4_ngram.hpp"

#include <cuda_runtime.h>

#include <array>
#include <fstream>
#include <iostream>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void save(std::ofstream& output, std::span<const float> values) {
    if (!output.write(reinterpret_cast<const char*>(values.data()), values.size_bytes()))
        throw std::runtime_error("cannot record PLE readback");
}

} // namespace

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
            check(cudaMemcpy(bytes.data(), ref->data, bytes.size(), cudaMemcpyDeviceToHost));
            std::ofstream result(directory / name, std::ios::binary);
            if (!result.write(bytes.data(), static_cast<std::streamsize>(bytes.size())))
                throw std::runtime_error(std::string("cannot record device weight ") + name);
        }
        const std::array<int32_t, 10> tokens{5, 123, 123, 248044, 88, 248044, 248044, 88, 1045, 248319};
        int32_t previous[2]{-1, -1};
        const auto& geometry = model.geometry();
        const strata::kernels::PleShape shape{int(geometry.n_embd), int(geometry.hc)};
        const size_t embedding_bytes = size_t(shape.hidden) * sizeof(float);
        const size_t residual_bytes = size_t(shape.channels()) * sizeof(float);
        const size_t history_bytes = strata::kernels::NG_HIST * residual_bytes;
        const size_t scratch_bytes = strata::core::ple_run_scratch_bytes(shape);
        strata::core::DeviceArena buffer(embedding_bytes + residual_bytes + history_bytes + scratch_bytes + 1024);
        strata::core::PleRun ple;
        ple.w = strata::core::qwen4_ple_weights(model);
        ple.emb_dev = static_cast<float*>(buffer.alloc(embedding_bytes));
        ple.hist = static_cast<float*>(buffer.alloc(history_bytes));
        ple.scratch = static_cast<float*>(buffer.alloc(scratch_bytes));
        ple.externally_staged = true;
        auto* residual = static_cast<float*>(buffer.alloc(residual_bytes));
        check(cudaMemset(ple.hist, 0, history_bytes));
        std::vector<float> embedding(shape.hidden), host(shape.channels());
        std::ofstream embeddings(directory / "ngrams.f32", std::ios::binary);
        std::ofstream residuals(directory / "ple-residual.f32", std::ios::binary);
        for (size_t step = 0; step < tokens.size(); ++step) {
            const auto token = tokens[step];
            strata::core::qwen4_ngram_embedding(model, token, previous, ple.emb_dev, nullptr);
            check(cudaMemcpy(embedding.data(), ple.emb_dev, embedding_bytes, cudaMemcpyDeviceToHost));
            save(embeddings, embedding);
            for (int i = 0; i < shape.channels(); ++i)
                host[i] = (int((i * 11 + step * 7) % 127) - 63) / 128.0f;
            check(cudaMemcpy(residual, host.data(), residual_bytes, cudaMemcpyHostToDevice));
            strata::core::ple_apply(ple, shape, residual, nullptr);
            check(cudaMemcpy(host.data(), residual, residual_bytes, cudaMemcpyDeviceToHost));
            save(residuals, host);
            previous[0] = previous[1];
            previous[1] = token;
        }
        std::vector<float> history(history_bytes / sizeof(float));
        check(cudaMemcpy(history.data(), ple.hist, history_bytes, cudaMemcpyDeviceToHost));
        std::ofstream final_history(directory / "ple-history.f32", std::ios::binary);
        save(final_history, history);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
