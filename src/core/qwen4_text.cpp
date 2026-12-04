#include "strata/core/qwen4_text.hpp"

#include "strata/core/qwen4_ngram.hpp"
#include "strata/core/session.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>

namespace strata::core {
namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw CudaError(cudaGetErrorString(status), static_cast<int>(status));
}

struct ProbeSession {
    SessionState state;
    cudaStream_t stream = nullptr;

    ProbeSession() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~ProbeSession() {
        cudaStreamSynchronize(stream);
        session_release(state);
        for (int64_t i = 0; state.qsa_states && i < state.qsa_alloc; ++i) {
            auto& qsa = state.qsa_states[state.qsa_ord0 + i];
            if (qsa.host_step) cudaFreeHost(qsa.host_step);
            if (qsa.host_pos) cudaFreeHost(qsa.host_pos);
        }
        delete[] state.qsa_states;
        cudaStreamDestroy(stream);
    }
};

} // namespace

int qwen4_logits_probe(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: strata-branch --qwen4-logits CHECKPOINT MODEL_PLAN OUTPUT TOKEN...\n";
        return 2;
    }
    try {
        std::vector<int32_t> tokens;
        for (int i = 5; i < argc; ++i) {
            const std::string_view input(argv[i]);
            int32_t token;
            const auto end = input.data() + input.size();
            const auto result = std::from_chars(input.data(), end, token);
            if (result.ec != std::errc{} || result.ptr != end || token < 0)
                throw std::invalid_argument("invalid Qwen4 token ID");
            tokens.push_back(token);
        }
        if (std::filesystem::exists(argv[4])) throw std::runtime_error("Qwen4 logit output already exists");
        std::ifstream plan(argv[3]);
        const Qwen4Model model(argv[2], plan, 0, 2ull << 30);
        const auto& g = model.geometry();
        if (tokens.size() > size_t(model.max_context())) throw std::invalid_argument("Qwen4 context exceeds model limit");
        for (const int32_t token : tokens)
            if (token >= model.vocabulary()) throw std::invalid_argument("Qwen4 token exceeds vocabulary");
        const auto k = model.experts_used();
        const auto state_bytes = session_bytes(g, tokens.size(), k);
        const auto part_bytes = k * g.n_embd * sizeof(float);
        const auto intermediate_bytes = k * g.n_ff * sizeof(float);
        const auto embedding_bytes = g.n_embd * sizeof(float);
        const auto logits_bytes = model.vocabulary() * sizeof(float);
        const strata::kernels::PleShape ple_shape{int(g.n_embd), int(g.hc)};
        const auto ple_bytes = ple_run_scratch_bytes(ple_shape);
        DeviceArena device(state_bytes + part_bytes + intermediate_bytes + 2 * embedding_bytes + logits_bytes +
                           ple_bytes + 2048);
        ProbeSession run;
        auto& s = run.state;
        if (!session_init(g, tokens.size(), k, device.alloc(state_bytes), s))
            throw std::runtime_error("Qwen4 session initialization failed");
        float* input = static_cast<float*>(device.alloc(embedding_bytes));
        float* logits = static_cast<float*>(device.alloc(logits_bytes));
        const ResidentRoutedExperts experts{model.device_experts(),
            static_cast<float*>(device.alloc(intermediate_bytes)), static_cast<float*>(device.alloc(part_bytes)),
            model.precision() == "fp8"};
        s.ple.w = qwen4_ple_weights(model);
        s.ple.layer = model.ple_layer();
        s.ple.hist = s.ple_hist;
        s.ple.scratch = static_cast<float*>(device.alloc(ple_bytes));
        s.ple.emb_dev = static_cast<float*>(device.alloc(embedding_bytes));
        s.ple.externally_staged = true;
        const auto stream = run.stream;
        session_zero(s, g, nullptr, stream);

        std::vector<float> host(model.vocabulary());
        std::ofstream output(argv[4], std::ios::binary);
        if (!output) throw std::runtime_error("cannot open Qwen4 logit output");
        layer_set_native_bf16(true);
        strata::kernels::gr_set_native_mmvf(true);
        std::string error;
        for (size_t pos = 0; pos < tokens.size(); ++pos) {
            const auto token = tokens[pos];
            if (!embed_row(model.weights(), g, token, input, stream, error)) throw std::runtime_error(error);
            for (int64_t c = 0; c < g.hc; ++c)
                check(cudaMemcpyAsync(s.R + c * g.n_embd, input, embedding_bytes, cudaMemcpyDeviceToDevice, stream));
            qwen4_ngram_embedding(model, token, s.ple_prev, s.ple.emb_dev, stream);
            if (!session_token(model.weights(), g, pos, 0, s, nullptr, stream, true, error, &experts) ||
                !lm_head(model.weights(), g, s.block, logits, stream, error))
                throw std::runtime_error(error);
            check(cudaMemcpyAsync(host.data(), logits, logits_bytes, cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            for (const float logit : host)
                if (!std::isfinite(logit)) throw std::runtime_error("nonfinite Qwen4 logit");
            if (!output.write(reinterpret_cast<const char*>(host.data()), logits_bytes))
                throw std::runtime_error("cannot write Qwen4 logits");
            s.ple_prev[0] = s.ple_prev[1];
            s.ple_prev[1] = token;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen4 logit probe failed: " << error.what() << '\n';
        return 1;
    }
}

} // namespace strata::core
