#include "strata/core/qwen4_text.hpp"

#include "strata/core/branch_driver.hpp"
#include "strata/core/expert_source.hpp"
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

struct SessionResources {
    SessionState state;
    cudaStream_t stream = nullptr;

    SessionResources() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~SessionResources() {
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

struct SessionSizes {
    uint64_t state, embedding, logits, experts, parts, ple;

    SessionSizes(const Qwen4Model& m, int64_t cells)
        : state(session_bytes(m.geometry(), cells, m.experts_used())),
          embedding(m.geometry().n_embd * sizeof(float)),
          logits(m.vocabulary() * sizeof(float)),
          experts(m.experts_used() * m.geometry().n_ff * sizeof(float)),
          parts(m.experts_used() * embedding),
          ple(ple_run_scratch_bytes({int(m.geometry().n_embd), int(m.geometry().hc)})) {}

    uint64_t total() const { return state + 2 * embedding + logits + experts + parts + ple + 2048; }
};

class DirectTextSession {
public:
    DirectTextSession(const Qwen4Model& model, int64_t capacity, int device = 0)
        : model_(model), sizes_(model, capacity), buffers_(sizes_.total(), device) {
        auto& s = resources_.state;
        const auto& g = model_.geometry();
        const auto k = model_.experts_used();
        if (!session_init(g, capacity, k, buffers_.alloc(sizes_.state), s))
            throw std::runtime_error("Qwen4 session initialization failed");
        input_ = allocate(sizes_.embedding);
        logits_ = allocate(sizes_.logits);
        experts_ = {model.device_experts(), allocate(sizes_.experts), allocate(sizes_.parts),
                    model.precision() == "fp8"};
        s.ple.w = qwen4_ple_weights(model);
        s.ple.layer = model.ple_layer();
        s.ple.hist = s.ple_hist;
        s.ple.scratch = allocate(sizes_.ple);
        s.ple.emb_dev = allocate(sizes_.embedding);
        s.ple.externally_staged = true;
        session_zero(s, g, nullptr, stream());
        layer_set_native_bf16(true);
        strata::kernels::gr_set_native_mmvf(true);
    }

    bool forward(std::span<const int32_t> tokens, int64_t position, std::span<float> frontier, std::string& error) {
        if (tokens.empty() || position < 0 || position >= state().max_cells ||
            tokens.size() > size_t(state().max_cells - position) || frontier.size_bytes() != sizes_.logits) {
            error = "invalid Qwen4 forward extent";
            return false;
        }
        for (const auto token : tokens)
            if (token < 0 || token >= model_.vocabulary()) { error = "invalid Qwen4 token ID"; return false; }
        auto& s = state();
        const auto& g = model_.geometry();
        const auto& w = model_.weights();
        try {
            for (const auto token : tokens) {
                if (!embed_row(w, g, token, input_, stream(), error)) return false;
                for (int64_t c = 0; c < g.hc; ++c)
                    check(cudaMemcpyAsync(s.R + c * g.n_embd, input_, sizes_.embedding,
                                          cudaMemcpyDeviceToDevice, stream()));
                qwen4_ngram_embedding(model_, token, s.ple_prev, s.ple.emb_dev, stream());
                if (!session_token(w, g, position++, 0, s, nullptr, stream(), false, error, &experts_)) return false;
                // Each QSA layer reuses its pinned step and position inputs on the next token.
                check(cudaStreamSynchronize(stream()));
                s.ple_prev[0] = s.ple_prev[1];
                s.ple_prev[1] = token;
            }
            if (!lm_head(w, g, s.block, logits_, stream(), error)) return false;
            check(cudaMemcpyAsync(frontier.data(), logits_, sizes_.logits, cudaMemcpyDeviceToHost, stream()));
            check(cudaStreamSynchronize(stream()));
            for (const float logit : frontier)
                if (!std::isfinite(logit)) throw std::runtime_error("nonfinite Qwen4 logit");
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }

    SessionState& state() { return resources_.state; }
    cudaStream_t stream() const { return resources_.stream; }

private:
    float* allocate(uint64_t bytes) { return static_cast<float*>(buffers_.alloc(bytes)); }

    const Qwen4Model& model_;
    SessionSizes sizes_;
    DeviceArena buffers_;
    SessionResources resources_;
    float* input_ = nullptr;
    float* logits_ = nullptr;
    ResidentRoutedExperts experts_{};
};

int32_t parse_id(std::string_view input) {
    int32_t value;
    const auto end = input.data() + input.size();
    const auto result = std::from_chars(input.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0)
        throw std::invalid_argument("expected a nonnegative integer");
    return value;
}

} // namespace

int qwen4_logits_probe(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "usage: strata-branch --qwen4-logits CHECKPOINT MODEL_PLAN OUTPUT TOKEN...\n";
        return 2;
    }
    try {
        std::vector<int32_t> tokens;
        for (int i = 5; i < argc; ++i) tokens.push_back(parse_id(argv[i]));
        if (std::filesystem::exists(argv[4])) throw std::runtime_error("Qwen4 logit output already exists");
        std::ifstream plan(argv[3]);
        const Qwen4Model model(argv[2], plan, 0, 2ull << 30);
        if (tokens.size() > size_t(model.max_context())) throw std::invalid_argument("Qwen4 context exceeds model limit");
        DirectTextSession run(model, tokens.size());
        std::vector<float> host(model.vocabulary());
        std::ofstream output(argv[4], std::ios::binary);
        if (!output) throw std::runtime_error("cannot open Qwen4 logit output");
        std::string error;
        for (size_t pos = 0; pos < tokens.size(); ++pos) {
            if (!run.forward(std::span(tokens).subspan(pos, 1), pos, host, error)) throw std::runtime_error(error);
            if (!output.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(float)))
                throw std::runtime_error("cannot write Qwen4 logits");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen4 logit probe failed: " << error.what() << '\n';
        return 1;
    }
}

int qwen4_branch(int argc, char** argv) {
    if (argc != 5 && (argc != 7 || std::string_view(argv[5]) != "--gpu")) {
        std::cerr << "usage: strata-branch --qwen4-native CHECKPOINT MODEL_PLAN MAX_CELLS [--gpu ORDINAL]\n";
        return 2;
    }
    try {
        const int64_t capacity = parse_id(argv[4]);
        const int device = argc == 7 ? parse_id(argv[6]) : 0;
        std::ifstream plan(argv[3]);
        const Qwen4Model model(argv[2], plan, device, 2ull << 30);
        if (capacity < 1 || capacity > model.max_context()) throw std::invalid_argument("invalid Qwen4 context capacity");
        DirectTextSession run(model, capacity, device);
        ExpertDispatch dispatch{};
        return branch_driver(model.weights(), model.geometry(), run.state(), {}, nullptr, nullptr, nullptr,
                             dispatch, 0, nullptr, nullptr, nullptr, 1, run.stream(), {}, {}, {}, 0,
                             [&](auto tokens, auto position, auto frontier, auto& error) {
                                 return run.forward(tokens, position, frontier, error);
                             });
    } catch (const std::exception& error) {
        std::cerr << "Qwen4 branch initialization failed: " << error.what() << '\n';
        return 1;
    }
}

} // namespace strata::core
