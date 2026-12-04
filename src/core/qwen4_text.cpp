#include "strata/core/qwen4_text.hpp"

#include "strata/core/branch_driver.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/qwen4_ngram.hpp"
#include "strata/core/session.hpp"
#include "strata/core/vision_layout.hpp"
#include "strata/kernels/mrope.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string_view>

namespace strata::core {
namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw CudaError(cudaGetErrorString(status), static_cast<int>(status));
}

struct SessionResources {
    SessionState state;
    cudaStream_t stream = nullptr;
    bool owns_positions = false;

    SessionResources() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~SessionResources() {
        cudaStreamSynchronize(stream);
        if (owns_positions) strata::kernels::mrope_table_set(nullptr);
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
    uint64_t state, embedding, logits, experts, parts, ple, batch, positions;

    SessionSizes(const Qwen4Model& m, int64_t cells, int64_t chunk, bool vision)
        : state(session_bytes(m.geometry(), cells, m.experts_used())),
          embedding(m.geometry().n_embd * sizeof(float)),
          logits(m.vocabulary() * sizeof(float)),
          experts(m.experts_used() * m.geometry().n_ff * sizeof(float)),
          parts(m.experts_used() * embedding),
          ple(ple_run_scratch_bytes({int(m.geometry().n_embd), int(m.geometry().hc)})),
          batch(chunk > 1 ? chunk * m.geometry().hc * embedding : 0),
          positions(vision ? cells * 3 * sizeof(int32_t) : 0) {}

    uint64_t total() const { return state + 2 * embedding + logits + experts + parts + ple + batch + positions + 2048; }
};

class DirectTextSession {
public:
    DirectTextSession(const Qwen4Model& model, int64_t capacity, int device = 0, int64_t prefill_chunk = 1,
                      bool vision = false)
        : model_(model), chunk_(prefill_chunk), sizes_(model, capacity, chunk_, vision), buffers_(sizes_.total(), device) {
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
        if (sizes_.batch) residuals_ = allocate(sizes_.batch);
        if (vision) {
            auto* positions = static_cast<int32_t*>(buffers_.alloc(sizes_.positions));
            const auto identity = vision_layout({}, {}, capacity, model.vocabulary(), g.n_embd, 1024);
            check(cudaMemcpy(positions, identity.positions.data(), sizes_.positions, cudaMemcpyHostToDevice));
            strata::kernels::mrope_table_set(positions);
            resources_.owns_positions = true;
        }
        session_zero(s, g, nullptr, stream());
        layer_set_fused_gr(false);
        layer_set_native_bf16(true);
        strata::kernels::gr_set_native_mmvf(true);
    }

    bool forward(std::span<const int32_t> tokens, int64_t position, std::span<float> frontier, std::string& error,
                 bool prefill = false, std::span<const float* const> image_rows = {}) {
        if (tokens.empty() || position < 0 || position >= state().max_cells ||
            tokens.size() > size_t(state().max_cells - position) || frontier.size_bytes() != sizes_.logits) {
            error = "invalid Qwen4 forward extent";
            return false;
        }
        if (!image_rows.empty() && (!prefill || !resources_.owns_positions || image_rows.size() != tokens.size())) {
            error = "invalid Qwen4 image rows";
            return false;
        }
        for (const auto token : tokens)
            if (token < 0 || token >= model_.vocabulary()) { error = "invalid Qwen4 token ID"; return false; }
        auto& s = state();
        const auto& g = model_.geometry();
        const auto& w = model_.weights();
        try {
            if (prefill && residuals_) {
                while (!tokens.empty()) {
                    const auto count = std::min(tokens.size(), size_t(chunk_));
                    const auto rows = image_rows.empty() ? image_rows : image_rows.first(count);
                    if (!prefill_layers(tokens.first(count), position, rows, error)) return false;
                    forward_tokens_ += count;
                    position += count;
                    tokens = tokens.subspan(count);
                    if (!image_rows.empty()) image_rows = image_rows.subspan(count);
                }
            } else {
                for (size_t i = 0; i < tokens.size(); ++i) {
                    const auto token = tokens[i];
                    if (!embed(token, s.R, image_rows.empty() ? nullptr : image_rows[i], error)) return false;
                    qwen4_ngram_embedding(model_, token, s.ple_prev, s.ple.emb_dev, stream());
                    if (!session_token(w, g, position++, 0, s, nullptr, stream(), false, error, &experts_)) return false;
                    // Each QSA layer reuses its pinned inputs on the next token.
                    check(cudaStreamSynchronize(stream()));
                    ++forward_tokens_;
                    s.ple_prev[0] = s.ple_prev[1];
                    s.ple_prev[1] = token;
                }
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
    uint64_t forward_tokens() const { return forward_tokens_; }

private:
    float* allocate(uint64_t bytes) { return static_cast<float*>(buffers_.alloc(bytes)); }

    bool embed(int32_t token, float* residual, const float* image_row, std::string& error) {
        const auto& g = model_.geometry();
        if (image_row) check(cudaMemcpyAsync(input_, image_row, sizes_.embedding, cudaMemcpyHostToDevice, stream()));
        else if (!embed_row(model_.weights(), g, token, input_, stream(), error)) return false;
        for (int64_t c = 0; c < g.hc; ++c)
            check(cudaMemcpyAsync(residual + c * g.n_embd, input_, sizes_.embedding,
                                  cudaMemcpyDeviceToDevice, stream()));
        return true;
    }

    bool prefill_layers(std::span<const int32_t> tokens, int64_t position,
                        std::span<const float* const> image_rows, std::string& error) {
        const auto& g = model_.geometry();
        auto& s = state();
        const auto width = g.hc_dim();
        const auto bytes = width * sizeof(float);
        for (size_t i = 0; i < tokens.size(); ++i)
            if (!embed(tokens[i], residuals_ + i * width, image_rows.empty() ? nullptr : image_rows[i], error)) return false;
        int32_t previous[2]{s.ple_prev[0], s.ple_prev[1]};
        for (int64_t layer = 0; layer < g.n_layers; ++layer) {
            for (size_t i = 0; i < tokens.size(); ++i) {
                auto* row = residuals_ + i * width;
                check(cudaMemcpyAsync(s.R, row, bytes, cudaMemcpyDeviceToDevice, stream()));
                if (layer == s.ple.layer) {
                    qwen4_ngram_embedding(model_, tokens[i], previous, s.ple.emb_dev, stream());
                    previous[0] = previous[1];
                    previous[1] = tokens[i];
                }
                if (!session_layer_token(model_.weights(), g, layer, position + i, 0, s, nullptr, stream(),
                                         error, &experts_)) return false;
                if (layer + 1 < g.n_layers)
                    check(cudaMemcpyAsync(row, s.R, bytes, cudaMemcpyDeviceToDevice, stream()));
                if (is_qsa_layer(g, layer)) check(cudaStreamSynchronize(stream()));
            }
        }
        check(cudaStreamSynchronize(stream()));
        s.ple_prev[0] = previous[0];
        s.ple_prev[1] = previous[1];
        return true;
    }

    const Qwen4Model& model_;
    int64_t chunk_;
    SessionSizes sizes_;
    DeviceArena buffers_;
    SessionResources resources_;
    float* input_ = nullptr;
    float* logits_ = nullptr;
    float* residuals_ = nullptr;
    ResidentRoutedExperts experts_{};
    uint64_t forward_tokens_ = 0;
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
        std::cerr << "usage: strata-branch --qwen4-logits CHECKPOINT MODEL_PLAN OUTPUT"
                     " [--last] [--gpu ORDINAL] TOKEN...\n";
        return 2;
    }
    try {
        std::vector<int32_t> tokens;
        int next = 5, device = 0;
        bool last_only = false;
        if (std::string_view(argv[next]) == "--last") { last_only = true; ++next; }
        if (next < argc && std::string_view(argv[next]) == "--gpu") {
            if (++next == argc) throw std::invalid_argument("missing Qwen4 GPU ordinal");
            device = parse_id(argv[next++]);
        }
        for (int i = next; i < argc; ++i) tokens.push_back(parse_id(argv[i]));
        if (tokens.empty()) throw std::invalid_argument("Qwen4 logit probe needs at least one token");
        if (std::filesystem::exists(argv[4])) throw std::runtime_error("Qwen4 logit output already exists");
        std::ifstream plan(argv[3]);
        const Qwen4Model model(argv[2], plan, device, 2ull << 30);
        if (tokens.size() > size_t(model.max_context())) throw std::invalid_argument("Qwen4 context exceeds model limit");
        DirectTextSession run(model, tokens.size(), device);
        std::vector<float> host(model.vocabulary());
        std::ofstream output(argv[4], std::ios::binary);
        if (!output) throw std::runtime_error("cannot open Qwen4 logit output");
        std::string error;
        if (last_only) {
            if (!run.forward(tokens, 0, host, error)) throw std::runtime_error(error);
            if (!output.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(float)))
                throw std::runtime_error("cannot write Qwen4 logits");
            output.close();
            if (!output) throw std::runtime_error("cannot finish Qwen4 logit output");
            const auto consumed = run.forward_tokens();
            std::cout << "{\"forward_tokens\":" << consumed << ",\"consumed\":" << consumed
                      << ",\"position_max\":" << consumed - 1 << ",\"logits_bytes\":" << host.size() * sizeof(float)
                      << "}\n";
            return 0;
        }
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
    if (argc < 5 || argc > 10) {
        std::cerr << "usage: strata-branch --qwen4-native CHECKPOINT MODEL_PLAN MAX_CELLS"
                     " [--prefill-chunk SIZE] [--gpu ORDINAL] [--vision]\n";
        return 2;
    }
    try {
        const int64_t capacity = parse_id(argv[4]);
        int device = 0;
        int64_t chunk = 1;
        bool vision = false;
        for (int i = 5; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--vision") { vision = true; continue; }
            if (++i == argc) throw std::invalid_argument("missing Qwen4 worker option value");
            const auto value = parse_id(argv[i]);
            if (option == "--gpu") device = value;
            else if (option == "--prefill-chunk") chunk = value;
            else throw std::invalid_argument("unknown Qwen4 worker option");
        }
        if (chunk < 1 || chunk > capacity)
            throw std::invalid_argument("Qwen4 prefill chunk exceeds the context capacity");
        const auto checkpoint = std::filesystem::canonical(argv[2]);
        std::ifstream plan_file(argv[3], std::ios::binary);
        if (!plan_file) throw std::runtime_error("cannot open Qwen4 model plan");
        const std::string plan_bytes{std::istreambuf_iterator<char>(plan_file), std::istreambuf_iterator<char>()};
        std::istringstream plan(plan_bytes);
        const Qwen4Model model(checkpoint, plan, device, 2ull << 30);
        if (capacity < 1 || capacity > model.max_context()) throw std::invalid_argument("invalid Qwen4 context capacity");
        const auto plan_tag = session_hash64(plan_bytes.data(), plan_bytes.size(), 0);
        const auto state_contract = "qwen4-gdn-qsa-ple-v1/rope-fp32/" + model.precision() + "/" +
            checkpoint.generic_string() + "/" + std::to_string(plan_tag) + "/" + std::to_string(chunk) +
            (vision ? "/mrope" : "");
        DirectTextSession run(model, capacity, device, chunk, vision);
        ExpertDispatch dispatch{};
        return branch_driver(model.weights(), model.geometry(), run.state(), {}, nullptr, nullptr, nullptr,
                             dispatch, 0, nullptr, nullptr, nullptr, chunk, run.stream(), {}, {}, {}, 0,
                             [&](auto tokens, auto position, bool prefill, auto image_rows, auto frontier, auto& error) {
                                 return run.forward(tokens, position, frontier, error, prefill, image_rows);
                             }, state_contract);
    } catch (const std::exception& error) {
        std::cerr << "Qwen4 branch initialization failed: " << error.what() << '\n';
        return 1;
    }
}

} // namespace strata::core
