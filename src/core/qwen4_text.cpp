#include "strata/core/qwen4_text.hpp"
#include "strata/core/qwen4_loop.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/branch_driver.hpp"
#include "strata/core/branch_session.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/qwen4_ngram.hpp"
#include "strata/core/session.hpp"
#include "strata/core/vision_layout.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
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

void require_blackwell_cache_device(int device) {
#if defined(STRATA_USE_HIP)
    (void)device;
    throw std::invalid_argument("Qwen4 compressed cache requires CUDA on SM 12.0 or later");
#else
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    if (properties.major < 12)
        throw std::invalid_argument("Qwen4 compressed cache requires CUDA on SM 12.0 or later");
#endif
}

struct SessionResources {
    struct RecurrentSegment {
        int64_t first, end;
        cudaGraphExec_t exec = nullptr;
    };
    SessionState state;
    cudaStream_t stream = nullptr;
    bool owns_positions = false;
    std::vector<RecurrentSegment> recurrent_segments;

    SessionResources() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~SessionResources() {
        cudaStreamSynchronize(stream);
        for (const auto& segment : recurrent_segments)
            if (segment.exec) cudaGraphExecDestroy(segment.exec);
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
    uint64_t state, embedding, logits, experts, parts, ple, batch, positions, window;

    SessionSizes(const Qwen4Model& m, int64_t cells, int64_t chunk, bool vision, int64_t verify, QsaStateOptions cache, const ModelGeometry& geometry)
        : state(session_bytes(geometry, cells, m.experts_used(), 0, -1, cache)),
          embedding(m.geometry().n_embd * sizeof(float)),
          logits(m.vocabulary() * sizeof(float)),
          experts(m.experts_used() * m.geometry().n_ff * sizeof(float)),
          parts(m.experts_used() * embedding),
          ple(ple_run_scratch_bytes({int(m.geometry().n_embd), int(m.geometry().hc)})),
          batch(std::max(chunk, verify) > 1 ? std::max(chunk, verify) * m.geometry().hc * embedding : 0),
          positions(vision ? cells * 3 * sizeof(int32_t) : 0), window(verify) {}

    uint64_t total() const {
        return state + 2 * embedding + logits + experts + parts + ple + batch + positions +
               window * (embedding + logits) + 2048;
    }
};

using SaveWindowRow = std::function<void(size_t row, int64_t layer)>;
using TeachDraft = std::function<bool(int32_t token, int64_t position, const float* residual, std::string&)>;

class Qwen4HeadLora {
public:
    static constexpr uint64_t rank = 8;

    Qwen4HeadLora(const std::string& path, const std::string& base, const Qwen4Model& model) {
        const uint64_t hidden = model.geometry().n_embd;
        const uint64_t vocabulary = model.vocabulary();
        const uint64_t bytes = rank * (hidden + vocabulary) * sizeof(float);
        if (model.precision() != "bf16" || base.size() != 64 ||
            base.find_first_not_of("0123456789abcdef") != std::string::npos ||
            std::filesystem::file_size(path) > bytes + (64 << 10))
            throw std::invalid_argument("Qwen4 head LoRA requires a bounded adapter on the pinned BF16 base");
        const GgufFile file(path);
        const auto metadata = [&](const char* key, const std::string& value) {
            const auto* field = file.get(key);
            return field && field->type == MetaType::STRING && field->s == value;
        };
        const auto* alpha = file.get("adapter.lora.alpha");
        if (!metadata("general.architecture", "qwen4_moe") || !metadata("general.type", "adapter") ||
            !metadata("adapter.type", "lora") || !metadata("pcc.training.base_sha256", base) ||
            !alpha || alpha->type != MetaType::F32 || alpha->f != rank || file.tensors().size() != 2)
            throw std::invalid_argument("Qwen4 rank-eight head adapter metadata differs from the pinned profile");
        const auto load = [&](const char* name, std::vector<uint64_t> shape) {
            const auto* entry = file.find(name);
            const auto payload = file.file_size() - file.data_start();
            const auto size = shape[0] * shape[1] * sizeof(float);
            if (!entry || entry->type != 0 || entry->shape != shape || entry->offset > payload ||
                size > payload - entry->offset)
                throw std::invalid_argument("Qwen4 head adapter tensor differs from the pinned geometry");
            std::vector<float> values(size / sizeof(float));
            std::memcpy(values.data(), file.tensor_data(*entry), size);
            if (!std::all_of(values.begin(), values.end(), [](float value) { return std::isfinite(value); }))
                throw std::invalid_argument("Qwen4 head adapter contains nonfinite weights");
            return values;
        };
        a_ = load("output.weight.lora_a", {hidden, rank});
        b_ = load("output.weight.lora_b", {rank, vocabulary});
        tag_ = session_hash64(a_.data(), a_.size() * sizeof(float), 0);
        tag_ = session_hash64(b_.data(), b_.size() * sizeof(float), tag_);
    }

    void apply(std::span<const float> hidden, std::span<float> logits) const {
        std::array<float, rank> inner{};
        for (size_t row = 0; row < rank; ++row) {
            const float* weight = a_.data() + row * hidden.size();
            for (size_t col = 0; col < hidden.size(); ++col)
                inner[row] = std::fma(weight[col], hidden[col], inner[row]);
        }
        for (size_t row = 0; row < logits.size(); ++row) {
            const float* weight = b_.data() + row * rank;
            float update = 0;
            for (size_t col = 0; col < rank; ++col)
                update = std::fma(weight[col], inner[col], update);
            logits[row] += update;
        }
    }

    uint64_t tag() const { return tag_; }

private:
    std::vector<float> a_, b_;
    uint64_t tag_ = 0;
};

struct LoopOptions {
    std::string artifact, coda;
    int passes = 0;

    std::unique_ptr<LoopAdapter> load(const Qwen4Model& model, int device) const {
        if (artifact.empty()) return {};
        auto loop = std::make_unique<LoopAdapter>();
        const auto& g = model.geometry();
        std::string error;
        if (!loop->load(artifact, coda, passes, g.n_embd, g.hc, g.n_layers, 1, device, error))
            throw std::invalid_argument(error);
        if ((loop->core_end() - loop->core_start()) % g.qsa_interval)
            throw std::invalid_argument("Loop core must contain complete QSA/GDN groups");
        return loop;
    }
};

constexpr int64_t qwen4_max_image_rows = 4096;

ModelGeometry execution_geometry(ModelGeometry g, const LoopAdapter* loop) {
    if (loop) g.n_layers += (loop->passes() - 1) * (loop->core_end() - loop->core_start());
    return g;
}

class DirectTextSession : private BlockOutputAdapter {
public:
    DirectTextSession(const Qwen4Model& model, int64_t capacity, int device = 0, int64_t prefill_chunk = 1,
                      bool vision = false, int64_t verify = 0, QsaStateOptions cache = {},
                      const Qwen4HeadLora* adapter = nullptr, bool recurrent_graphs = false, LoopAdapter* loop = nullptr)
        : model_(model), loop_(loop), geometry_(execution_geometry(model.geometry(), loop)),
          chunk_(prefill_chunk), sizes_(model, capacity, chunk_, vision, verify, cache, geometry_),
          buffers_(sizes_.total() + (loop ? 2 * geometry_.hc_dim() * sizeof(float) : 0), device), adapter_(adapter), adapter_input_(adapter ? model.geometry().n_embd : 0) {
        auto& s = resources_.state;
        const auto& g = model_.geometry();
        const auto k = model_.experts_used();
        if (!session_init(geometry_, capacity, k, buffers_.alloc(sizes_.state), s, 0, -1, cache))
            throw std::runtime_error("Qwen4 session initialization failed");
        if (loop_) {
            if (vision || recurrent_graphs || adapter || prefill_chunk != 1 || cache.nvfp4 || cache.fp8_indexer)
                throw std::invalid_argument("Loop requires serial text prefill and materialized residuals");
            anchor_ = allocate(g.hc_dim() * sizeof(float));
            previous_ = allocate(g.hc_dim() * sizeof(float));
            s.block.output_adapter = this;
        }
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
        if (sizes_.window) {
            window_mixed_ = allocate(sizes_.window * sizes_.embedding);
            window_logits_ = allocate(sizes_.window * sizes_.logits);
        }
        if (vision) {
            auto* positions = static_cast<int32_t*>(buffers_.alloc(sizes_.positions));
            const auto identity = vision_layout({}, {}, capacity, model.vocabulary(), g.n_embd, qwen4_max_image_rows);
            check(cudaMemcpy(positions, identity.positions.data(), sizes_.positions, cudaMemcpyHostToDevice));
            strata::kernels::mrope_table_set(positions);
            resources_.owns_positions = true;
        }
        session_zero(s, g, nullptr, stream());
        layer_set_fused_gr(false);
        layer_set_native_bf16(true);
        strata::kernels::gr_set_native_mmvf(true);
        if (recurrent_graphs) capture_recurrent_segments();
    }

    bool forward(std::span<const int32_t> tokens, int64_t position, std::span<float> frontier, std::string& error,
                 bool prefill = false, std::span<const float* const> image_rows = {}, const TeachDraft& teach = {},
                 std::span<float> head_input = {}) {
        if (tokens.empty() || position < 0 || position >= state().max_cells ||
            tokens.size() > size_t(state().max_cells - position) ||
            (!frontier.empty() && frontier.size_bytes() != sizes_.logits)) {
            error = "invalid Qwen4 forward extent";
            return false;
        }
        if (!head_input.empty() && (frontier.empty() || head_input.size_bytes() != sizes_.embedding)) {
            error = "invalid Qwen4 output head features";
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
            if (prefill && chunk_ > 1) {
                while (!tokens.empty()) {
                    const auto count = std::min(tokens.size(), size_t(chunk_));
                    const auto rows = image_rows.empty() ? image_rows : image_rows.first(count);
                    if (teach && position && !teach(tokens.front(), position - 1, s.R, error)) return false;
                    if (!prefill_layers(tokens.first(count), position, rows, error, nullptr, bool(teach))) return false;
                    if (teach) {
                        for (size_t i = 1; i < count; ++i)
                            if (!teach(tokens[i], position + i - 1, residuals_ + (i - 1) * g.hc_dim(), error)) return false;
                    }
                    forward_tokens_ += count;
                    position += count;
                    tokens = tokens.subspan(count);
                    if (!image_rows.empty()) image_rows = image_rows.subspan(count);
                }
            } else {
                for (size_t i = 0; i < tokens.size(); ++i) {
                    const auto token = tokens[i];
                    if (teach && position && !teach(token, position - 1, s.R, error)) return false;
                    if (!embed(token, s.R, image_rows.empty() ? nullptr : image_rows[i], error)) return false;
                    qwen4_ngram_embedding(model_, token, s.ple_prev, s.ple.emb_dev, stream());
                    if (loop_) {
                        after_think_ = after_think_ || token == 248069;
                        loop_->set_after_think(after_think_);
                    }
                    if (!run_token(position++, error)) return false;
                    // Each QSA layer reuses its pinned inputs on the next token.
                    check(cudaStreamSynchronize(stream()));
                    ++forward_tokens_;
                    s.ple_prev[0] = s.ple_prev[1];
                    s.ple_prev[1] = token;
                }
            }
            if (frontier.empty()) return true;
            if (!lm_head(w, g, s.block, logits_, stream(), error)) return false;
            check(cudaMemcpyAsync(frontier.data(), logits_, sizes_.logits, cudaMemcpyDeviceToHost, stream()));
            if (head_input.empty()) head_input = adapter_input_;
            if (!head_input.empty())
                check(cudaMemcpyAsync(head_input.data(), s.block.mixed, sizes_.embedding, cudaMemcpyDeviceToHost, stream()));
            check(cudaStreamSynchronize(stream()));
            if (adapter_) adapter_->apply(head_input, frontier);
            for (const float logit : frontier)
                if (!std::isfinite(logit)) throw std::runtime_error("nonfinite Qwen4 logit");
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }

    const ModelGeometry& geometry() const { return geometry_; }

    void set_loop_prefix(BranchSession& branch) {
        if (loop_) after_think_ = branch.contains_token(248069);
    }

    SessionState& state() { return resources_.state; }
    cudaStream_t stream() const { return resources_.stream; }
    uint64_t forward_tokens() const { return forward_tokens_; }

    // Run the same per-cell operators as serial decode. Keep the last-layer
    // residuals and share a single output-weight traversal across the window.
    bool verify(std::span<const int32_t> tokens, int64_t position, std::span<float> frontiers,
                const SaveWindowRow& save, std::string& error) {
        if (!window_logits_ || tokens.empty() || tokens.size() > sizes_.window ||
            position < 0 || position >= state().max_cells || tokens.size() > size_t(state().max_cells - position) ||
            frontiers.size_bytes() != tokens.size() * sizes_.logits) {
            error = "invalid Qwen4 verification extent";
            return false;
        }
        const auto& g = model_.geometry();
        if (loop_) {
            // Run each candidate through every logical pass. A rejected suffix can
            // then be discarded at any acknowledged token, including a coda switch.
            for (size_t row = 0; row < tokens.size(); ++row) {
                if (!forward(tokens.subspan(row, 1), position + row, {}, error)) return false;
                check(cudaMemcpyAsync(residuals_ + row * g.hc_dim(), state().R, g.hc_dim() * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream()));
                if (row + 1 < tokens.size())
                    for (int64_t slot = 0; slot < geometry_.n_layers; ++slot) save(row, slot);
            }
        } else {
            if (!prefill_layers(tokens, position, {}, error, &save)) return false;
            forward_tokens_ += tokens.size();
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            auto block = state().block;
            block.R = residuals_ + i * g.hc_dim();
            block.mixed = window_mixed_ + i * g.n_embd;
            if (!lm_head_mix(model_.weights(), g, block, stream(), error)) return false;
        }
        const auto* head = model_.weights().find("output.weight");
        strata::kernels::bf16_gemv_fp32_mmvf_multi(window_mixed_, g.n_embd,
            static_cast<const uint16_t*>(head->data), window_logits_, model_.vocabulary(),
            g.n_embd, model_.vocabulary(), tokens.size(), stream());
        check(cudaMemcpyAsync(frontiers.data(), window_logits_, frontiers.size_bytes(), cudaMemcpyDeviceToHost, stream()));
        check(cudaStreamSynchronize(stream()));
        if (!std::all_of(frontiers.begin(), frontiers.end(), [](float value) { return std::isfinite(value); })) {
            error = "nonfinite Qwen4 verification frontier";
            return false;
        }
        return true;
    }

    const float* verified_residual(size_t row) const { return residuals_ + row * model_.geometry().hc_dim(); }

private:
    void capture_recurrent_segments() {
        const auto& geometry = model_.geometry();
        auto& segments = resources_.recurrent_segments;
        check(cudaStreamSynchronize(stream()));
        for (int64_t first = 0; first < geometry.n_layers;) {
            if (is_qsa_layer(geometry, first)) {
                ++first;
                continue;
            }
            int64_t end = first + 1;
            while (end < geometry.n_layers && !is_qsa_layer(geometry, end)) ++end;
            auto& segment = segments.emplace_back(SessionResources::RecurrentSegment{first, end});
            std::string error;
            // Recurrent layers read fixed session buffers. Attention still runs with the live
            // token position and the branch's current page table outside the captured segments.
            check(cudaStreamBeginCapture(stream(), cudaStreamCaptureModeThreadLocal));
            bool captured = true;
            try {
                for (int64_t layer = first; layer < end && captured; ++layer)
                    captured = session_layer_token(model_.weights(), geometry, layer, 0, 0, state(),
                                                   nullptr, stream(), error, &experts_);
            } catch (...) {
                cudaGraph_t discarded = nullptr;
                cudaStreamEndCapture(stream(), &discarded);
                if (discarded) cudaGraphDestroy(discarded);
                throw;
            }
            cudaGraph_t graph = nullptr;
            const auto ended = cudaStreamEndCapture(stream(), &graph);
            if (!captured || ended != cudaSuccess) {
                if (graph) cudaGraphDestroy(graph);
                if (!captured) throw std::runtime_error("Qwen4 recurrent graph capture: " + error);
                check(ended);
            }
            const auto instantiated = cudaGraphInstantiate(&segment.exec, graph, 0);
            cudaGraphDestroy(graph);
            check(instantiated);
            first = end;
        }
    }

    void apply(bool ffn, int64_t layer, const float* input, float* output, void* stream) override {
        loop_->lora_add(ffn, pass_, layer, input, output, 1, static_cast<cudaStream_t>(stream));
    }

    bool run_loop(int64_t position, std::string& error) {
        const auto& g = model_.geometry();
        auto* residual = state().R;
        const auto bytes = g.hc_dim() * sizeof(float);
        int64_t state_layer = 0;
        const auto layer = [&](int64_t weight_layer) {
            return session_layer_token(model_.weights(), geometry_, weight_layer, position, 0,
                                       state(), nullptr, stream(), error, &experts_, state_layer++);
        };
        const auto copy = [&](float* dst, const float* src) {
            check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream()));
        };
        pass_ = 0;
        for (int64_t i = 0; i < loop_->core_end(); ++i) {
            if (i == loop_->core_start()) copy(anchor_, residual);
            if (!layer(i)) return false;
        }
        for (pass_ = 1; pass_ < loop_->passes(); ++pass_) {
            copy(previous_, residual);
            copy(residual, anchor_);
            for (int64_t i = loop_->core_start(); i < loop_->core_end(); ++i) {
                loop_->mixer(i, residual, previous_, 1, stream());
                if (!layer(i)) return false;
            }
        }
        pass_ = 0;
        for (int64_t i = loop_->core_end(); i < g.n_layers; ++i)
            if (!layer(i)) return false;
        return true;
    }

    bool run_token(int64_t position, std::string& error) {
        if (loop_) return run_loop(position, error);
        const auto& weights = model_.weights();
        const auto& geometry = model_.geometry();
        const auto& segments = resources_.recurrent_segments;
        if (segments.empty())
            return session_token(weights, geometry, position, 0, state(), nullptr, stream(), false, error, &experts_);
        auto segment = segments.begin();
        for (int64_t layer = 0; layer < geometry.n_layers;) {
            if (segment != segments.end() && layer == segment->first) {
                check(cudaGraphLaunch(segment->exec, stream()));
                layer = segment->end;
                ++segment;
            } else {
                if (!session_layer_token(weights, geometry, layer, position, 0, state(), nullptr, stream(), error, &experts_))
                    return false;
                ++layer;
            }
        }
        return true;
    }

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
                        std::span<const float* const> image_rows, std::string& error, const SaveWindowRow* save = nullptr,
                        bool retain_residuals = false) {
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
                if (layer + 1 < g.n_layers || save || retain_residuals)
                    check(cudaMemcpyAsync(row, s.R, bytes, cudaMemcpyDeviceToDevice, stream()));
                if (save && i + 1 < tokens.size()) (*save)(i, layer);
                if (is_qsa_layer(g, layer)) check(cudaStreamSynchronize(stream()));
            }
        }
        check(cudaStreamSynchronize(stream()));
        s.ple_prev[0] = previous[0];
        s.ple_prev[1] = previous[1];
        return true;
    }

    const Qwen4Model& model_;
    LoopAdapter* loop_;
    ModelGeometry geometry_;
    int pass_ = 0;
    bool after_think_ = false;
    float* anchor_ = nullptr;
    float* previous_ = nullptr;
    int64_t chunk_;
    SessionSizes sizes_;
    DeviceArena buffers_;
    SessionResources resources_;
    float* input_ = nullptr;
    float* logits_ = nullptr;
    float* residuals_ = nullptr;
    float* window_mixed_ = nullptr;
    float* window_logits_ = nullptr;
    const Qwen4HeadLora* adapter_;
    std::vector<float> adapter_input_;
    ResidentRoutedExperts experts_{};
    uint64_t forward_tokens_ = 0;
};

class DirectDraftSession {
public:
    DirectDraftSession(const Qwen4Model& model, const Qwen4MtpWeights& weights, int64_t capacity, int device,
                       QsaStateOptions cache = {})
        : draft_(weights), embedding_bytes_(draft_.geometry.n_embd * sizeof(float)),
          residual_bytes_(draft_.geometry.hc_dim() * sizeof(float)), logits_bytes_(model.vocabulary() * sizeof(float)),
          resources_bytes_(session_bytes(draft_.geometry, capacity, model.experts_used(), 0, -1, cache)),
          expert_bytes_(model.experts_used() * draft_.geometry.n_ff * sizeof(float)),
          parts_bytes_(model.experts_used() * embedding_bytes_),
          buffers_(resources_bytes_ + 2 * (embedding_bytes_ + residual_bytes_) + logits_bytes_ +
                   expert_bytes_ + parts_bytes_ + 2048, device) {
        auto& state = resources_.state;
        if (!session_init(draft_.geometry, capacity, model.experts_used(), buffers_.alloc(resources_bytes_), state, 0, -1, cache))
            throw std::runtime_error("Qwen4 MTP session initialization failed");
        experts_ = {draft_.device_experts, allocate(expert_bytes_), allocate(parts_bytes_), model.precision() == "fp8"};
        embedding_ = allocate(embedding_bytes_);
        projected_embedding_ = allocate(embedding_bytes_);
        hidden_ = allocate(residual_bytes_);
        projected_hidden_ = allocate(residual_bytes_);
        logits_ = allocate(logits_bytes_);
        session_zero(state, draft_.geometry, nullptr, resources_.stream);
    }

    bool forward(int32_t token, int64_t position, const float* hidden, std::span<float> frontier, std::string& error) {
        using namespace strata::kernels;
        const auto& g = draft_.geometry;
        const auto& w = draft_.weights;
        auto& s = resources_.state;
        const auto stream = resources_.stream;
        if (position < 0 || position >= s.max_cells || (!frontier.empty() && frontier.size_bytes() != logits_bytes_)) {
            error = "invalid Qwen4 MTP forward extent";
            return false;
        }
        if (!embed_row(w, g, token, embedding_, stream, error)) return false;
        check(cudaMemcpyAsync(hidden_, hidden, residual_bytes_, cudaMemcpyDeviceToDevice, stream));
        constexpr float eps = 1e-6f;
        const auto gamma = [&](const char* name) { return static_cast<const float*>(w.find(name)->data); };
        const auto matrix = [&](const char* name) { return static_cast<const uint16_t*>(w.find(name)->data); };
        rms_norm_weighted(embedding_, gamma("pre_fc_norm_embedding.weight"), 1, g.n_embd, eps, stream);
        rms_norm_weighted(hidden_, gamma("pre_fc_norm_hidden.weight"), 1, g.hc_dim(), eps, stream);
        bf16_gemv_fp32_mmvf(embedding_, matrix("fc_embedding.weight"), projected_embedding_, g.n_embd, g.n_embd, stream);
        bf16_gemv_fp32_mmvf_multi(hidden_, g.n_embd, matrix("fc_hidden.weight"), projected_hidden_,
                                g.n_embd, g.n_embd, g.n_embd, g.hc, stream);
        add_streams_broadcast(projected_hidden_, projected_embedding_, s.R, g.n_embd, g.hc, 1, stream);
        if (!session_token(w, g, position, 0, s, nullptr, stream, false, error, &experts_)) return false;
        if (!frontier.empty()) {
            if (!lm_head(w, g, s.block, logits_, stream, error)) return false;
            check(cudaMemcpyAsync(frontier.data(), logits_, logits_bytes_, cudaMemcpyDeviceToHost, stream));
        }
        check(cudaStreamSynchronize(stream));
        ++forward_tokens_;
        return true;
    }

    bool capture_prefix(ConversationCheckpoint& prefix, std::string& error) const {
        return conversation_checkpoint_save(prefix, resources_.state, draft_.geometry, error);
    }

    bool restore_prefix(const ConversationCheckpoint& prefix, std::string& error) {
        return conversation_checkpoint_restore(prefix, resources_.state, draft_.geometry, error);
    }

    const float* residual() const { return resources_.state.R; }
    uint64_t forward_tokens() const { return forward_tokens_; }
    QsaState& qsa() { return resources_.state.qsa_states[0]; }

private:
    float* allocate(uint64_t bytes) { return static_cast<float*>(buffers_.alloc(bytes)); }

    const Qwen4MtpWeights& draft_;
    uint64_t embedding_bytes_, residual_bytes_, logits_bytes_, resources_bytes_, expert_bytes_, parts_bytes_;
    DeviceArena buffers_;
    SessionResources resources_;
    ResidentRoutedExperts experts_{};
    float* embedding_ = nullptr;
    float* projected_embedding_ = nullptr;
    float* hidden_ = nullptr;
    float* projected_hidden_ = nullptr;
    float* logits_ = nullptr;
    uint64_t forward_tokens_ = 0;
};

class DirectWindowSnapshots {
public:
    DirectWindowSnapshots(SessionState& state, const ModelGeometry& g, size_t rows, int device)
        : state_(state), geometry_(g), sizes_(checked_sizes(state, g)),
          qsa_bytes_(sizes_.tail + sizes_.dead + sizes_.block_pos),
          gdn_bytes_(sizes_.gdn / state.gdn_alloc),
          row_bytes_(sizes_.gdn + sizes_.ple + state.qsa_alloc * qsa_bytes_),
          storage_(rows * row_bytes_, device) {}

    void save(size_t row, int64_t layer, cudaStream_t stream) {
        auto* const base = row_data(row);
        const auto interval = geometry_.qsa_interval;
        if (is_qsa_layer(geometry_, layer)) {
            const auto ordinal = layer / interval;
            const auto& qsa = state_.qsa_states[ordinal];
            auto* indexer = base + sizes_.gdn + sizes_.ple + ordinal * qsa_bytes_;
            copy(indexer, qsa.idx_tail, sizes_.tail, stream);
            copy(indexer + sizes_.tail, qsa.idx_dead, sizes_.dead, stream);
            copy(indexer + sizes_.tail + sizes_.dead, qsa.idx_block_pos, sizes_.block_pos, stream);
        } else {
            const auto ordinal = layer - layer / interval;
            const auto* states = reinterpret_cast<const uint8_t*>(state_.gdn_state);
            copy(base + ordinal * gdn_bytes_, states + ordinal * gdn_bytes_, gdn_bytes_, stream);
        }
        if (layer == state_.ple.layer) copy(base + sizes_.gdn, state_.ple_hist, sizes_.ple, stream);
    }

    void restore(size_t row, int64_t consumed, const float* residual, int32_t previous, int32_t latest,
                 cudaStream_t stream) {
        const auto* const base = row_data(row);
        copy(state_.gdn_state, base, sizes_.gdn, stream);
        copy(state_.ple_hist, base + sizes_.gdn, sizes_.ple, stream);
        copy(state_.R, residual, geometry_.hc_dim() * sizeof(float), stream);
        const auto spare = consumed / strata::kernels::qsa_real_shapes().idx_block;
        for (int64_t i = 0; i < state_.qsa_alloc; ++i) {
            const auto& layer = state_.qsa_states[state_.qsa_ord0 + i];
            const auto* indexer = base + sizes_.gdn + sizes_.ple + i * qsa_bytes_;
            copy(layer.idx_tail, indexer, sizes_.tail, stream);
            copy(layer.idx_dead, indexer + sizes_.tail, sizes_.dead, stream);
            copy(layer.idx_block_pos, indexer + sizes_.tail + sizes_.dead, sizes_.block_pos, stream);
            const auto index_row = qsa_indexer_row_bytes(layer, geometry_.idx_key_dim);
            auto* const row_ptr = qsa_indexer_pool(layer) + spare * index_row;
            if (layer.idx_fp8) check(cudaMemsetAsync(row_ptr, 0, index_row, stream));
            else copy(row_ptr, layer.idx_dead, sizes_.dead, stream);
        }
        state_.ple_prev[0] = previous;
        state_.ple_prev[1] = latest;
        check(cudaStreamSynchronize(stream));
    }

private:
    static ConversationStateSizes checked_sizes(const SessionState& state, const ModelGeometry& g) {
        ConversationStateSizes sizes;
        std::string error;
        if (!conversation_session_sizes(g, state, sizes, error)) throw std::runtime_error(error);
        if (state.layer_lo != 0 || state.layer_hi != g.n_layers || !state.gdn_alloc || !state.ple_hist)
            throw std::runtime_error("Qwen4 window state requires a complete trunk session");
        return sizes;
    }

    static void copy(void* target, const void* source, size_t bytes, cudaStream_t stream) {
        check(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToDevice, stream));
    }

    uint8_t* row_data(size_t row) { return static_cast<uint8_t*>(storage_.base()) + row * row_bytes_; }

    SessionState& state_;
    ModelGeometry geometry_;
    ConversationStateSizes sizes_;
    size_t qsa_bytes_, gdn_bytes_, row_bytes_;
    DeviceArena storage_;
};

int32_t parse_id(std::string_view input) {
    int32_t value;
    const auto end = input.data() + input.size();
    const auto result = std::from_chars(input.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0)
        throw std::invalid_argument("expected a nonnegative integer");
    return value;
}

int32_t greedy(std::span<const float> logits) {
    if (logits.empty() || !std::all_of(logits.begin(), logits.end(), [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("nonfinite or empty Qwen4 greedy frontier");
    return std::distance(logits.begin(), std::max_element(logits.begin(), logits.end()));
}

class DirectMtpWindow {
public:
    DirectMtpWindow(DirectTextSession& target, DirectDraftSession& draft, const Qwen4Model& model,
                    size_t depth, int device)
        : target_(target), draft_(draft), snapshots_(target.state(), target.geometry(), depth, device), depth_(depth),
          vocab_(model.vocabulary()), frontiers_((depth + 1) * vocab_),
          draft_logits_(vocab_), final_(vocab_) {}

    bool run(BranchSession& branch, size_t limit, std::span<const int32_t> eos, const BranchTokenProgress& progress,
             BranchWindowReport& report, std::string& error) {
        target_.set_loop_prefix(branch);
        const auto position = branch.ids().size();
        const auto is_eos = [&](int32_t token) { return std::find(eos.begin(), eos.end(), token) != eos.end(); };
        const auto anchor = greedy(branch.logits());
        const size_t reserve = is_eos(anchor) ? 1 : std::min(depth_ + 1, limit);
        if (!reserve || !branch.begin(position, reserve, error)) return false;
        std::vector<int32_t> tokens{anchor};
        const auto draft_frontier = reserve > 1 ? std::span(draft_logits_) : std::span<float>{};
        if (!draft_.forward(anchor, position - 1, target_.state().R, draft_frontier, error)) return false;
        for (size_t i = 1; i < reserve; ++i) {
            tokens.push_back(greedy(draft_logits_));
            if (is_eos(tokens.back()) || i + 1 == reserve) break;
            if (i == 1) {
                draft_prefix_.ids.assign(branch.ids().begin() + 1, branch.ids().end());
                draft_prefix_.ids.push_back(anchor);
                if (!draft_.capture_prefix(draft_prefix_, error)) return false;
            }
            if (!draft_.forward(tokens.back(), position + i - 1, draft_.residual(), draft_logits_, error)) return false;
        }
        if (tokens.size() > 2 && !draft_.restore_prefix(draft_prefix_, error)) return false;

        size_t verified = 1;
        if (tokens.size() == 1) {
            if (!target_.forward(tokens, position, frontier(0), error)) return false;
        } else {
            const SaveWindowRow save = [&](size_t row, int64_t layer) { snapshots_.save(row, layer, target_.stream()); };
            if (!target_.verify(tokens, position, std::span(frontiers_).first(tokens.size() * vocab_), save, error))
                return false;
            for (; verified < tokens.size(); ++verified)
                if (tokens[verified] != greedy(frontier(verified - 1))) break;
        }

        size_t emitted = 0;
        for (; emitted < verified;) {
            bool stop = false;
            const auto token = tokens[emitted++];
            if (!progress(token, position + emitted, stop)) {
                error = "invalid MTP window acknowledgment";
                return false;
            }
            if (stop) break;
        }
        if (emitted < reserve && !branch.restrict_text_window(emitted, [&] {
                if (emitted < tokens.size())
                    snapshots_.restore(emitted - 1, position + emitted, target_.verified_residual(emitted - 1),
                        emitted > 1 ? tokens[emitted - 2] : branch.ids().back(), tokens[emitted - 1], target_.stream());
                return true;
            }, error)) return false;
        for (size_t i = 1; i < emitted; ++i)
            if (!draft_.forward(tokens[i], position + i - 1, target_.verified_residual(i - 1), {}, error)) return false;

        report = {emitted, tokens.size(), tokens.size() - 1};
        const auto accepted = frontier(emitted - 1);
        std::copy(accepted.begin(), accepted.end(), final_.begin());
        tokens.resize(emitted);
        return branch.finish(tokens, final_, error);
    }

private:
    std::span<float> frontier(size_t row) { return std::span(frontiers_).subspan(row * vocab_, vocab_); }

    DirectTextSession& target_;
    DirectDraftSession& draft_;
    DirectWindowSnapshots snapshots_;
    size_t depth_, vocab_;
    std::vector<float> frontiers_, draft_logits_, final_;
    ConversationCheckpoint draft_prefix_;
};

} // namespace

int qwen4_logits_probe(int argc, char** argv, bool mtp) {
    if (argc < 6) {
        std::cerr << "usage: strata-branch " << (mtp ? "--qwen4-mtp-logits" : "--qwen4-logits")
                  << " CHECKPOINT MODEL_PLAN OUTPUT " << (mtp ? "[--draft-tail DEPTH]" : "[--last]")
                  << " [--loop-adapter FILE PASSES CODA] [--head-input OUTPUT] [--head-lora ADAPTER BASE_SHA256]"
                  << " [--nvfp4-kv] [--fp8-indexer] [--recurrent-graphs] [--gpu ORDINAL] TOKEN...\n";
        return 2;
    }
    try {
        std::vector<int32_t> tokens;
        int next = 5, device = 0;
        int32_t draft_tail = 1;
        bool last_only = false, recurrent_graphs = false;
        std::string head_input_path, adapter_path, adapter_base;
        LoopOptions loop_options;
        QsaStateOptions cache;
        while (next < argc && std::string_view(argv[next]).starts_with("--")) {
            const std::string_view option(argv[next++]);
            if (option == "--last" && !mtp) { last_only = true; continue; }
            if (option == "--nvfp4-kv") { cache.nvfp4 = true; continue; }
            if (option == "--fp8-indexer") { cache.fp8_indexer = true; continue; }
            if (option == "--recurrent-graphs" && !mtp) { recurrent_graphs = true; continue; }
            if (next == argc) throw std::invalid_argument("missing Qwen4 logit probe option value");
            if (option == "--loop-adapter" && !mtp && loop_options.artifact.empty() && next + 2 < argc) {
                loop_options.artifact = argv[next++];
                loop_options.passes = parse_id(argv[next++]);
                loop_options.coda = argv[next++];
            } else if (option == "--gpu") device = parse_id(argv[next++]);
            else if (option == "--draft-tail" && mtp) draft_tail = parse_id(argv[next++]);
            else if (option == "--head-input" && !mtp && head_input_path.empty()) head_input_path = argv[next++];
            else if (option == "--head-lora" && !mtp && adapter_path.empty() && next + 1 < argc) {
                adapter_path = argv[next++];
                adapter_base = argv[next++];
            }
            else throw std::invalid_argument("unknown Qwen4 logit probe option");
        }
        if (!head_input_path.empty() && (!last_only || cache.nvfp4 || cache.fp8_indexer || !adapter_path.empty() ||
                std::filesystem::absolute(head_input_path) == std::filesystem::absolute(argv[4]) ||
                std::filesystem::exists(head_input_path)))
            throw std::invalid_argument("Qwen4 head input export requires a fresh path and uncompressed base frontier");
        if (!adapter_path.empty() && (cache.nvfp4 || cache.fp8_indexer))
            throw std::invalid_argument("Qwen4 head LoRA uses the base cache formats");
        if (cache.nvfp4 || cache.fp8_indexer) require_blackwell_cache_device(device);
        for (int i = next; i < argc; ++i) tokens.push_back(parse_id(argv[i]));
        if (tokens.empty()) throw std::invalid_argument("Qwen4 logit probe needs at least one token");
        if (mtp && (!draft_tail || size_t(draft_tail) >= tokens.size()))
            throw std::invalid_argument("Qwen4 MTP needs a trunk prefix and at least one following token");
        if (std::filesystem::exists(argv[4])) throw std::runtime_error("Qwen4 logit output already exists");
        std::ifstream plan(argv[3]);
        const Qwen4Model model(argv[2], plan, device, 2ull << 30);
        if (mtp && !model.draft()) throw std::invalid_argument("Qwen4 MTP requires a model plan with --mtp-device");
        if (tokens.size() > size_t(model.max_context())) throw std::invalid_argument("Qwen4 context exceeds model limit");
        if (!head_input_path.empty() && model.precision() != "bf16")
            throw std::invalid_argument("Qwen4 head input export requires the BF16 checkpoint");
        std::unique_ptr<Qwen4HeadLora> adapter;
        if (!adapter_path.empty()) adapter = std::make_unique<Qwen4HeadLora>(adapter_path, adapter_base, model);
        auto loop = loop_options.load(model, device);
        DirectTextSession run(model, tokens.size(), device, 1, false, 0, cache, adapter.get(), recurrent_graphs, loop.get());
        std::vector<float> host(model.vocabulary());
        std::ofstream output(argv[4], std::ios::binary);
        if (!output) throw std::runtime_error("cannot open Qwen4 logit output");
        std::string error;
        if (mtp) {
            DirectDraftSession draft(model, *model.draft(), tokens.size() - 1, device, cache);
            const auto prefix = tokens.size() - draft_tail;
            for (size_t pos = 0; pos + 1 < tokens.size(); ++pos) {
                if (pos < prefix && !run.forward(std::span(tokens).subspan(pos, 1), pos, {}, error))
                    throw std::runtime_error(error);
                const auto* hidden = pos < prefix ? run.state().R : draft.residual();
                if (!draft.forward(tokens[pos + 1], pos, hidden, host, error)) throw std::runtime_error(error);
                for (const float logit : host)
                    if (!std::isfinite(logit)) throw std::runtime_error("nonfinite Qwen4 MTP logit");
                if (!output.write(reinterpret_cast<const char*>(host.data()), host.size() * sizeof(float)))
                    throw std::runtime_error("cannot write Qwen4 MTP logits");
            }
            output.close();
            if (!output) throw std::runtime_error("cannot finish Qwen4 MTP logit output");
            std::cout << "{\"trunk_forwards\":" << run.forward_tokens() << ",\"draft_forwards\":"
                      << tokens.size() - 1 << ",\"draft_tail\":" << draft_tail << "}\n";
            return 0;
        }
        if (last_only) {
            std::vector<float> head_input(head_input_path.empty() ? 0 : model.geometry().n_embd);
            if (!run.forward(tokens, 0, host, error, false, {}, {}, head_input)) throw std::runtime_error(error);
            if (!head_input.empty()) {
                std::ofstream features(head_input_path, std::ios::binary);
                features.write(reinterpret_cast<const char*>(head_input.data()), head_input.size() * sizeof(float));
                features.close();
                if (!features) throw std::runtime_error("cannot write Qwen4 head input");
            }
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

int qwen4_greedy_probe(int argc, char** argv) {
    if (argc < 8) {
        std::cerr << "usage: strata-branch --qwen4-greedy-probe CHECKPOINT MODEL_PLAN OUTPUT"
                     " MAX_NEW DRAFT_DEPTH [--nvfp4-kv] [--fp8-indexer] [--eos ID] TOKEN...\n";
        return 2;
    }
    try {
        const auto limit = parse_id(argv[5]);
        const auto depth = parse_id(argv[6]);
        if (!limit || depth > 4) throw std::invalid_argument("invalid generation limit or draft depth");
        int next = 7;
        QsaStateOptions cache;
        if (std::string_view(argv[next]) == "--nvfp4-kv") { cache.nvfp4 = true; ++next; }
        if (next < argc && std::string_view(argv[next]) == "--fp8-indexer") { cache.fp8_indexer = true; ++next; }
        if (cache.nvfp4 || cache.fp8_indexer) require_blackwell_cache_device(0);
        std::vector<int32_t> eos, prompt;
        while (next < argc && std::string_view(argv[next]) == "--eos") {
            if (++next == argc) throw std::invalid_argument("missing EOS token ID");
            eos.push_back(parse_id(argv[next++]));
        }
        for (; next < argc; ++next) prompt.push_back(parse_id(argv[next]));
        if (prompt.empty() || std::filesystem::exists(argv[4])) throw std::invalid_argument("invalid prompt or output path");
        std::ifstream plan(argv[3]);
        const Qwen4Model model(argv[2], plan, 0, 2ull << 30);
        const auto capacity = prompt.size() + limit;
        const auto invalid_id = [&](int32_t token) { return token >= model.vocabulary(); };
        if (capacity > size_t(model.max_context()) || std::any_of(prompt.begin(), prompt.end(), invalid_id) ||
            std::any_of(eos.begin(), eos.end(), invalid_id)) throw std::invalid_argument("context or token outside model limit");
        if (depth && !model.draft()) throw std::invalid_argument("Qwen4 MTP requires a model plan with --mtp-device");
        DirectTextSession target(model, capacity, 0, depth + 1, false, depth ? depth + 1 : 0, cache);
        const std::string state_contract = std::string("qwen4-greedy-thread-v1") + (cache.nvfp4 ? "/nvfp4" : "") +
            (cache.fp8_indexer ? "/fp8-indexer" : "");
        BranchSession trunk(target.state(), model.geometry(), state_contract);
        std::unique_ptr<DirectDraftSession> draft;
        std::unique_ptr<DirectWindowSnapshots> snapshots;
        if (depth) {
            draft = std::make_unique<DirectDraftSession>(model, *model.draft(), capacity, 0, cache);
            snapshots = std::make_unique<DirectWindowSnapshots>(target.state(), model.geometry(), depth, 0);
        }
        std::string error;
        const auto require = [&](bool ok) { if (!ok) throw std::runtime_error(error); };
        require(trunk.bind(error));
        const auto vocab = size_t(model.vocabulary());
        std::vector<float> logits(vocab), draft_logits(vocab), frontiers((depth + 1) * vocab);
        const auto start = std::chrono::steady_clock::now();
        require(trunk.begin(0, prompt.size(), error));
        for (size_t i = 0; i < prompt.size(); ++i) {
            if (draft && i) require(draft->forward(prompt[i], i - 1, target.state().R, {}, error));
            const std::span<float> frontier = i + 1 == prompt.size() ? std::span(logits) : std::span<float>{};
            require(target.forward(std::span(prompt).subspan(i, 1), i, frontier, error));
        }
        require(trunk.finish(prompt, logits, error));
        const auto decode_start = std::chrono::steady_clock::now();
        const auto prefix_draft_forwards = draft ? draft->forward_tokens() : 0;
        const auto is_eos = [&](int32_t token) { return std::find(eos.begin(), eos.end(), token) != eos.end(); };
        std::vector<int32_t> emitted;
        std::array<uint64_t, 4> offered{}, accepted{};
        uint64_t windows = 0, rollbacks = 0;
        ConversationCheckpoint draft_prefix;
        while (emitted.size() < size_t(limit)) {
            const auto position = trunk.ids().size();
            const auto first = greedy(trunk.logits());
            std::vector<int32_t> window{first};
            const auto budget = std::min(size_t(depth), size_t(limit) - emitted.size() - 1);
            if (draft && budget && !is_eos(first)) {
                require(draft->forward(first, position - 1, target.state().R, draft_logits, error));
                for (size_t i = 0; i < budget; ++i) {
                    window.push_back(greedy(draft_logits));
                    ++offered[i];
                    if (is_eos(window.back()) || i + 1 == budget) break;
                    if (i == 0) {
                        draft_prefix.ids.assign(trunk.ids().begin() + 1, trunk.ids().end());
                        draft_prefix.ids.push_back(first);
                        require(draft->capture_prefix(draft_prefix, error));
                    }
                    require(draft->forward(window.back(), position + i, draft->residual(), draft_logits, error));
                }
                // Only this call's anchor was chosen by the target. The rest
                // of the draft suffix is provisional and will be overwritten.
                if (window.size() > 2) require(draft->restore_prefix(draft_prefix, error));
            } else if (draft) {
                require(draft->forward(first, position - 1, target.state().R, {}, error));
            }

            require(trunk.begin(position, window.size(), error));
            if (window.size() > 1) {
                ++windows;
                const SaveWindowRow save = [&](size_t row, int64_t layer) { snapshots->save(row, layer, target.stream()); };
                require(target.verify(window, position, std::span(frontiers).first(window.size() * vocab), save, error));
                size_t keep = 1;
                for (; keep < window.size(); ++keep) {
                    if (greedy(std::span(frontiers).subspan((keep - 1) * vocab, vocab)) != window[keep]) break;
                    ++accepted[keep - 1];
                }
                if (keep < window.size()) {
                    ++rollbacks;
                    require(trunk.restrict_text_window(keep, [&] {
                        snapshots->restore(keep - 1, position + keep, target.verified_residual(keep - 1),
                            keep > 1 ? window[keep - 2] : trunk.ids().back(), window[keep - 1], target.stream());
                        return true;
                    }, error));
                    window.resize(keep);
                }
                const auto last = std::span(frontiers).subspan((window.size() - 1) * vocab, vocab);
                std::copy(last.begin(), last.end(), logits.begin());
                for (size_t i = 1; i < window.size(); ++i)
                    require(draft->forward(window[i], position + i - 1, target.verified_residual(i - 1), {}, error));
            } else {
                require(target.forward(window, position, logits, error));
            }
            require(trunk.finish(window, logits, error));
            emitted.insert(emitted.end(), window.begin(), window.end());
            if (is_eos(window.back())) break;
        }
        const auto end = std::chrono::steady_clock::now();
        std::ofstream output(argv[4], std::ios::binary);
        if (!output.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float)))
            throw std::runtime_error("cannot write Qwen4 greedy frontier");
        output.close();
        if (!output) throw std::runtime_error("cannot finish Qwen4 greedy frontier");
        const auto json_array = [](const auto& values) {
            std::cout << '[';
            for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
            std::cout << ']';
        };
        std::cout << "{\"tokens\":";
        json_array(emitted);
        std::cout << ",\"offered\":";
        json_array(offered);
        std::cout << ",\"accepted\":";
        json_array(accepted);
        std::cout << ",\"windows\":" << windows << ",\"rollbacks\":" << rollbacks << ",\"replayed\":0"
                  << ",\"prefix_trunk_forwards\":" << prompt.size() << ",\"prefix_draft_forwards\":" << prefix_draft_forwards
                  << ",\"decode_trunk_forwards\":" << target.forward_tokens() - prompt.size()
                  << ",\"decode_draft_forwards\":" << (draft ? draft->forward_tokens() : 0) - prefix_draft_forwards
                  << ",\"prefill_seconds\":" << std::chrono::duration<double>(decode_start - start).count()
                  << ",\"decode_seconds\":" << std::chrono::duration<double>(end - decode_start).count()
                  << ",\"eos\":" << (is_eos(emitted.back()) ? "true" : "false") << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Qwen4 greedy probe failed: " << error.what() << '\n';
        return 1;
    }
}

int qwen4_branch(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "usage: strata-branch --qwen4-native CHECKPOINT MODEL_PLAN MAX_CELLS"
                     " [--prefill-chunk SIZE] [--gpu ORDINAL] [--nvfp4-kv] [--fp8-indexer] [--defer-branch-pools] [--recurrent-graphs]"
                     " [--vision | --mtp-state | --mtp-depth DEPTH | --loop-adapter FILE PASSES CODA | --head-lora ADAPTER BASE_SHA256]\n";
        return 2;
    }
    try {
        const int64_t capacity = parse_id(argv[4]);
        int device = 0;
        int64_t chunk = 1;
        bool vision = false, recurrent_graphs = false;
        QsaStateOptions cache;
        bool mtp_state = false;
        int32_t depth = 0;
        std::string adapter_path, adapter_base;
        LoopOptions loop_options;
        for (int i = 5; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--vision") { vision = true; continue; }
            if (option == "--nvfp4-kv") { cache.nvfp4 = true; continue; }
            if (option == "--fp8-indexer") { cache.fp8_indexer = true; continue; }
            if (option == "--defer-branch-pools") { cache.branch_owned_pools = true; continue; }
            if (option == "--recurrent-graphs") { recurrent_graphs = true; continue; }
            if (option == "--loop-adapter" && loop_options.artifact.empty() && i + 3 < argc) {
                loop_options.artifact = argv[++i];
                loop_options.passes = parse_id(argv[++i]);
                loop_options.coda = argv[++i];
                continue;
            }
            if (option == "--mtp-state") { mtp_state = true; continue; }
            if (option == "--head-lora" && adapter_path.empty() && i + 2 < argc) {
                adapter_path = argv[++i];
                adapter_base = argv[++i];
                continue;
            }
            if (++i == argc) throw std::invalid_argument("missing Qwen4 worker option value");
            const auto value = parse_id(argv[i]);
            if (option == "--gpu") device = value;
            else if (option == "--prefill-chunk") chunk = value;
            else if (option == "--mtp-depth") {
                if (value < 1 || value > 4) throw std::invalid_argument("Qwen4 MTP depth must be between 1 and 4");
                depth = value;
                mtp_state = true;
            }
            else throw std::invalid_argument("unknown Qwen4 worker option");
        }
        if (chunk < 1 || chunk > capacity)
            throw std::invalid_argument("Qwen4 prefill chunk exceeds the context capacity");
        if (recurrent_graphs && (vision || mtp_state))
            throw std::invalid_argument("Qwen4 recurrent graphs require text without MTP");
        if (vision && (mtp_state || cache.nvfp4 || cache.fp8_indexer))
            throw std::invalid_argument("Qwen4 draft state and compressed caches currently require text input");
        if (!adapter_path.empty() && (vision || mtp_state || cache.nvfp4 || cache.fp8_indexer))
            throw std::invalid_argument("Qwen4 head LoRA requires base text operators");
        if (cache.nvfp4 || cache.fp8_indexer) require_blackwell_cache_device(device);
        const auto checkpoint = std::filesystem::canonical(argv[2]);
        std::ifstream plan_file(argv[3], std::ios::binary);
        if (!plan_file) throw std::runtime_error("cannot open Qwen4 model plan");
        const std::string plan_bytes{std::istreambuf_iterator<char>(plan_file), std::istreambuf_iterator<char>()};
        std::istringstream plan(plan_bytes);
        const Qwen4Model model(checkpoint, plan, device, 2ull << 30);
        if (capacity < 1 || capacity > model.max_context()) throw std::invalid_argument("invalid Qwen4 context capacity");
        if (mtp_state && !model.draft()) throw std::invalid_argument("Qwen4 draft state requires a model plan with --mtp-device");
        std::unique_ptr<Qwen4HeadLora> adapter;
        if (!adapter_path.empty()) adapter = std::make_unique<Qwen4HeadLora>(adapter_path, adapter_base, model);
        const auto plan_tag = session_hash64(plan_bytes.data(), plan_bytes.size(), 0);
        const auto state_contract = "qwen4-gdn-qsa-ple-v1/rope-fp32/" + model.precision() + "/" +
            checkpoint.generic_string() + "/" + std::to_string(plan_tag) + "/" + std::to_string(chunk) +
            (vision ? "/mrope" : mtp_state ? "/indexed-mtp" : "") + (cache.nvfp4 ? "/nvfp4" : "") +
            (cache.fp8_indexer ? "/fp8-indexer" : "") +
            (loop_options.artifact.empty() ? "" : std::string("/dual-coda-loop/") + LoopAdapter::artifact_sha256 + "/" + loop_options.coda + "/" + std::to_string(loop_options.passes)) +
            (adapter ? "/head-lora/" + adapter_base + "/" + std::to_string(adapter->tag()) : "");
        auto loop = loop_options.load(model, device);
        DirectTextSession run(model, capacity, device, chunk, vision, depth ? depth + 1 : 0,
                              cache, adapter.get(), recurrent_graphs, loop.get());
        std::unique_ptr<DirectDraftSession> draft;
        std::unique_ptr<DirectMtpWindow> window;
        TeachDraft teach;
        BranchGreedyWindow speculate;
        if (mtp_state) {
            draft = std::make_unique<DirectDraftSession>(model, *model.draft(), capacity, device, cache);
            teach = [&](int32_t token, int64_t position, const float* residual, std::string& error) {
                return draft->forward(token, position, residual, {}, error);
            };
        }
        if (depth) {
            window = std::make_unique<DirectMtpWindow>(run, *draft, model, depth, device);
            speculate = [&](auto& branch, auto limit, auto eos, const auto& progress, auto& report, auto& error) {
                return window->run(branch, limit, eos, progress, report, error);
            };
        }
        ExpertDispatch dispatch{};
        return branch_driver(model.weights(), run.geometry(), run.state(), {}, nullptr, nullptr, nullptr,
                             dispatch, 0, nullptr, nullptr, nullptr, chunk, run.stream(), {}, {}, {}, 0,
                             [&](auto tokens, BranchSession& branch, bool prefill, auto image_rows, auto frontier, auto& error) {
                                 run.set_loop_prefix(branch);
                                 return run.forward(tokens, branch.ids().size(), frontier, error, prefill, image_rows, teach);
                             }, state_contract, draft ? &draft->qsa() : nullptr,
                             [&]() { return draft ? draft->forward_tokens() : 0; }, speculate, depth, recurrent_graphs,
                             loop ? "-dual-coda-" + std::to_string(loop->passes()) + "-" + loop_options.coda : "",
                             qwen4_max_image_rows);
    } catch (const std::exception& error) {
        std::cerr << "Qwen4 branch initialization failed: " << error.what() << '\n';
        return 1;
    }
}

} // namespace strata::core
