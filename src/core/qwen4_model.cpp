#include "strata/core/qwen4_model.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string_view>

namespace strata::core {
namespace {

constexpr std::string_view trunk_prefix = "trunk/";
constexpr std::string_view mtp_prefix = "mtp/";

bool dense_weight(std::string_view key, std::string_view prefix) {
    return key.starts_with(prefix) && key.find('/', prefix.size()) == key.npos;
}

std::string_view weight_role(std::string_view key) {
    key.remove_prefix(key.find('/') + 1);
    if (key.starts_with("blk.")) {
        const auto separator = key.find('.', 4);
        if (separator == key.npos) throw std::runtime_error("invalid Qwen4 layer weight name");
        key.remove_prefix(separator + 1);
    }
    return key;
}

enum class FloatConversion { None, Widen, AddOne, NegativeExp, Fp16 };

FloatConversion float_conversion(std::string_view role) {
    if (role == "ssm_a") return FloatConversion::NegativeExp;
    if (role == "ssm_dt.bias" || role == "ssm_norm.weight" || role == "ssm_conv1d.weight")
        return FloatConversion::Widen;
    if (role.ends_with("_norm.weight") || role.starts_with("ple_norm_") || role.starts_with("pre_fc_norm_"))
        return FloatConversion::AddOne;
    if (role == "ple_conv1d.weight") return FloatConversion::Fp16;
    return FloatConversion::None;
}

/// Checkpoint value heads are grouped by their Q/K head. Strata's recurrence
/// uses modulo pairing. Change the layout on upload so the same state kernels
/// can index V, gate vectors and the output projection consistently.
void tile_value_heads(std::span<const char> source, std::span<char> result, std::string_view role,
                      const ModelGeometry& g, uint64_t row_bytes) {
    const size_t qk = g.ssm_state_size * g.ssm_k_heads;
    const size_t value_heads = g.ssm_v_heads;
    const size_t heads_per_key = g.ssm_v_heads / g.ssm_k_heads;
    const auto source_head = [&](size_t head) {
        return (head % g.ssm_k_heads) * heads_per_key + head / g.ssm_k_heads;
    };
    if (role == "ssm_out.weight") {
        const size_t block = g.ssm_state_size * sizeof(uint16_t);
        for (size_t row = 0; row < source.size(); row += row_bytes) {
            for (size_t h = 0; h < value_heads; ++h)
                std::memcpy(result.data() + row + h * block, source.data() + row + source_head(h) * block, block);
        }
        return;
    }
    const size_t prefix = (role == "ssm_conv1d.weight" || role == "attn_qkv.weight") ? 2 * qk * row_bytes : 0;
    const bool vector = role == "ssm_a" || role == "ssm_dt.bias" ||
                        role == "ssm_alpha.weight" || role == "ssm_beta.weight";
    const size_t block = row_bytes * (vector ? 1 : g.ssm_state_size);
    std::memcpy(result.data(), source.data(), prefix);
    for (size_t h = 0; h < value_heads; ++h)
        std::memcpy(result.data() + prefix + h * block, source.data() + prefix + source_head(h) * block, block);
}

bool tiled_role(std::string_view role) {
    return role == "attn_qkv.weight" || role == "attn_gate.weight" || role == "ssm_out.weight" ||
           role == "ssm_conv1d.weight" || role == "ssm_alpha.weight" || role == "ssm_beta.weight" ||
           role == "ssm_a" || role == "ssm_dt.bias";
}

CheckpointUpload native_upload(const std::string& name, const CheckpointTensor& tensor, const ModelGeometry& g) {
    if (tensor.placement == CheckpointPlacement::Host) {
        constexpr std::array<std::string_view, 3> routed{
            "ffn_gate_exps.weight/", "ffn_up_exps.weight/", "ffn_down_exps.weight/"};
        const auto role = weight_role(name);
        if (!name.starts_with("trunk/blk.") ||
            !std::any_of(routed.begin(), routed.end(), [&](auto prefix) { return role.starts_with(prefix); }))
            throw std::runtime_error("only Qwen4 trunk routed experts can use host placement: " + name);
        return {};
    }
    if (!dense_weight(name, trunk_prefix) && !dense_weight(name, mtp_prefix)) return {};
    if (tensor.dtype != SourceDType::Bf16 || tensor.shape.empty() || tensor.shape.size() > 3 ||
        (tensor.shape.size() == 3 && tensor.shape[1] != 1))
        throw std::runtime_error("unsupported Qwen4 native weight layout for " + name);
    const auto role = weight_role(name);
    const auto conversion = float_conversion(role);
    const bool tile = tiled_role(role) && g.ssm_k_heads != g.ssm_v_heads;
    if (!tile && conversion == FloatConversion::None) return {};
    const uint64_t count = tensor.bytes / sizeof(uint16_t);
    const bool widened = conversion != FloatConversion::None && conversion != FloatConversion::Fp16;
    if (widened && count > UINT64_MAX / sizeof(float))
        throw std::runtime_error("Qwen4 checkpoint transform extent overflow for " + name);
    const uint64_t bytes = widened ? count * sizeof(float) : tensor.bytes;
    const uint64_t row_bytes = sizeof(uint16_t) * (tensor.shape.size() == 1 ? 1 : tensor.shape.back());
    if (tile) {
        const auto rows = static_cast<int64_t>(tensor.shape.front());
        const auto columns = static_cast<int64_t>(tensor.shape.back());
        const bool expected = role == "ssm_out.weight" ? rows == g.n_embd && columns == g.ssm_value_dim
            : role == "attn_qkv.weight" || role == "ssm_conv1d.weight" ? rows == g.ssm_conv_channels
            : role == "attn_gate.weight" ? rows == g.ssm_value_dim : rows == g.ssm_v_heads;
        if (!expected) throw std::runtime_error("invalid GDN head layout for " + name);
    }
    return {bytes, [&, role, conversion, tile, row_bytes, count](std::span<const char> src, std::span<char> dst) {
        if (conversion == FloatConversion::None) {
            tile_value_heads(src, dst, role, g, row_bytes);
            return;
        }
        std::vector<char> tiled;
        if (tile) {
            tiled.resize(src.size());
            tile_value_heads(src, tiled, role, g, row_bytes);
            src = tiled;
        }
        for (size_t i = 0; i < count; ++i) {
            uint16_t raw;
            std::memcpy(&raw, src.data() + i * sizeof(raw), sizeof(raw));
            float value = strata::kernels::f32_from_bf16(raw);
            if (conversion == FloatConversion::AddOne) value += 1.0f;
            if (conversion == FloatConversion::NegativeExp) value = -std::exp(value);
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite checkpoint value for " + name);
            if (conversion == FloatConversion::Fp16) {
                const auto narrowed = strata::kernels::f16_from_f32(value);
                if ((narrowed & 0x7c00) == 0x7c00) throw std::runtime_error("FP16 overflow for " + name);
                std::memcpy(dst.data() + i * sizeof(narrowed), &narrowed, sizeof(narrowed));
            } else {
                std::memcpy(dst.data() + i * sizeof(value), &value, sizeof(value));
            }
        }
    }};
}

WeightRef native_ref(std::string_view role, const CheckpointTensor& tensor) {
    if (!tensor.device_data) throw std::runtime_error("Qwen4 native weight must be device resident");
    WeightRef ref;
    ref.data = tensor.device_data;
    ref.bytes = tensor.storage_bytes;
    ref.src_off = tensor.offset;
    ref.src_bytes = tensor.bytes;
    ref.ne0 = tensor.shape.back();
    ref.ne1 = tensor.shape.size() == 1 ? 1 : tensor.shape.front();
    ref.elements = ref.ne0 * ref.ne1;
    const auto conversion = float_conversion(role);
    ref.kind = conversion == FloatConversion::None ? WeightKind::Bf16InF32
             : conversion == FloatConversion::Fp16 ? WeightKind::Verbatim : WeightKind::F32;
    return ref;
}

void require_shape(const WeightTable& weights, const std::string& name, int64_t ne0, int64_t ne1) {
    const auto* ref = weights.find(name);
    if (!ref || ref->ne0 != ne0 || ref->ne1 != ne1) throw std::runtime_error("invalid Qwen4 tensor shape for " + name);
}

const CheckpointTensor& require_resident(const CheckpointWeights& source, const std::string& name,
                                         std::initializer_list<uint64_t> shape, SourceDType dtype) {
    const auto& tensors = source.tensors();
    const auto found = tensors.find(name);
    if (found == tensors.end() || found->second.dtype != dtype || !found->second.device_data ||
        !std::equal(shape.begin(), shape.end(), found->second.shape.begin(), found->second.shape.end()))
        throw std::runtime_error("invalid resident Qwen4 weight " + name);
    return found->second;
}

void read_source(const CheckpointTensor& tensor, void* output, size_t bytes) {
    if (tensor.bytes != bytes) throw std::runtime_error("Qwen4 source tensor extent mismatch");
    std::ifstream shard(tensor.file, std::ios::binary);
    shard.seekg(static_cast<std::streamoff>(tensor.offset));
    if (!shard.read(static_cast<char*>(output), static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("short Qwen4 source read");
}

Qwen4Ngrams bind_ngrams(const CheckpointWeights& source, int64_t hidden, bool fp8) {
    const auto& tensors = source.tensors();
    if (hidden % kernels::PLE_N_HEADS) throw std::runtime_error("Qwen4 n-gram width does not divide the trunk width");
    Qwen4Ngrams table;
    table.row_width = hidden / kernels::PLE_N_HEADS;
    table.fp8 = fp8;
    const auto read_consts = [&](const char* key, auto& out) {
        const auto found = tensors.find(std::string("ngram/") + key);
        if (found == tensors.end() || found->second.dtype != SourceDType::I64)
            throw std::runtime_error(std::string("invalid Qwen4 n-gram metadata: ") + key);
        read_source(found->second, out, sizeof(out));
    };
    read_consts("layer_multipliers", table.constants.mult);
    read_consts("ngram_heads_offsets", table.constants.offset);
    read_consts("ngram_heads_vocab_sizes", table.constants.vocab);

    constexpr std::string_view prefix = "ngram/per_layer_token_embd.weight/";
    const auto dtype = fp8 ? SourceDType::Fp8E4M3 : SourceDType::Bf16;
    std::string scale_key;
    for (size_t i = 0;; ++i) {
        const auto entry = tensors.find(std::string(prefix) + std::to_string(i));
        if (entry == tensors.end()) break;
        const auto& shard = entry->second;
        if (shard.dtype != dtype || shard.shape.size() != 2 || shard.shape[1] != table.row_width)
            throw std::runtime_error("invalid Qwen4 n-gram row shape or dtype");
        const bool device_resident = shard.placement == CheckpointPlacement::Device;
        if (i == 0) {
            table.rows_per_shard = shard.shape[0];
            table.device_resident = device_resident;
            scale_key = shard.scale;
        }
        if (table.rows_per_shard != shard.shape[0] || table.device_resident != device_resident ||
            shard.scale != scale_key || shard.scale_block != std::array<uint64_t, 2>{} ||
            (table.device_resident && !shard.device_data)) throw std::runtime_error("incompatible Qwen4 n-gram shards");
        table.shards.push_back(&shard);
    }
    const size_t expected = std::count_if(tensors.begin(), tensors.end(), [&](const auto& entry) {
        return entry.first.starts_with(prefix) && !entry.first.ends_with("/scale");
    });
    if (expected == 0 || table.shards.size() != expected || table.rows_per_shard > UINT32_MAX / expected)
        throw std::runtime_error("missing or oversized Qwen4 n-gram shards");
    for (const auto multiplier : table.constants.mult)
        if (multiplier == 0 || multiplier % 2 == 0 || multiplier > INT64_MAX)
            throw std::runtime_error("invalid Qwen4 n-gram multiplier");
    uint64_t end = 0;
    for (size_t i = 0; i < kernels::PLE_N_HEADS; ++i) {
        const auto size = table.constants.vocab[i];
        if (table.constants.offset[i] != end || !size || size > UINT32_MAX - end)
            throw std::runtime_error("invalid Qwen4 n-gram head extent");
        end += size;
    }
    if (end > table.rows_per_shard * expected) throw std::runtime_error("Qwen4 n-gram rows exceed the table extent");
    if (fp8) {
        uint16_t scale;
        read_source(tensors.at(scale_key), &scale, sizeof(scale));
        table.scale = kernels::f32_from_bf16(scale);
        if (!std::isfinite(table.scale) || table.scale <= 0) throw std::runtime_error("invalid Qwen4 FP8 n-gram scale");
    }
    return table;
}

void append_experts(const CheckpointWeights& source, const ModelGeometry& g, std::string_view component,
                    bool fp8, std::vector<kernels::RoutedExpertWeights>& experts) {
    const auto h = static_cast<uint64_t>(g.n_embd);
    const auto ff = static_cast<uint64_t>(g.n_ff);
    const auto type = fp8 ? SourceDType::Fp8E4M3 : SourceDType::Bf16;
    constexpr uint64_t block = 128;
    const auto block_count = [](uint64_t n) { return (n + block - 1) / block; };
    for (int64_t layer = 0; layer < g.n_layers; ++layer) {
        const auto prefix = std::string(component) + "blk." + std::to_string(layer) + ".ffn_";
        for (int64_t expert = 0; expert < g.n_expert; ++expert) {
            kernels::RoutedExpertWeights bound;
            const std::array roles{"gate", "up", "down"};
            for (size_t i = 0; i < roles.size(); ++i) {
                const auto name = prefix + roles[i] + "_exps.weight/" + std::to_string(expert);
                const auto rows = i == 2 ? h : ff;
                const auto cols = i == 2 ? ff : h;
                const auto& tensor = require_resident(source, name, {rows, cols}, type);
                bound.matrix[i] = tensor.device_data;
                if (fp8) {
                    if (tensor.scale_block != std::array{block, block})
                        throw std::runtime_error("invalid Qwen4 expert scale block for " + name);
                    const auto& scales = require_resident(source, tensor.scale,
                        {block_count(rows), block_count(cols)}, SourceDType::F32);
                    bound.scale[i] = static_cast<const float*>(scales.device_data);
                }
            }
            experts.push_back(bound);
        }
    }
}

} // namespace

Qwen4Model::Qwen4Model(const std::filesystem::path& directory, std::istream& plan,
                       int device, uint64_t reserve_bytes, bool verify_uploads) {
    std::string line, version, extra;
    std::getline(plan, line);
    std::istringstream header(line);
    if (!(header >> version >> precision_) || (header >> extra) || version != "strata-qwen4-model-v1" ||
        (precision_ != "bf16" && precision_ != "fp8"))
        throw std::runtime_error("invalid Qwen4 model plan header");
    std::getline(plan, line);
    std::istringstream values(line);
    auto& g = geometry_;
    const std::array fields{&g.n_embd, &g.n_layers, &mtp_layers_, &g.qsa_interval,
        &g.n_head, &g.n_head_kv, &g.head_dim, &g.idx_q_heads, &g.idx_key_dim,
        &g.ssm_k_heads, &g.ssm_v_heads, &g.ssm_state_size, &g.ssm_d_conv,
        &g.hc, &g.hc_lr, &g.n_expert, &experts_used_, &g.n_ff, &ple_layer_, &vocabulary_, &max_context_};
    for (auto* field : fields) {
        if (!(values >> *field) || *field < 0 || *field > (1 << 20))
            throw std::runtime_error("invalid Qwen4 model plan dimension");
        if (!*field && field != &ple_layer_ && field != &mtp_layers_)
            throw std::runtime_error("zero Qwen4 model plan dimension");
    }
    if ((values >> extra) || g.n_layers > 256 || g.n_embd > 8192 || g.n_expert > 1024 ||
        g.ssm_k_heads > 128 || g.ssm_v_heads > 128 || g.ssm_state_size > 256 ||
        g.n_layers < g.qsa_interval || g.n_head % g.n_head_kv || g.ssm_v_heads % g.ssm_k_heads ||
        g.n_layers <= ple_layer_ || mtp_layers_ > 1 || experts_used_ > g.n_expert)
        throw std::runtime_error("inconsistent Qwen4 model plan geometry");
    g.ssm_value_dim = g.ssm_state_size * g.ssm_v_heads;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    g.qsa_whole_blocks = true;
    g.qsa_rope_fp32 = true;

    const uint64_t table_reserve = uint64_t(g.n_layers + mtp_layers_) * g.n_expert * sizeof(kernels::RoutedExpertWeights);
    if (table_reserve > UINT64_MAX - reserve_bytes) throw std::runtime_error("Qwen4 device reserve overflow");
    source_ = std::make_unique<CheckpointWeights>(directory, plan, device, reserve_bytes + table_reserve, verify_uploads,
        [&](const std::string& name, const CheckpointTensor& tensor) { return native_upload(name, tensor, g); });
    size_t mtp_ranges = 0, resident_mtp_ranges = 0;
    for (const auto& [key, tensor] : source_->tensors()) {
        if (dense_weight(key, trunk_prefix))
            weights_.table_.emplace(key.substr(trunk_prefix.size()), native_ref(weight_role(key), tensor));
        if (key.starts_with(mtp_prefix)) {
            ++mtp_ranges;
            resident_mtp_ranges += tensor.placement == CheckpointPlacement::Device;
        }
    }
    std::string error;
    if (!check_all(weights_, g, error)) throw std::runtime_error(error);
    require_shape(weights_, "token_embd.weight", g.n_embd, vocabulary_);
    require_shape(weights_, "output.weight", g.n_embd, vocabulary_);
    require_shape(weights_, "output_hc_norm.weight", g.hc_dim(), 1);
    require_shape(weights_, "output_hc_down.weight", g.hc_dim(), g.hc_lr);
    require_shape(weights_, "output_hc_up.weight", g.hc_lr, g.hc_dim());
    const auto ple = "blk." + std::to_string(ple_layer_) + ".ple_";
    require_shape(weights_, ple + "key.weight", g.n_embd, g.hc_dim());
    require_shape(weights_, ple + "value.weight", g.n_embd, g.n_embd);
    require_shape(weights_, ple + "conv1d.weight", g.ssm_d_conv, g.hc_dim());
    for (const auto* role : {"norm_conv.weight", "norm_key.weight", "norm_query.weight"})
        require_shape(weights_, ple + role, g.hc_dim(), 1);

    const bool fp8 = precision_ == "fp8";
    ngrams_ = bind_ngrams(*source_, g.n_embd, fp8);
    const auto trunk_experts = g.n_layers * g.n_expert;
    experts_.reserve(trunk_experts + (resident_mtp_ranges ? mtp_layers_ * g.n_expert : 0));
    append_experts(*source_, g, trunk_prefix, fp8, experts_);
    if (resident_mtp_ranges) {
        if (mtp_layers_ != 1 || resident_mtp_ranges != mtp_ranges)
            throw std::runtime_error("Qwen4 MTP requires a complete resident draft layer");
        draft_ = std::make_unique<Qwen4MtpWeights>();
        auto& draft = *draft_;
        draft.geometry = g;
        draft.geometry.n_layers = draft.geometry.qsa_interval = 1;
        for (const auto& [key, tensor] : source_->tensors()) {
            if (dense_weight(key, mtp_prefix))
                draft.weights.table_.emplace(key.substr(mtp_prefix.size()), native_ref(weight_role(key), tensor));
        }
        for (const auto* name : {"token_embd.weight", "output.weight"})
            draft.weights.table_.emplace(name, *weights_.find(name));
        if (!check_all(draft.weights, draft.geometry, error)) throw std::runtime_error(error);
        for (const auto* name : {"fc_embedding.weight", "fc_hidden.weight"})
            require_shape(draft.weights, name, g.n_embd, g.n_embd);
        require_shape(draft.weights, "pre_fc_norm_embedding.weight", g.n_embd, 1);
        require_shape(draft.weights, "pre_fc_norm_hidden.weight", g.hc_dim(), 1);
        require_shape(draft.weights, "output_hc_norm.weight", g.hc_dim(), 1);
        require_shape(draft.weights, "output_hc_down.weight", g.hc_dim(), g.hc_lr);
        require_shape(draft.weights, "output_hc_up.weight", g.hc_lr, g.hc_dim());
        append_experts(*source_, draft.geometry, mtp_prefix, fp8, experts_);
    }
    const uint64_t table_bytes = experts_.size() * sizeof(kernels::RoutedExpertWeights);
    expert_table_ = std::make_unique<DeviceArena>(table_bytes, device);
    auto* device_table = static_cast<kernels::RoutedExpertWeights*>(expert_table_->alloc(table_bytes));
    const auto status = cudaMemcpy(device_table, experts_.data(), table_bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) throw CudaError(cudaGetErrorString(status), static_cast<int>(status));
    device_experts_ = device_table;
    if (draft_) draft_->device_experts = device_table + trunk_experts;
}

std::span<const kernels::RoutedExpertWeights> Qwen4Model::experts(int64_t layer) const {
    if (layer < 0 || layer >= geometry_.n_layers) throw std::out_of_range("Qwen4 expert layer");
    return std::span(experts_).subspan(layer * geometry_.n_expert, geometry_.n_expert);
}

int qwen4_load_only(const char* checkpoint, const char* plan) {
    try {
        const auto start = std::chrono::steady_clock::now();
        std::ifstream artifact(plan);
        const Qwen4Model model(checkpoint, artifact, 0, 2ull << 30, true);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "{\"status\":\"loaded\",\"source_precision\":\"" << model.precision()
                  << "\",\"trunk_layers\":" << model.geometry().n_layers << ",\"mtp_layers\":" << model.mtp_layers()
                  << ",\"dense_weights\":" << model.weights().all().size() << ",\"ranges\":" << model.source().tensors().size()
                  << ",\"routed_experts\":" << model.geometry().n_layers * model.experts(0).size()
                  << ",\"ngram_placement\":\"" << (model.ngrams().device_resident ? "device" : "file") << '"'
                  << ",\"mtp_placement\":\"" << (model.draft() ? "device" : "file") << '"'
                  << ",\"arena_bytes\":" << model.source().device_bytes()
                  << ",\"host_arena_bytes\":" << model.source().host_bytes() << ",\"readback_bytes\":"
                  << model.source().readback_bytes() << ",\"seconds\":" << seconds << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "strata qwen4: " << error.what() << '\n';
        return 1;
    }
}

} // namespace strata::core
