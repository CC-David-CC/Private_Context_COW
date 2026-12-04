#pragma once

#include "strata/core/checkpoint_weights.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/routed_expert.hpp"

namespace strata::core {

struct Qwen4Ngrams {
    strata::kernels::PleConsts constants{};
    std::vector<const CheckpointTensor*> shards;
    uint64_t rows_per_shard = 0;
    uint64_t row_width = 0;
    float scale = 1.0f;
    bool fp8 = false;
    bool device_resident = false;
};

struct Qwen4MtpWeights {
    ModelGeometry geometry;
    WeightTable weights;
    const strata::kernels::RoutedExpertWeights* device_experts = nullptr;
};

/// Owns executable trunk weights and the source-native expert, PLE, MTP and
/// vision ranges. The ordinary engine gets the same dense WeightTable and
/// ModelGeometry it uses for packed Flash weights.
class Qwen4Model {
public:
    Qwen4Model(const std::filesystem::path& directory, std::istream& plan,
               int device, uint64_t reserve_bytes, bool verify_uploads = false);

    const ModelGeometry& geometry() const { return geometry_; }
    const WeightTable& weights() const { return weights_; }
    const CheckpointWeights& source() const { return *source_; }
    const std::string& precision() const { return precision_; }
    int64_t experts_used() const { return experts_used_; }
    int64_t vocabulary() const { return vocabulary_; }
    int64_t max_context() const { return max_context_; }
    int64_t mtp_layers() const { return mtp_layers_; }
    int64_t ple_layer() const { return ple_layer_; }
    std::span<const strata::kernels::RoutedExpertWeights> experts(int64_t layer) const;
    const strata::kernels::RoutedExpertWeights* device_experts() const { return device_experts_; }
    const Qwen4Ngrams& ngrams() const { return ngrams_; }
    const Qwen4MtpWeights* draft() const { return draft_.get(); }

private:
    ModelGeometry geometry_;
    std::unique_ptr<CheckpointWeights> source_;
    WeightTable weights_;
    std::vector<strata::kernels::RoutedExpertWeights> experts_;
    std::unique_ptr<DeviceArena> expert_table_;
    const strata::kernels::RoutedExpertWeights* device_experts_ = nullptr;
    Qwen4Ngrams ngrams_;
    std::unique_ptr<Qwen4MtpWeights> draft_;
    std::string precision_;
    int64_t experts_used_ = 0, vocabulary_ = 0, max_context_ = 0;
    int64_t mtp_layers_ = 0, ple_layer_ = 0;
};

int qwen4_load_only(const char* checkpoint, const char* plan);

} // namespace strata::core
