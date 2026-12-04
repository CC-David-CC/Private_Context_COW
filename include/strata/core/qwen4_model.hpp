#pragma once

#include "strata/core/checkpoint_weights.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/ngram.hpp"

namespace strata::core {

/// Resident expert projections in gate, up, down order. FP8 projections carry
/// the matching row-major F32 block-scale plane.
struct Qwen4Expert {
    std::array<const void*, 3> matrix{};
    std::array<const float*, 3> scale{};
};

struct Qwen4Ngrams {
    strata::kernels::PleConsts constants{};
    std::vector<const CheckpointTensor*> shards;
    uint64_t rows_per_shard = 0;
    uint64_t row_width = 0;
    float scale = 1.0f;
    bool fp8 = false;
    bool device_resident = false;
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
    std::span<const Qwen4Expert> experts(int64_t layer) const;
    const Qwen4Ngrams& ngrams() const { return ngrams_; }

private:
    ModelGeometry geometry_;
    std::unique_ptr<CheckpointWeights> source_;
    WeightTable weights_;
    std::vector<Qwen4Expert> experts_;
    Qwen4Ngrams ngrams_;
    std::string precision_;
    int64_t experts_used_ = 0, vocabulary_ = 0, max_context_ = 0;
    int64_t mtp_layers_ = 0, ple_layer_ = 0;
};

int qwen4_load_only(const char* checkpoint, const char* plan);

} // namespace strata::core
