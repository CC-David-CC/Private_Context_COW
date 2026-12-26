#include <functional>
#include <span>
#include <vector>
#include <string>
#pragma once
#include "strata/core/verify.hpp"
namespace strata::core {
struct ExpertDispatch;
class BranchSession;
using BranchTokenForward = std::function<bool(std::span<const int32_t>, BranchSession& session, bool prefill,
                                               std::span<const float* const> image_rows,
                                               std::span<float>, std::string&)>;
struct BranchWindowReport {
    size_t emitted = 0;
    size_t target_forwards = 0;
    size_t offered_draft_tokens = 0;
};
using BranchTokenProgress = std::function<bool(int32_t token, size_t consumed, bool& stop)>;
using BranchGreedyWindow = std::function<bool(BranchSession&, size_t limit, std::span<const int32_t> eos,
                                               const BranchTokenProgress&, BranchWindowReport&, std::string&)>;
// Private local pipe protocol used by the immutable-history adapter. No network
// listener and no native branch-reference database. Handles name derived state.
int branch_driver(const WeightTable&, const ModelGeometry&, SessionState&, const VerifyHits&,
                  const NativeHead*, PoolMultiFn, void*, ExpertDispatch&, int pcie_mode, ExpertSource* source, const ExpertCache* cache, const int32_t* residency,
                  int64_t chunk, void* stream,
                  const std::function<bool(const float*, float*, std::string&)>& head_rows,
                  const std::vector<int64_t>& initial_tokens, const std::string& output,
                  int64_t decode_steps, const BranchTokenForward& direct = {},
                  std::string state_contract = "loaded-model-single-process-v1", QsaState* qwen4_draft = nullptr,
                  const std::function<uint64_t()>& draft_forward_tokens = {}, const BranchGreedyWindow& greedy_window = {},
                  size_t speculative_depth = 0, bool recurrent_graphs = false, std::string state_format_suffix = {},
                  int64_t max_image_rows = 1024);
}
