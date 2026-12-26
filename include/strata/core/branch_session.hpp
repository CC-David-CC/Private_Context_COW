#pragma once
#include "strata/core/branch_pages.hpp"
#include "strata/core/session.hpp"
#include "strata/core/vision_layout.hpp"
#include <array>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace strata::core {
struct BranchSessionSnapshot;
struct SavedConversation;
using BranchSessionImage = std::shared_ptr<const BranchSessionSnapshot>;
struct BranchSessionPool {
    void* address = nullptr;
    uint64_t bytes = 0, bytes_per_cell = 0;
    bool pooled = false;
};
struct BranchSessionCounters {
    uint64_t binding_copy_bytes = 0, saved_running_bytes = 0, restored_running_bytes = 0;
    uint64_t captures = 0, restores = 0;
    uint64_t written_file_bytes = 0, loaded_file_bytes = 0;
    uint64_t cold_restore_copy_bytes = 0, cold_restore_copy_calls = 0;
    uint64_t position_uploaded_bytes = 0;
};
struct BranchSnapshotCounters {
    uint64_t allocations = 0, releases = 0, live_images = 0;
    // Actual vector capacities of published running/history/frontier payloads.
    // Excludes allocator rounding, control blocks, layout strings and page tables.
    uint64_t payload_capacity_bytes = 0, peak_payload_capacity_bytes = 0;
};
struct BranchAuditRegion {
    std::string kind;
    uint64_t offset = 0, bytes = 0;
    int64_t pool = -1, qsa_ordinal = -1;
    uint64_t pool_offset = 0, bytes_per_cell = 0;
    // Contiguous, completely consumed QSA blocks only. Excludes a partial
    // logical block, the indexer's moving spare row and unused capacity.
    uint64_t filled_prefix_bytes = 0;
    BranchPageInfo page;
};
struct BranchSessionAudit {
    uint64_t bytes = 0, consumed = 0, qsa_page_cells = 0, index_block_cells = 0;
    std::vector<BranchAuditRegion> regions;
};

// One synchronized, private inference lease. Bind once to an empty, initialized
// session BEFORE any graph capture. The original arena remains allocated;
// binding_copy_bytes counts only bytes actually copied during binding (zero for
// this required empty-session bind). A logical
// fork is a copy of BranchSessionImage; it does not call restore or copy pages.
// This is an optional derived checkpoint, never the authoritative history store.
class BranchSession {
public:
    // An indexed Qwen4 draft consumes one fewer cell than the trunk. Both
    // cache components follow the same immutable history and branch handle.
    BranchSession(SessionState& session, const ModelGeometry& geometry, std::string contract,
                  QsaState* qwen4_draft = nullptr, int64_t max_image_rows = 1024);
    ~BranchSession();
    BranchSession(const BranchSession&) = delete;
    BranchSession& operator=(const BranchSession&) = delete;
    // Bind only an initialized empty session, before graph capture or forward.
    // It reserves stable virtual pool addresses; KV bytes are materialized by
    // begin/restore only for validated consumed extents.
    bool bind(std::string& error);
    bool reset(std::string& error);
    bool begin(int64_t position, int64_t count, std::string& error);
    // Validated image-aware append. Existing placements cannot be changed.
    // The position table is installed before forward; finish publishes the
    // metadata only after these exact tokens have been consumed successfully.
    bool begin_inputs(const std::vector<int32_t>& tokens, const std::vector<VisionPlacement>& images,
                      int64_t vocab, std::string& error);
    // Call only after the real forward AND recurrent commit have succeeded.
    bool finish(const std::vector<int32_t>& tokens, const std::vector<float>& logits, std::string& error);
    // Discard the unverified part of a private FP16 text window. The compute
    // owner restores the matching running state and indexer spare row.
    bool restrict_text_window(size_t kept, const std::function<bool()>& restore_running, std::string& error);
    BranchSessionImage freeze(std::string& error);
    bool restore(const BranchSessionImage& image, std::string& error);
    // Optional cold state uses the existing session file. That file excludes
    // logits: the caller must SHA-256 bind its frontier and exact history in the
    // outer checkpoint manifest before calling load. Neither call publishes an
    // authoritative history snapshot or includes decoder/RNG/grammar state.
    bool write(const std::string& path, size_t& bytes, std::string& error);
    bool load(const std::string& path, const std::vector<int32_t>& expected_ids,
              const std::vector<float>& frontier, std::string& error);
    // Full placements come from the cryptographically checked canonical outer
    // manifest. The existing session file stores matching compact image keys.
    bool load_inputs(const std::string& path, const std::vector<int32_t>& expected_ids,
                     const std::vector<VisionPlacement>& expected_images,
                     const std::vector<float>& frontier, std::string& error);
    bool host_capture_bytes(size_t& bytes, std::string& error) const;
    bool capture_host(SavedConversation& image, std::string& error);
    bool restore_host(const SavedConversation& image, const std::vector<int32_t>& expected_ids,
                      const std::vector<float>& frontier, std::string& error);
    // Incrementally search the active, consumed history. Replacing it invalidates the cursor.
    bool contains_token(int32_t token);
    const std::vector<int32_t>& ids() const { return ids_; }
    const std::vector<float>& logits() const { return logits_; }
    const std::vector<VisionPlacement>& input_images() const { return input_images_; }
    std::vector<BranchSessionPool> pools() const;
    std::vector<BranchPageInfo> ownership() const;
    // Diagnostic byte export only; cannot be imported as a checkpoint. Reads
    // the retained image itself without restoring it or changing the frontier.
    bool audit(const BranchSessionImage& image, const std::string& path,
               BranchSessionAudit& report, std::string& error) const;
    const BranchSessionCounters& counters() const { return counters_; }
    static BranchSnapshotCounters snapshot_counters();
private:
    struct Binding;
    enum class State { unbound, ready, writing, failed };
    SessionState& session_;
    ModelGeometry geometry_;
    const int64_t max_image_rows_;
    std::string contract_;
    QsaState* qwen4_draft_ = nullptr;
    std::array<std::span<uint8_t>, 4> auxiliary_regions_{};
    size_t auxiliary_bytes_ = 0;
    std::vector<int64_t> layout_;
    std::vector<std::unique_ptr<Binding>> bindings_;
    BranchDigestWorkspace integrity_; // all-pool scratch reserved before decoding
    std::vector<int32_t> ids_;
    size_t searched_ = 0;
    int32_t search_token_ = -1;
    bool search_found_ = false;
    std::vector<float> logits_;
    std::vector<VisionPlacement> input_images_, pending_images_;
    std::vector<int32_t> pending_input_ids_;
    bool install_positions(const VisionLayout& plan, std::string& error);
    bool map_prefix(int64_t tokens, std::string& error);
    bool capture_auxiliary(std::vector<uint8_t>& data, std::string& error) const;
    bool restore_auxiliary(std::span<const uint8_t> data, std::string& error);
    BranchSessionCounters counters_;
    State state_ = State::unbound;
    int64_t pending_ = 0;
};
} // namespace strata::core
