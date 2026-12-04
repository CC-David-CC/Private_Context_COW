#include "strata/core/branch_session.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "branch_test_extent.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

using namespace strata::core;
static int checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static void gpu(cudaError_t e) { check(e == cudaSuccess, cudaGetErrorString(e)); }
static std::vector<unsigned char> read(const void* p, size_t n) {
    std::vector<unsigned char> b(n);
    gpu(cudaMemcpy(b.data(), p, n, cudaMemcpyDeviceToHost));
    return b;
}

// Actual CUDA allocations and Strata state layouts. This unit test deliberately
// writes recognizable bytes; it is not a model forward or a G3 acceptance result.
static void exercise(int format) {
    ModelGeometry g;
    g.n_layers = 4;
    g.ssm_state_size = 2; g.ssm_v_heads = 2; g.ssm_conv_channels = 8;
    qsa_set_kv_int8(format == 1);
    qsa_set_kv_q4(format == 2);
    qsa_set_kv_hybrid(format == 3);
    qsa_set_kv_elastic(false, 0);
    qsa_set_kv_resident(0);
    SessionState ss;
    QsaState q;
    ss.max_cells = 8192; ss.layer_hi = 4;
    ss.gdn_alloc = 3; ss.qsa_alloc = 1; ss.qsa_states = &q;
    void* arena = nullptr;
    gpu(cudaMalloc(&arena, qsa_state_bytes(g, ss.max_cells)));
    check(qsa_state_init(g, ss.max_cells, arena, q) != 0, "initialize real QSA layout");
    qsa_state_zero(q, g, nullptr);
    ConversationStateSizes sizes;
    std::string error;
    check(conversation_state_sizes(g, sizes, error), "running-state sizes");
    gpu(cudaMalloc(&ss.gdn_state, sizes.gdn));
    gpu(cudaMalloc(&ss.ple_hist, sizes.ple));
    gpu(cudaMemset(ss.gdn_state, 13, sizes.gdn));
    gpu(cudaMemset(ss.ple_hist, 17, sizes.ple));
    gpu(cudaDeviceSynchronize());
    void* original = q.k_pool ? (void*) q.k_pool : q.k_q ? (void*) q.k_q : (void*) q.k_q4;
    const auto baseline = BranchPages::counters();
    {
        BranchSession session(ss, g, "fixture-contract");
        check(session.bind(error), "bind native page ownership to session");
        const auto address = session.pools().front().address;
        check(address != original, "pointers rebound before graph capture");
        check(session.begin(0, 4097, error), "begin forced prefix");
        check(!session.freeze(error), "pending tokens cannot be frozen");
        check(!session.begin(0, 1, error), "no overlapping write transaction");
        const auto initial_pools = session.pools();
        const auto initial_mapped = branch_test_mapped_bytes_by_pool(session);
        check(initial_mapped.size() == initial_pools.size(), "mapped extent inventory matches pools");
        for (size_t i = 0; i < initial_pools.size(); ++i) {
            check(initial_mapped[i] > 0 && initial_mapped[i] <= branch_test_reserved_capacity(initial_pools[i]),
                  "initial pool mapping is a positive prefix within rounded reserved capacity");
            gpu(cudaMemset(initial_pools[i].address, 21, initial_mapped[i]));
        }
        // The indexer's moving spare row is part of its actual contract.
        gpu(cudaMemset(q.idx_dead, 21, sizes.dead));
        gpu(cudaMemset(q.idx_tail, 25, sizes.tail));
        gpu(cudaMemset(q.idx_block_pos, 0, sizeof(int32_t)));
        std::vector<int32_t> ids(4097, 42);
        check(session.finish(ids, {1.25f, -0.5f}, error), "finish consumed prefix");
        auto root = session.freeze(error);
        check(bool(root), "freeze full state");
        const auto root_pages = session.ownership();
        const auto root_bytes = read(address, initial_mapped.front());
        const auto recurrent = read(ss.gdn_state, sizes.gdn);
        const auto ple = read(ss.ple_hist, sizes.ple);
        const auto before = BranchPages::counters();
        check(!session.begin(4096, 1, error), "reject wrong absolute position");
        check(session.begin(4097, 1, error), "make partial tail writable");
        for (const auto& p : session.pools()) {
            const size_t at = p.pooled ? (4097 / 4) * p.bytes_per_cell : 4097 * p.bytes_per_cell;
            gpu(cudaMemset((unsigned char*) p.address + at, 77, p.bytes_per_cell));
        }
        gpu(cudaMemset(ss.gdn_state, 91, sizes.gdn));
        gpu(cudaMemset(ss.ple_hist, 92, sizes.ple));
        check(session.finish({43}, {2.5f, -3.0f}, error), "finish A");
        auto a = session.freeze(error);
        check(bool(a), "freeze A");
        const auto after = BranchPages::counters();
        check(after.copied_bytes - before.copied_bytes <= session.pools().size() * 2 * vmm_granularity(),
              "COW copy bound independent of prefix length");
        check(session.restore(root, error), "restore complete root");
        check(session.pools().front().address == address, "stable address for captured kernels");
        check(read(address, root_bytes.size()) == root_bytes, "root KV byte audit");
        check(read(ss.gdn_state, sizes.gdn) == recurrent, "recurrent state restored");
        check(read(ss.ple_hist, sizes.ple) == ple, "PLE convolution state restored");
        check(session.logits() == std::vector<float>({1.25f, -0.5f}), "root frontier restored");
        check(ss.ple_prev[0] == 42 && ss.ple_prev[1] == 42, "PLE token window restored");
        const auto restored = session.ownership();
        check(restored.size() == root_pages.size(), "same page extent after restore");
        for (size_t i = 0; i < restored.size(); ++i)
            check(restored[i].allocation_id == root_pages[i].allocation_id, "restored identical physical handles");
        check(session.begin(4097, 1, error), "begin B from root");
        gpu(cudaMemset(ss.gdn_state, 93, sizes.gdn));
        check(session.finish({44}, {9.0f, 8.0f}, error), "finish B");
        check(session.restore(a, error), "restore A after B");
        check(session.logits() == std::vector<float>({2.5f, -3.0f}), "A frontier isolated");
        check(session.ids().back() == 43 && session.ids().size() == 4098, "A consumed frontier isolated");
        check(read(ss.gdn_state, sizes.gdn) == std::vector<unsigned char>(sizes.gdn, 91), "A recurrence isolated");
        check(!session.begin(ss.max_cells, 1, error), "capacity overflow refused");
        const auto reset_before = BranchPages::counters();
        check(session.reset(error), "reset private lease without discarding snapshots");
        check(session.ids().empty() && session.logits().empty(), "reset has no consumed frontier");
        check(!session.freeze(error), "empty reset cannot publish logits");
        check(session.pools().front().address == address, "reset keeps captured kernel addresses");
        check(session.ownership().empty(), "reset releases the mapped physical prefix");
        check(read(ss.gdn_state, sizes.gdn) == std::vector<unsigned char>(sizes.gdn, 0), "fresh recurrence is zero");
        check(ss.ple_prev[0] == -1 && ss.ple_prev[1] == -1, "reset clears PLE token window");
        check(BranchPages::counters().copied_bytes == reset_before.copied_bytes, "reset does not copy a discarded prefix");
        check(session.begin(0, 1, error), "new independent history after reset");
        const auto reset_pools = session.pools();
        const auto reset_mapped = branch_test_mapped_bytes_by_pool(session);
        check(reset_mapped.size() == reset_pools.size(), "reset mapping inventory matches pools");
        for (size_t i = 0; i < reset_pools.size(); ++i) {
            check(reset_mapped[i] > 0 && reset_mapped[i] <= branch_test_reserved_capacity(reset_pools[i]),
                  "new history maps a positive prefix within rounded reserved capacity");
            check(read(reset_pools[i].address, reset_mapped[i]) ==
                      std::vector<unsigned char>(reset_mapped[i], 0),
                  "fresh mapped KV extent is zero");
        }
        check(session.finish({99}, {5.0f, 6.0f}, error), "consume new history");
        check(session.restore(root, error), "restore retained root after reset");
        check(read(address, root_bytes.size()) == root_bytes, "reset did not mutate retained root pages");
        check(session.restore(a, error), "restore retained A after reset");
        check(read(ss.gdn_state, sizes.gdn) == std::vector<unsigned char>(sizes.gdn, 91), "reset did not mutate retained recurrence");
        // Optional offload must restore a complete consumed frontier. Validate
        // corruption and identity before touching the currently active child.
        check(session.restore(root, error), "activate root for cold checkpoint");
        const auto path = std::filesystem::temp_directory_path() /
            ("strata-branch-cold-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        size_t saved_bytes = 0;
        check(session.write(path.string(), saved_bytes, error), "write actual optional checkpoint bytes");
        check(std::filesystem::file_size(path) == saved_bytes && saved_bytes > sizes.gdn,
              "offload reports measured file bytes");
        check(session.restore(a, error), "activate A before refused cold loads");
        auto wrong_ids = ids;
        wrong_ids.back() = 77;
        check(!session.load(path.string(), wrong_ids, {1.25f, -0.5f}, error), "refuse wrong cold history");
        check(!session.load(path.string(), ids, {std::numeric_limits<float>::infinity()}, error),
              "refuse nonfinite cold frontier before mutation");
        check(session.ids().back() == 43 && session.logits() == std::vector<float>({2.5f, -3.0f}),
              "refused cold identity leaves active child unchanged");
        std::ifstream input(path, std::ios::binary);
        std::vector<char> raw((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        input.close();
        raw.back() ^= 1;
        const auto corrupt = path.string() + ".corrupt";
        std::ofstream output(corrupt, std::ios::binary);
        output.write(raw.data(), (std::streamsize)raw.size());
        output.close();
        check(!session.load(corrupt, ids, {1.25f, -0.5f}, error), "refuse actual corrupt checkpoint bytes");
        check(read(ss.gdn_state, sizes.gdn) == std::vector<unsigned char>(sizes.gdn, 91),
              "corrupt cold load never mutates active recurrence");
        check(session.load(path.string(), ids, {1.25f, -0.5f}, error), "load complete cold root");
        check(session.pools().front().address == address, "cold load keeps captured addresses");
        check(session.ids() == ids && session.logits() == std::vector<float>({1.25f, -0.5f}),
              "cold load restores exact consumed history and frontier");
        check(read(ss.gdn_state, sizes.gdn) == recurrent && read(ss.ple_hist, sizes.ple) == ple,
              "cold load restores recurrence and PLE");
        check(read(address, 4097 * session.pools().front().bytes_per_cell) ==
                  std::vector<unsigned char>(root_bytes.begin(), root_bytes.begin() + 4097 * session.pools().front().bytes_per_cell),
              "cold load restores consumed KV bytes");
        check(session.restore(a, error), "hot child survives cold root load");
        check(read(ss.gdn_state, sizes.gdn) == std::vector<unsigned char>(sizes.gdn, 91),
              "cold load never overwrites retained child");
        std::filesystem::remove(corrupt);
        std::filesystem::remove(path);
        if (format == 0) {
            check(session.reset(error), "fresh private window fixture");
            const size_t stride = session.pools().front().bytes_per_cell;
            const size_t page_cells = strata::kernels::qsa_real_shapes().page_size;
            const size_t boundary = vmm_granularity() / stride;
            check(boundary > 1 && boundary + 3 < size_t(ss.max_cells), "window fixture crosses a physical page");
            const size_t prefix = boundary - 1;
            const auto row = [&](size_t cell, size_t head) {
                return (unsigned char*) session.pools().front().address +
                    (cell / page_cells) * page_cells * stride +
                    (head * page_cells + cell % page_cells) * stride / g.n_head_kv;
            };
            check(session.begin(0, prefix, error), "map speculative window source");
            const auto head_bytes = stride / g.n_head_kv;
            for (int64_t h = 0; h < g.n_head_kv; ++h) gpu(cudaMemset(row(prefix - 1, h), 19, head_bytes));
            check(session.finish(std::vector<int32_t>(prefix, 42), {2.0f, 1.0f}, error), "finish window source");
            const auto parent = session.freeze(error);
            check(bool(parent), "retain the window source pages");
            const auto bytes = branch_test_mapped_bytes_by_pool(session);
            check(session.begin(prefix, 4, error), "open a speculative window across page ends");
            for (size_t i = prefix; i < prefix + 4; ++i)
                for (int64_t h = 0; h < g.n_head_kv; ++h) gpu(cudaMemset(row(i, h), 67, head_bytes));
            check(branch_test_mapped_bytes_by_pool(session).front() > bytes.front(), "speculation maps a new physical page");
            check(!session.freeze(error), "unverified tokens cannot be checkpointed");
            check(session.restrict_text_window(0, [&] {
                gpu(cudaMemset(ss.gdn_state, 0, sizes.gdn));
                return true;
            }, error), "discard unverified writes and restore active recurrence");
            check(session.ids().size() == prefix && session.logits() == std::vector<float>({2.0f, 1.0f}),
                  "discard never advances the consumed frontier");
            check(branch_test_mapped_bytes_by_pool(session) == bytes, "discard releases newly mapped suffix pages");
            for (int64_t h = 0; h < g.n_head_kv; ++h) {
                check(read(row(prefix - 1, h), head_bytes) == std::vector<unsigned char>(head_bytes, 19),
                      "discard keeps all committed head rows");
                check(read(row(prefix, h), head_bytes) == std::vector<unsigned char>(head_bytes, 0),
                      "discard clears every rejected head row in the retained page");
            }
            check(session.restore(parent, error), "retained source survives the speculative transaction");
            check(read(row(prefix - 1, 0), head_bytes) == std::vector<unsigned char>(head_bytes, 19),
                  "retained source still contains its original bytes");
            check(session.begin(prefix, 4, error), "open another speculative window at the same source");
            for (size_t i = prefix; i < prefix + 4; ++i)
                for (int64_t h = 0; h < g.n_head_kv; ++h) gpu(cudaMemset(row(i, h), 26, head_bytes));
            check(session.restrict_text_window(2, [&] {
                gpu(cudaMemset(ss.gdn_state, 0, sizes.gdn));
                return true;
            }, error), "keep the verified prefix of a private window");
            check(!session.freeze(error), "a restricted window still needs a consumed-frontier finish");
            check(session.finish({69, 70}, {3.0f, 2.0f}, error), "finish exactly the verified prefix");
            check(session.ids().size() == prefix + 2, "partial acceptance advances by exactly two tokens");
            for (int64_t h = 0; h < g.n_head_kv; ++h) {
                check(read(row(prefix + 1, h), head_bytes) == std::vector<unsigned char>(head_bytes, 26),
                      "partial acceptance keeps verified K/V cells on the new physical page");
                check(read(row(prefix + 2, h), head_bytes) == std::vector<unsigned char>(head_bytes, 0),
                      "partial acceptance clears the rejected continuation");
            }
            check(session.restore(parent, error), "restore the source after partial acceptance");
            check(session.ids().size() == prefix, "the source remains fixed after partial acceptance");
        }
    }
    check((q.k_pool ? (void*) q.k_pool : q.k_q ? (void*) q.k_q : (void*) q.k_q4) == original,
          "release restores borrowed session pointers");
    const auto end = BranchPages::counters();
    check(end.live_bytes == baseline.live_bytes, "all derived GPU pages released");
    gpu(cudaFreeHost(q.host_step)); gpu(cudaFreeHost(q.host_pos));
    gpu(cudaFree(ss.gdn_state)); gpu(cudaFree(ss.ple_hist)); gpu(cudaFree(arena));
}

int main() {
    gpu(cudaSetDevice(0));
    for (int format = 0; format < 4; ++format) exercise(format);
    std::printf("{\"status\":\"PASS\",\"checks\":%d,\"formats\":4,\"model_forward\":false}\n", checks);
}
