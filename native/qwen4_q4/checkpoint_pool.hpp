#pragma once

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace pcc {
// An opt-in, worker-local store of disposable session copies. The caller holds
// the directory lock through flush/rename or through the entire restore.
class checkpoint_pool {
    using path = std::filesystem::path;
    using entry = std::filesystem::directory_entry;
    path directory, destination;
    uint64_t budget = 0;
    int lock_fd = -1;

    static bool managed(const path& file) {
        const auto name = file.filename().string();
        return name.size() == 69 && name.ends_with(".slot") &&
            name.find_first_not_of("0123456789abcdef") == 64;
    }

public:
    checkpoint_pool() = default;
    checkpoint_pool(const checkpoint_pool&) = delete;
    checkpoint_pool& operator=(const checkpoint_pool&) = delete;
    ~checkpoint_pool() {
#ifdef __linux__
        if (lock_fd >= 0) ::close(lock_fd);
#endif
    }
    bool open(const path& target, std::string& error) {
        const char* root = std::getenv("PCC_CHECKPOINT_DIRECTORY");
        if (!root || !*root) return true;
        directory = root;
        destination = target;
        if (destination.parent_path() != directory || !managed(destination)) {
            error = "managed checkpoint requires a content key in the configured directory";
            return false;
        }
        const char* setting = std::getenv("PCC_CHECKPOINT_BUDGET_BYTES");
        const std::string_view value(setting ? setting : "");
        const auto end = value.data() + value.size();
        auto result = std::from_chars(value.data(), end, budget);
        if (result.ec != std::errc{} || result.ptr != end || budget == 0) {
            error = "invalid PCC_CHECKPOINT_BUDGET_BYTES";
            return false;
        }
#ifdef __linux__
        lock_fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
        if (lock_fd >= 0 && ::flock(lock_fd, LOCK_EX | LOCK_NB) == 0) return true;
#endif
        error = "checkpoint directory unavailable or in use";
        return false;
    }
    void reserve(uint64_t incoming, uint64_t floor) const {
        if (!budget) return;
        if (incoming > budget) throw std::runtime_error("checkpoint exceeds disk budget");
        uint64_t used = 0;
        std::vector<std::pair<std::filesystem::file_time_type, path>> victims;
        for (const entry& item : std::filesystem::directory_iterator(directory)) {
            if (!std::filesystem::is_regular_file(item.symlink_status()))
                throw std::runtime_error("unexpected entry in private checkpoint directory");
            const auto size = item.file_size();
            if (size > std::numeric_limits<uint64_t>::max() - used)
                throw std::runtime_error("checkpoint byte count overflow");
            used += size;
            if (managed(item.path()) && item.path() != destination)
                victims.emplace_back(item.last_write_time(), item.path());
        }
        std::sort(victims.begin(), victims.end());
        auto next = victims.begin();
        while (true) {
            const auto free = std::filesystem::space(directory).available;
            if (used <= budget - incoming && free >= incoming && free - incoming >= floor) return;
            if (next == victims.end()) throw std::runtime_error("checkpoint disk budget or free-space floor reached");
            const auto& victim = (next++)->second;
            const auto size = std::filesystem::file_size(victim);
            if (!std::filesystem::remove(victim)) throw std::runtime_error("checkpoint eviction failed");
            used -= size;
        }
    }
    bool enabled() const { return budget != 0; }
    void used() const {
        if (!budget) return;
        std::error_code ignored;
        std::filesystem::last_write_time(destination, std::filesystem::file_time_type::clock::now(), ignored);
    }
};
}
