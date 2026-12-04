#pragma once

#include "strata/core/device.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace strata::core {

enum class SourceDType { Bf16, Fp8E4M3, F32, I64 };

struct CheckpointTensor {
    std::filesystem::path file;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape; // Source order, outermost axis first.
    SourceDType dtype = SourceDType::Bf16;
    std::string scale;
    std::array<uint64_t, 2> scale_block{};
    bool device_resident = false;
    const void* device_data = nullptr;
    uint64_t device_storage_bytes = 0;
};

struct CheckpointUpload {
    uint64_t bytes = 0;
    std::function<void(std::span<const char>, std::span<char>)> convert;
};

using CheckpointUploadFormat = std::function<CheckpointUpload(const std::string&, const CheckpointTensor&)>;

/// Staging of source-native weights, with optional bounded per-tensor transforms.
/// File-backed entries are kept as
/// ranges so the active weight allocation can fit independently of model size.
class CheckpointWeights {
public:
    CheckpointWeights(const std::filesystem::path& directory, std::istream& plan,
                      int device, uint64_t reserve_bytes, bool verify_uploads = false,
                      const CheckpointUploadFormat& format = {});

    const std::map<std::string, CheckpointTensor>& tensors() const { return tensors_; }
    uint64_t device_bytes() const { return arena_->capacity(); }
    uint64_t bytes_uploaded() const { return bytes_uploaded_; }
    size_t ranges_uploaded() const { return ranges_uploaded_; }
    uint64_t readback_bytes() const { return readback_bytes_; }

private:
    std::map<std::string, CheckpointTensor> tensors_;
    std::unique_ptr<DeviceArena> arena_;
    uint64_t bytes_uploaded_ = 0;
    size_t ranges_uploaded_ = 0;
    uint64_t readback_bytes_ = 0;
};

} // namespace strata::core
