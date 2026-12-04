#include "strata/core/checkpoint_weights.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace strata::core {
namespace {

constexpr uint64_t alignment = 256;
constexpr size_t staging_bytes = 8 << 20;
constexpr size_t max_transform_bytes = 64 << 20;
constexpr size_t max_rank = 8;
constexpr size_t sample_bytes = 64;

void copy_checked(void* target, const void* source, size_t count, decltype(cudaMemcpyHostToDevice) kind) {
    const auto status = cudaMemcpy(target, source, count, kind);
    if (status != cudaSuccess) throw CudaError(cudaGetErrorString(status), static_cast<int>(status));
}

void verify_sample(const char* target, const char* source, size_t count) {
    std::array<char, sample_bytes> readback;
    copy_checked(readback.data(), target, count, cudaMemcpyDeviceToHost);
    if (std::memcmp(readback.data(), source, count) != 0) {
        throw std::runtime_error("checkpoint upload readback differs from source");
    }
}

uint64_t read_u64(std::istream& row) {
    std::string field;
    row >> field;
    uint64_t number = 0;
    const auto end = field.data() + field.size();
    const auto result = std::from_chars(field.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::runtime_error("invalid integer in checkpoint range " + field);
    }
    return number;
}

std::pair<SourceDType, uint64_t> dtype_of(const std::string& dtype) {
    if (dtype == "BF16") return {SourceDType::Bf16, 2};
    if (dtype == "F8_E4M3") return {SourceDType::Fp8E4M3, 1};
    if (dtype == "F32") return {SourceDType::F32, 4};
    if (dtype == "I64") return {SourceDType::I64, 8};
    throw std::runtime_error("unsupported checkpoint dtype " + dtype);
}

using Tensors = std::map<std::string, CheckpointTensor>;
using Shards = std::map<std::filesystem::path, std::vector<CheckpointTensor*>>;

void read_plan(const std::filesystem::path& directory, std::istream& plan, Tensors& tensors, Shards& shards) {
    std::string line;
    if (!std::getline(plan, line) || line != "strata-checkpoint-ranges-v1") {
        throw std::runtime_error("unrecognized checkpoint range plan");
    }
    while (std::getline(plan, line)) {
        std::istringstream row(line);
        std::string name, tier, dtype, file, extra;
        row >> name >> tier >> dtype >> file;
        const auto relative = std::filesystem::path(file);
        if (!row || relative.filename() != relative || relative.extension() != ".safetensors" ||
            (tier != "device" && tier != "file")) {
            throw std::runtime_error("invalid checkpoint range " + name);
        }
        CheckpointTensor tensor;
        tensor.file = directory / relative;
        tensor.offset = read_u64(row);
        tensor.device_resident = tier == "device";
        const auto rank = read_u64(row);
        if (rank > max_rank) throw std::runtime_error("rank exceeds checkpoint range limit for " + name);
        const auto [format, element_bytes] = dtype_of(dtype);
        tensor.dtype = format;
        tensor.bytes = element_bytes;
        for (uint64_t dim = 0; dim < rank; ++dim) {
            const auto extent = read_u64(row);
            if (!extent || extent > std::numeric_limits<uint64_t>::max() / tensor.bytes) {
                throw std::runtime_error("invalid shape for " + name);
            }
            tensor.shape.push_back(extent);
            tensor.bytes *= extent;
        }
        tensor.scale_block = {read_u64(row), read_u64(row)};
        if (!(row >> tensor.scale) || (row >> extra)) throw std::runtime_error("invalid scale reference for " + name);
        const auto [entry, inserted] = tensors.emplace(name, std::move(tensor));
        if (!inserted) throw std::runtime_error("duplicate checkpoint range " + name);
        shards[entry->second.file].push_back(&entry->second);
    }
    if (!plan.eof() || tensors.empty()) throw std::runtime_error("empty or unreadable checkpoint range plan");
}

void check_scales(const Tensors& tensors) {
    for (const auto& [name, tensor] : tensors) {
        const auto [block_rows, block_cols] = tensor.scale_block;
        if (tensor.dtype != SourceDType::Fp8E4M3) {
            if (tensor.scale != "-" || block_rows || block_cols) throw std::runtime_error("unexpected scale for " + name);
            continue;
        }
        const auto entry = tensors.find(tensor.scale);
        if (entry == tensors.end() || tensor.shape.size() != 2 ||
            entry->second.device_resident != tensor.device_resident || (block_rows == 0) != (block_cols == 0)) {
            throw std::runtime_error("missing or incompatible FP8 scale for " + name);
        }
        const auto& scale = entry->second;
        if (!block_rows && scale.dtype == SourceDType::Bf16 && scale.shape == std::vector<uint64_t>{1}) continue;
        if (block_rows && scale.dtype == SourceDType::F32 && scale.shape == std::vector<uint64_t>{
                1 + (tensor.shape[0] - 1) / block_rows, 1 + (tensor.shape[1] - 1) / block_cols}) continue;
        throw std::runtime_error("invalid FP8 scale geometry for " + name);
    }
}

uint64_t check_ranges(Shards& shards) {
    uint64_t capacity = 0;
    for (auto& [file, ranges] : shards) {
        const auto file_bytes = std::filesystem::file_size(file);
        if (file_bytes > uint64_t{std::numeric_limits<std::streamoff>::max()}) {
            throw std::runtime_error("checkpoint shard exceeds supported file offset extent");
        }
        std::sort(ranges.begin(), ranges.end(), [](auto* a, auto* b) { return a->offset < b->offset; });
        uint64_t frontier = 0;
        for (const auto* tensor : ranges) {
            if (tensor->offset < frontier || tensor->offset > file_bytes || tensor->bytes > file_bytes - tensor->offset) {
                throw std::runtime_error("overlapping or truncated tensor range in " + file.filename().string());
            }
            frontier = tensor->offset + tensor->bytes;
            if (!tensor->device_resident) continue;
            const auto pad = (alignment - capacity % alignment) % alignment;
            const auto available = std::numeric_limits<size_t>::max() - capacity;
            if (pad > available || tensor->device_storage_bytes > available - pad) {
                throw std::runtime_error("checkpoint device size overflow");
            }
            capacity += pad + tensor->device_storage_bytes;
        }
    }
    if (!capacity) throw std::runtime_error("checkpoint range plan has no device weights");
    return capacity;
}

} // namespace

CheckpointWeights::CheckpointWeights(const std::filesystem::path& directory, std::istream& plan,
                                     int device, uint64_t reserve_bytes, bool verify_uploads,
                                     const CheckpointUploadFormat& format) {
    Shards shards;
    read_plan(directory, plan, tensors_, shards);
    check_scales(tensors_);
    std::map<const CheckpointTensor*, CheckpointUpload> transforms;
    for (auto& [name, tensor] : tensors_) {
        if (!tensor.device_resident) continue;
        tensor.device_storage_bytes = tensor.bytes;
        auto upload = format ? format(name, tensor) : CheckpointUpload{};
        if (!upload.convert) continue;
        if (!upload.bytes || upload.bytes > max_transform_bytes || tensor.bytes > max_transform_bytes)
            throw std::runtime_error("checkpoint transform exceeds its staging limit for " + name);
        tensor.device_storage_bytes = upload.bytes;
        transforms.emplace(&tensor, std::move(upload));
    }
    const auto capacity = check_ranges(shards);
    const auto info = device_info(device);
    if (reserve_bytes > info.free_bytes || capacity > info.free_bytes - reserve_bytes) {
        throw std::runtime_error("checkpoint placement requires " + std::to_string(capacity) +
                                 " bytes with " + std::to_string(reserve_bytes) + " bytes reserved");
    }
    arena_ = std::make_unique<DeviceArena>(capacity, device);
    std::vector<char> staging(staging_bytes);
    std::vector<char> converted;
    for (const auto& [file, ranges] : shards) {
        std::ifstream reader(file, std::ios::binary);
        if (!reader) throw std::runtime_error("cannot open checkpoint shard " + file.filename().string());
        for (auto* tensor : ranges) {
            if (!tensor->device_resident) continue;
            auto* target = static_cast<char*>(arena_->alloc(tensor->device_storage_bytes, alignment));
            reader.seekg(static_cast<std::streamoff>(tensor->offset));
            const auto upload_piece = [&](const char* data, uint64_t count, uint64_t copied) {
                copy_checked(target + copied, data, count, cudaMemcpyHostToDevice);
                if (verify_uploads && copied == 0) {
                    const auto sample = std::min<uint64_t>(sample_bytes, count);
                    verify_sample(target, data, sample);
                    readback_bytes_ += sample;
                }
                const auto extent = tensor->device_storage_bytes;
                if (verify_uploads && copied + count == extent && extent > sample_bytes) {
                    const auto sample = std::min<uint64_t>({sample_bytes, count, extent - sample_bytes});
                    verify_sample(target + extent - sample, data + count - sample, sample);
                    readback_bytes_ += sample;
                }
            };
            const auto read_piece = [&](uint64_t count) {
                if (!reader.read(staging.data(), static_cast<std::streamsize>(count)))
                    throw std::runtime_error("short read from checkpoint shard " + file.filename().string());
            };
            if (const auto it = transforms.find(tensor); it != transforms.end()) {
                staging.resize(std::max<uint64_t>(staging_bytes, tensor->bytes));
                converted.resize(tensor->device_storage_bytes);
                read_piece(tensor->bytes);
                it->second.convert(std::span(staging.data(), tensor->bytes), converted);
                upload_piece(converted.data(), converted.size(), 0);
            } else {
                for (uint64_t copied = 0; copied < tensor->bytes;) {
                    const auto count = std::min<uint64_t>(staging_bytes, tensor->bytes - copied);
                    read_piece(count);
                    upload_piece(staging.data(), count, copied);
                    copied += count;
                }
            }
            tensor->device_data = target;
            bytes_uploaded_ += tensor->device_storage_bytes;
            ++ranges_uploaded_;
        }
    }
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess) throw CudaError(cudaGetErrorString(status), static_cast<int>(status));
}

} // namespace strata::core
