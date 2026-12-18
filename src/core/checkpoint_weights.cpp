#include "strata/core/checkpoint_weights.hpp"
#include "strata/core/conversation_memory.hpp"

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

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw CudaError(std::string(operation) + ": " + cudaGetErrorString(status), static_cast<int>(status));
}

void verify_sample(const char* target, const char* source, size_t count, bool host) {
    std::array<char, sample_bytes> readback;
    const auto kind = host ? cudaMemcpyDefault : cudaMemcpyDeviceToHost;
    check(cudaMemcpy(readback.data(), target, count, kind), "checkpoint readback");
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

std::pair<SourceDType, uint64_t> dtype_of(const std::string& dtype, bool nano) {
    if (nano) {
        if (dtype == "MXFP4_PAIR") return {SourceDType::MxFp4Pair, 1};
        if (dtype == "E8M0") return {SourceDType::E8M0, 1};
        if (dtype == "MX_BF16") return {SourceDType::MxBf16, 2};
        if (dtype != "BF16" && dtype != "F32") throw std::runtime_error("unsupported Nano dtype " + dtype);
    }
    if (dtype == "BF16") return {SourceDType::Bf16, 2};
    if (dtype == "F8_E4M3") return {SourceDType::Fp8E4M3, 1};
    if (dtype == "F32") return {SourceDType::F32, 4};
    if (dtype == "I64") return {SourceDType::I64, 8};
    throw std::runtime_error("unsupported checkpoint dtype " + dtype);
}

using Tensors = std::map<std::string, CheckpointTensor>;
using Shards = std::map<std::filesystem::path, std::vector<CheckpointTensor*>>;

void read_plan(const std::filesystem::path& directory, std::istream& plan, Tensors& tensors, Shards& shards,
               std::vector<CheckpointTensor*>* order) {
    std::string line;
    if (!std::getline(plan, line) || line != (order ? "strata-nano-ranges-v1" : "strata-checkpoint-ranges-v1")) {
        throw std::runtime_error("unrecognized checkpoint range plan");
    }
    while (std::getline(plan, line)) {
        std::istringstream row(line);
        std::string name, tier, dtype, file, extra;
        row >> name >> tier >> dtype >> file;
        const auto relative = std::filesystem::path(file);
        if (!row || relative.filename() != relative || relative.extension() != ".safetensors" ||
            (tier != "device" && tier != "file" && tier != "host")) {
            throw std::runtime_error("invalid checkpoint range " + name);
        }
        if (order && tier != "device") throw std::runtime_error("Nano requires device placement");
        CheckpointTensor tensor;
        tensor.file = directory / relative;
        tensor.offset = read_u64(row);
        if (tier == "device") tensor.placement = CheckpointPlacement::Device;
        if (tier == "host") tensor.placement = CheckpointPlacement::Host;
        const auto rank = read_u64(row);
        if (rank > max_rank) throw std::runtime_error("rank exceeds checkpoint range limit for " + name);
        const auto [format, element_bytes] = dtype_of(dtype, order != nullptr);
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
        if (order) order->push_back(&entry->second);
        shards[entry->second.file].push_back(&entry->second);
    }
    if (!plan.eof() || tensors.empty()) throw std::runtime_error("empty or unreadable checkpoint range plan");
}

void check_scales(const Tensors& tensors, bool nano) {
    for (const auto& [name, tensor] : tensors) {
        const auto [block_rows, block_cols] = tensor.scale_block;
        const bool packed = tensor.dtype == SourceDType::MxFp4Pair;
        if (packed || tensor.dtype == SourceDType::MxBf16) {
            // Shapes follow the source bytes for packed pairs. Each exponent
            // covers 32 logical values, hence 16 packed columns.
            const uint64_t stride = packed ? 16 : 32;
            const auto scale = tensors.find(tensor.scale);
            if (!name.ends_with(".weight") || tensor.shape.size() != 2 ||
                block_rows != 1 || block_cols != 32 || tensor.shape[1] % stride ||
                tensor.scale != (packed ? name + "_scale" : name.substr(0, name.size() - 6) + "qscale_weight") ||
                scale == tensors.end() ||
                scale->second.dtype != (packed ? SourceDType::E8M0 : SourceDType::F32) ||
                scale->second.shape != std::vector<uint64_t>{tensor.shape[0], tensor.shape[1] / stride})
                throw std::runtime_error("invalid Nano scale for " + name);
            continue;
        }
        if (nano && name.ends_with(".qscale_weight")) {
            const auto weight = tensors.find(name.substr(0, name.size() - 13) + "weight");
            if (weight == tensors.end() || weight->second.dtype != SourceDType::MxBf16)
                throw std::runtime_error("orphan Nano trunk scale " + name);
        }
        if (tensor.dtype == SourceDType::E8M0) {
            auto weight = tensors.find(name.substr(0, name.size() - 6));
            if (!name.ends_with(".weight_scale") || weight == tensors.end() ||
                weight->second.dtype != SourceDType::MxFp4Pair)
                throw std::runtime_error("orphan Nano exponent " + name);
        }
        if (tensor.dtype != SourceDType::Fp8E4M3) {
            if (tensor.scale != "-" || block_rows || block_cols) throw std::runtime_error("unexpected scale for " + name);
            continue;
        }
        const auto entry = tensors.find(tensor.scale);
        if (entry == tensors.end() || tensor.shape.size() != 2 ||
            entry->second.placement != tensor.placement || (block_rows == 0) != (block_cols == 0)) {
            throw std::runtime_error("missing or incompatible FP8 scale for " + name);
        }
        const auto& scale = entry->second;
        if (!block_rows && scale.dtype == SourceDType::Bf16 && scale.shape == std::vector<uint64_t>{1}) continue;
        if (block_rows && scale.dtype == SourceDType::F32 && scale.shape == std::vector<uint64_t>{
                1 + (tensor.shape[0] - 1) / block_rows, 1 + (tensor.shape[1] - 1) / block_cols}) continue;
        throw std::runtime_error("invalid FP8 scale geometry for " + name);
    }
}

struct ArenaSizes {
    uint64_t device = 0;
    uint64_t host = 0;
};

ArenaSizes check_ranges(Shards& shards) {
    ArenaSizes sizes;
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
            if (tensor->placement == CheckpointPlacement::File) continue;
            auto& capacity = tensor->placement == CheckpointPlacement::Host ? sizes.host : sizes.device;
            const auto pad = (alignment - capacity % alignment) % alignment;
            const auto available = std::numeric_limits<size_t>::max() - capacity;
            if (pad > available || tensor->storage_bytes > available - pad) {
                throw std::runtime_error("checkpoint arena size overflow");
            }
            capacity += pad + tensor->storage_bytes;
        }
    }
    if (!sizes.device) throw std::runtime_error("checkpoint range plan has no device weights");
    return sizes;
}

} // namespace

void CheckpointWeights::FreeManaged::operator()(char* address) const noexcept {
    cudaFree(address);
}

CheckpointWeights::CheckpointWeights(const std::filesystem::path& directory, std::istream& plan,
                                     int device, uint64_t reserve_bytes, bool verify_uploads,
                                     const CheckpointUploadFormat& format)
    : CheckpointWeights(directory, plan, device, reserve_bytes, verify_uploads, format, false) {}

CheckpointWeights::CheckpointWeights(NanoRanges, const std::filesystem::path& directory,
                                     std::istream& plan, int device, uint64_t reserve_bytes, bool verify_uploads)
    : CheckpointWeights(directory, plan, device, reserve_bytes, verify_uploads, {}, true) {}

CheckpointWeights::CheckpointWeights(const std::filesystem::path& directory, std::istream& plan,
                                     int device, uint64_t reserve_bytes, bool verify_uploads,
                                     const CheckpointUploadFormat& format, bool nano) {
    Shards shards;
    std::vector<CheckpointTensor*> order;
    read_plan(directory, plan, tensors_, shards, nano ? &order : nullptr);
    check_scales(tensors_, nano);
    std::map<const CheckpointTensor*, CheckpointUpload> transforms;
    for (auto& [name, tensor] : tensors_) {
        if (tensor.placement == CheckpointPlacement::File) continue;
        tensor.storage_bytes = tensor.bytes;
        auto upload = format ? format(name, tensor) : CheckpointUpload{};
        if (!upload.convert) continue;
        if (tensor.placement != CheckpointPlacement::Device)
            throw std::runtime_error("checkpoint transform requires device placement for " + name);
        if (!upload.bytes || upload.bytes > max_transform_bytes || tensor.bytes > max_transform_bytes)
            throw std::runtime_error("checkpoint transform exceeds its staging limit for " + name);
        tensor.storage_bytes = upload.bytes;
        transforms.emplace(&tensor, std::move(upload));
    }
    auto sizes = check_ranges(shards);
    if (nano) {
        // Source reads stay sequential. Destination order groups all experts
        // of each projection into one contiguous kernel argument.
        const auto pad = (alignment - sizes.device % alignment) % alignment;
        if (pad > std::numeric_limits<size_t>::max() - sizes.device)
            throw std::runtime_error("Nano arena size overflow");
        sizes.device += pad;
    }
    const auto info = device_info(device);
    if (reserve_bytes > info.free_bytes || sizes.device > info.free_bytes - reserve_bytes) {
        throw std::runtime_error("checkpoint placement requires " + std::to_string(sizes.device) +
                                 " bytes with " + std::to_string(reserve_bytes) + " bytes reserved");
    }
    if (sizes.host) {
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP)
        int concurrent_access = 0;
        check(cudaDeviceGetAttribute(&concurrent_access, cudaDevAttrConcurrentManagedAccess, device),
              "checkpoint host placement capability");
        if (!concurrent_access)
            throw std::runtime_error("checkpoint host placement requires concurrent CUDA managed access");
        constexpr uint64_t host_reserve = 2ull << 30;
        if (!conversation_memory_admit(available_host_bytes(), sizes.host, host_reserve))
            throw std::runtime_error("checkpoint host placement requires " + std::to_string(sizes.host) +
                                     " bytes of available RAM with 2 GiB reserved");
        void* host = nullptr;
        check(cudaMallocManaged(&host, sizes.host, cudaMemAttachGlobal), "allocate checkpoint host weights");
        host_arena_.reset(static_cast<char*>(host));
        // Let the kernels read host pages directly over PCIe once the loader fills them.
#if CUDART_VERSION >= 13000
        const cudaMemLocation cpu{cudaMemLocationTypeHost, 0}, gpu{cudaMemLocationTypeDevice, device};
#else
        const int cpu = cudaCpuDeviceId, gpu = device;
#endif
        check(cudaMemAdvise(host, sizes.host, cudaMemAdviseSetPreferredLocation, cpu),
              "prefer host memory for checkpoint weights");
        check(cudaMemAdvise(host, sizes.host, cudaMemAdviseSetAccessedBy, gpu),
              "map checkpoint weights for GPU access");
        host_bytes_ = sizes.host;
#else
        throw std::runtime_error("checkpoint host placement requires CUDA");
#endif
    }
    arena_ = std::make_unique<DeviceArena>(sizes.device, device);
    for (auto* tensor : order) tensor->device_data = arena_->alloc(tensor->storage_bytes, alignment);
    uint64_t host_used = 0;
    std::vector<char> staging(staging_bytes);
    std::vector<char> converted;
    for (const auto& [file, ranges] : shards) {
        std::ifstream reader(file, std::ios::binary);
        if (!reader) throw std::runtime_error("cannot open checkpoint shard " + file.filename().string());
        for (auto* tensor : ranges) {
            if (tensor->placement == CheckpointPlacement::File) continue;
            const bool host = tensor->placement == CheckpointPlacement::Host;
            char* target;
            if (nano) {
                target = static_cast<char*>(const_cast<void*>(tensor->device_data));
            } else if (host) {
                host_used += (alignment - host_used % alignment) % alignment;
                target = host_arena_.get() + host_used;
                host_used += tensor->storage_bytes;
            } else {
                target = static_cast<char*>(arena_->alloc(tensor->storage_bytes, alignment));
            }
            reader.seekg(static_cast<std::streamoff>(tensor->offset));
            const auto upload_piece = [&](const char* data, uint64_t count, uint64_t copied) {
                if (host) std::memcpy(target + copied, data, count);
                else check(cudaMemcpy(target + copied, data, count, cudaMemcpyHostToDevice), "checkpoint upload");
                if (verify_uploads && copied == 0) {
                    const auto sample = std::min<uint64_t>(sample_bytes, count);
                    verify_sample(target, data, sample, host);
                    readback_bytes_ += sample;
                }
                const auto extent = tensor->storage_bytes;
                if (verify_uploads && copied + count == extent && extent > sample_bytes) {
                    const auto sample = std::min<uint64_t>({sample_bytes, count, extent - sample_bytes});
                    verify_sample(target + extent - sample, data + count - sample, sample, host);
                    readback_bytes_ += sample;
                }
            };
            const auto read_piece = [&](uint64_t count) {
                if (!reader.read(staging.data(), static_cast<std::streamsize>(count)))
                    throw std::runtime_error("short read from checkpoint shard " + file.filename().string());
            };
            if (const auto it = transforms.find(tensor); it != transforms.end()) {
                staging.resize(std::max<uint64_t>(staging_bytes, tensor->bytes));
                converted.resize(tensor->storage_bytes);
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
            if (!host) {
                bytes_uploaded_ += tensor->storage_bytes;
                ++ranges_uploaded_;
            }
        }
    }
    check(cudaDeviceSynchronize(), "checkpoint load");
}

} // namespace strata::core
