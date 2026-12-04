#include "strata/core/qwen4_ngram.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/fp8_bits.hpp"
#include "strata/kernels/ngram_gather.hpp"

#include <cuda_runtime.h>

#include <cstring>
#include <fstream>

namespace strata::core {

strata::kernels::PleWeights qwen4_ple_weights(const Qwen4Model& model) {
    const LayerView layer(model.weights(), model.ple_layer());
    strata::kernels::PleWeights weights;
    weights.key_bf16 = static_cast<const uint16_t*>(layer.get("ple_key.weight")->data);
    weights.value_bf16 = static_cast<const uint16_t*>(layer.get("ple_value.weight")->data);
    weights.norm_key = static_cast<const float*>(layer.get("ple_norm_key.weight")->data);
    weights.norm_query = static_cast<const float*>(layer.get("ple_norm_query.weight")->data);
    weights.norm_conv = static_cast<const float*>(layer.get("ple_norm_conv.weight")->data);
    weights.conv1d_f16 = static_cast<const uint16_t*>(layer.get("ple_conv1d.weight")->data);
    weights.fp32_value = true;
    return weights;
}

void qwen4_ngram_embedding(const Qwen4Model& model, int32_t token, const int32_t* previous,
                           float* device_output, void* stream) {
    using namespace strata::kernels;
    if (!device_output || !previous || token < 0 || token >= model.vocabulary() ||
        previous[0] >= model.vocabulary() || previous[1] >= model.vocabulary())
        throw std::invalid_argument("invalid Qwen4 n-gram frontier");
    const auto& table = model.ngrams();
    std::array<uint32_t, PLE_N_HEADS> ids;
    ngram_rows(&token, previous, 1, table.constants, ids.data());
    const auto row_bytes = table.row_width * (table.fp8 ? 1 : sizeof(uint16_t));
    const auto resolve = [&](uint32_t id) {
        const auto* shard = table.shards.at(id / table.rows_per_shard);
        return std::pair(shard, (id % table.rows_per_shard) * row_bytes);
    };
    if (table.device_resident) {
        NgramDeviceRows rows;
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto [shard, offset] = resolve(ids[i]);
            rows.value[i] = static_cast<const uint8_t*>(shard->device_data) + offset;
        }
        ngram_gather_device(rows, static_cast<int>(table.row_width), table.fp8, table.scale, device_output, stream);
        return;
    }

    std::vector<uint8_t> raw(row_bytes);
    std::vector<float> host_output(table.row_width * ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const auto [shard, offset] = resolve(ids[i]);
        std::ifstream file(shard->file, std::ios::binary);
        file.seekg(static_cast<std::streamoff>(shard->offset + offset));
        if (!file.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size())))
            throw std::runtime_error("short Qwen4 n-gram row read from " + shard->file.filename().string());
        auto* out = host_output.data() + i * table.row_width;
        for (size_t j = 0; j < table.row_width; ++j) {
            if (table.fp8) out[j] = f32_from_e4m3fn(raw[j]) * table.scale;
            else {
                uint16_t bits;
                std::memcpy(&bits, raw.data() + j * sizeof(bits), sizeof(bits));
                out[j] = f32_from_bf16(bits);
            }
        }
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    auto status = cudaMemcpyAsync(device_output, host_output.data(), host_output.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, cs);
    if (status == cudaSuccess) status = cudaStreamSynchronize(cs);
    if (status != cudaSuccess) throw CudaError(cudaGetErrorString(status), static_cast<int>(status));
}

} // namespace strata::core
