// Allocate outputs with torch's graph-aware allocator and launch on the active stream.
#include <torch/csrc/utils/pybind.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <pybind11/stl.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAFunctions.h>
#include "strata_ops.hpp"

namespace {
using at::Tensor;

void require(const Tensor& t, at::ScalarType type, int dims) {
    TORCH_CHECK(t.is_cuda() && t.get_device() == c10::cuda::current_device() &&
                t.scalar_type() == type && t.dim() == dims && t.is_contiguous() && t.numel() > 0,
                "invalid Nano CUDA tensor");
}

Tensor quantize(const Tensor& x) {
    require(x, at::kBFloat16, 2);
    TORCH_CHECK(x.size(1) % 32 == 0 && x.numel() <= (1 << 28), "invalid Nano activation extent");
    auto y = at::empty(x.sizes(), x.options());
    strata::nano::quantize(x.const_data_ptr(), y.mutable_data_ptr(), x.numel(), c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::pair<Tensor, Tensor> route(const Tensor& logits, const Tensor& bias) {
    require(logits, at::kFloat, 2);
    require(bias, at::kFloat, 1);
    const auto rows = logits.size(0);
    TORCH_CHECK(rows <= 256 && logits.size(1) == 512 && bias.numel() == 512, "invalid Nano routing extent");
    auto weights = at::empty({rows, 10}, logits.options());
    auto ids = at::empty({rows, 10}, logits.options().dtype(at::kLong));
    strata::nano::route(logits.const_data_ptr<float>(), bias.const_data_ptr<float>(),
                        weights.mutable_data_ptr<float>(), ids.mutable_data_ptr<int64_t>(), rows,
                        c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {weights, ids};
}

Tensor project(const Tensor& x, const Tensor& packed, const Tensor& scales, const Tensor& ids, bool first) {
    require(x, at::kBFloat16, 2);
    require(packed, at::kByte, 3);
    require(scales, at::kByte, 3);
    require(ids, at::kLong, 2);
    const int n = first ? 4096 : 768;
    const int k = first ? 768 : 4096;
    TORCH_CHECK(ids.size(0) <= 256 && ids.size(1) == 10 &&
                x.size(0) == (first ? ids.size(0) : ids.numel()) && x.size(1) == k &&
                packed.sizes() == at::IntArrayRef({512, n, k / 2}) &&
                scales.sizes() == at::IntArrayRef({512, n, k / 32}) &&
                uintptr_t(x.const_data_ptr()) % 8 == 0 && uintptr_t(packed.const_data_ptr()) % 2 == 0,
                "invalid Nano expert extent or alignment");
    auto y = at::empty({ids.numel(), n}, x.options());
    // The grouped path amortizes scheduling over wide prefill only.
    Tensor queue;
    if (ids.size(0) >= 64)
        queue = at::zeros({1 + ids.numel() * strata::nano::job_words}, ids.options().dtype(at::kInt));
    strata::nano::project(x.const_data_ptr(), packed.const_data_ptr<uint8_t>(),
                          scales.const_data_ptr<uint8_t>(), ids.const_data_ptr<int64_t>(),
                          y.mutable_data_ptr(), ids.numel(), first,
                          queue.defined() ? queue.mutable_data_ptr<int>() : nullptr,
                          c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor activate(const Tensor& x) {
    require(x, at::kBFloat16, 2);
    TORCH_CHECK(x.numel() <= (1 << 28), "invalid Nano activation extent");
    auto y = at::empty(x.sizes(), x.options());
    strata::nano::activate(x.const_data_ptr(), y.mutable_data_ptr(), x.numel(), c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor combine(const Tensor& down, const Tensor& weights) {
    require(down, at::kBFloat16, 2);
    require(weights, at::kFloat, 2);
    TORCH_CHECK(weights.size(0) <= 256 && weights.size(1) == 10 &&
                down.size(0) == weights.numel() && down.size(1) == 768, "invalid Nano reduction extent");
    auto y = at::empty({weights.size(0), 768}, down.options());
    strata::nano::combine(down.const_data_ptr(), weights.const_data_ptr<float>(), y.mutable_data_ptr(),
                          weights.size(0), c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::tuple<Tensor, Tensor, Tensor> routed(const Tensor& x, const Tensor& logits, const Tensor& bias,
                                          const Tensor& w1, const Tensor& s1,
                                          const Tensor& w2, const Tensor& s2) {
    auto [weights, ids] = route(logits, bias);
    auto up = project(quantize(x), w1, s1, ids, true);
    auto down = project(quantize(activate(up)), w2, s2, ids, false);
    return {combine(down, weights), ids, weights};
}

Tensor window(const Tensor& raw, const Tensor& conv, const Tensor& g, const Tensor& beta,
              Tensor history, Tensor state, const Tensor& gate, const Tensor& weight,
              int count, std::optional<std::pair<Tensor, Tensor>> slots) {
    // Raw and gate are views into one projection. Padding must never advance state.
    auto matrix = [](const Tensor& t, int cols) {
        TORCH_CHECK(t.is_cuda() && t.get_device() == c10::cuda::current_device() &&
                    t.scalar_type() == at::kBFloat16 && t.dim() == 2 && t.size(1) == cols &&
                    t.stride(1) == 1 && t.stride(0) >= cols && t.stride(0) <= 18432,
                    "invalid Nano GDP input stride");
    };
    matrix(raw, 16896);
    matrix(gate, 1536);
    const auto rows = raw.size(0);
    require(conv, at::kBFloat16, 2);
    require(g, at::kFloat, 2);
    require(beta, at::kFloat, 2);
    require(history, at::kBFloat16, 2);
    require(state, at::kFloat, 3);
    require(weight, at::kBFloat16, 1);
    TORCH_CHECK(count > 0 && count <= rows && rows <= 256 && gate.size(0) == rows &&
                conv.sizes() == at::IntArrayRef({16896, 4}) && weight.numel() == 1536 &&
                g.sizes() == at::IntArrayRef({rows, 24}) && beta.sizes() == at::IntArrayRef({rows, 72}) &&
                history.sizes() == at::IntArrayRef({3, 16896}) &&
                state.sizes() == at::IntArrayRef({24, 64, 128}), "invalid Nano GDP extent");
    void* hs = nullptr;
    float* ss = nullptr;
    if (slots) {
        auto& [h, s] = *slots;
        require(h, at::kBFloat16, 3);
        require(s, at::kFloat, 4);
        TORCH_CHECK(count <= 4 && h.sizes() == at::IntArrayRef({4, 3, 16896}) &&
                    s.sizes() == at::IntArrayRef({4, 24, 64, 128}), "invalid Nano rollback slots");
        hs = h.mutable_data_ptr();
        ss = s.mutable_data_ptr<float>();
    }
    auto mixed = at::empty({count, 16896}, raw.options());
    auto out = at::zeros({rows, 1536}, gate.options());
    strata::nano::gdp(raw.const_data_ptr(), raw.stride(0), conv.const_data_ptr(),
                      g.const_data_ptr<float>(), beta.const_data_ptr<float>(), history.mutable_data_ptr(),
                      state.mutable_data_ptr<float>(), gate.const_data_ptr(), gate.stride(0),
                      weight.const_data_ptr(), mixed.mutable_data_ptr(), out.mutable_data_ptr(),
                      hs, ss, count, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void cache_rows(const Tensor& t, int width) {
    require(t, at::kByte, 2);
    TORCH_CHECK(t.size(0) <= 1048576 && t.size(1) == width && uintptr_t(t.const_data_ptr()) % 4 == 0,
                "invalid Nano cache layout");
}

std::tuple<Tensor, Tensor, Tensor> attention_parts(const Tensor& q, const Tensor& cache, const Tensor& ids) {
    require(q, at::kBFloat16, 3);
    require(ids, at::kInt, 2);
    const auto rows = q.size(0);
    const auto splits = ids.size(1) / 128;
    const bool packed = cache.scalar_type() == at::kByte;
    if (packed) cache_rows(cache, 528);
    else {
        require(cache, at::kBFloat16, 2);
        TORCH_CHECK(cache.size(0) <= 1048576 && cache.size(1) == 512 &&
                    uintptr_t(cache.const_data_ptr()) % 4 == 0, "invalid Nano draft cache");
    }
    TORCH_CHECK(rows <= 256 && q.size(1) == 16 && q.size(2) == 256 && uintptr_t(q.const_data_ptr()) % 4 == 0 &&
                ids.size(0) == rows && splits >= 1 && splits <= 16 && ids.size(1) == splits * 128,
                "invalid Nano sparse attention extent");
    auto parts = at::empty({rows, splits, 16, 256}, q.options().dtype(at::kFloat));
    auto lse = at::empty({rows, splits, 16}, parts.options());
    auto y = at::empty(q.sizes(), q.options());
    strata::nano::attend(q.const_data_ptr(), cache.const_data_ptr(), ids.const_data_ptr<int>(),
                          parts.mutable_data_ptr<float>(), lse.mutable_data_ptr<float>(), y.mutable_data_ptr(),
                          rows, splits, cache.size(0), packed, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, parts, lse};
}

Tensor attend(const Tensor& q, const Tensor& cache, const Tensor& ids) {
    return std::get<0>(attention_parts(q, cache, ids));
}

void write_index(const Tensor& x, const Tensor& weight, const Tensor& bias, Tensor dst) {
    require(x, at::kBFloat16, 2);
    require(weight, at::kBFloat16, 1);
    require(bias, at::kBFloat16, 1);
    cache_rows(dst, 132);
    TORCH_CHECK(x.size(1) == 128 && x.size(0) == dst.size(0) && weight.numel() == 128 && bias.numel() == 128,
                "invalid Nano index key extent");
    strata::nano::pack_cache(x.const_data_ptr(), weight.const_data_ptr(), bias.const_data_ptr(),
                             dst.mutable_data_ptr<uint8_t>(), x.size(0), c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void write_kv(const Tensor& x, Tensor dst) {
    require(x, at::kBFloat16, 2);
    cache_rows(dst, 528);
    TORCH_CHECK(x.size(1) == 512 && x.size(0) == dst.size(0), "invalid Nano KV extent");
    strata::nano::pack_cache(x.const_data_ptr(), nullptr, nullptr, dst.mutable_data_ptr<uint8_t>(),
                             x.size(0), c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

Tensor unpack_index(const Tensor& x) {
    cache_rows(x, 132);
    auto y = at::empty({x.size(0), 128}, x.options().dtype(at::kFloat));
    strata::nano::unpack_index(x.const_data_ptr<uint8_t>(), y.mutable_data_ptr<float>(),
                               x.size(0), c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor select_prefix(const Tensor& scores) {
    require(scores, at::kFloat, 2);
    const auto rows = scores.size(0), cols = scores.size(1);
    TORCH_CHECK(rows <= 256 && cols > 2048 && cols <= 1048576, "invalid Nano score extent");
    const auto bytes = static_cast<int64_t>(strata::nano::selection_bytes(rows, cols));
    auto scratch = at::empty({bytes}, scores.options().dtype(at::kByte));
    auto result = at::empty({rows, 2048}, scores.options().dtype(at::kInt));
    C10_CUDA_CHECK(strata::nano::select_prefix(scores.const_data_ptr<float>(), result.mutable_data_ptr<int>(),
                                               scratch.mutable_data_ptr(), rows, cols,
                                               c10::cuda::getCurrentCUDAStream()));
    return result;
}

bool broadcast_streams(const Tensor& s) {
    const bool broadcast = s.dim() == 3 && s.stride(1) == 0;
    TORCH_CHECK(s.is_cuda() && s.get_device() == c10::cuda::current_device() &&
                s.scalar_type() == at::kBFloat16 && s.dim() == 3 && s.size(0) > 0 &&
                s.size(0) <= 256 && s.size(1) == 3 && s.size(2) == 3072 &&
                (s.is_contiguous() || (broadcast && (s.size(0) == 1 || s.stride(0) == 3072) &&
                                       s.stride(2) == 1)) &&
                uintptr_t(s.const_data_ptr()) % 16 == 0, "invalid Nano residual streams");
    return broadcast;
}

Tensor wide_read(const Tensor& s, const Tensor& logits, const Tensor& weight) {
    const bool broadcast = broadcast_streams(s);
    require(logits, at::kFloat, 1);
    require(weight, at::kBFloat16, 1);
    TORCH_CHECK(logits.numel() == 3 && weight.numel() == 3072 &&
                uintptr_t(weight.const_data_ptr()) % 16 == 0, "invalid Nano reader");
    auto y = at::empty({s.size(0), 3072}, s.options());
    strata::nano::read_streams(s.const_data_ptr(), logits.const_data_ptr<float>(), weight.const_data_ptr(),
                               y.mutable_data_ptr(), s.size(0), broadcast, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

Tensor wide_write(const Tensor& s, const Tensor& update, const Tensor& write, const Tensor& retention) {
    const bool broadcast = broadcast_streams(s);
    const bool wide = update.scalar_type() == at::kFloat;
    require(update, wide ? at::kFloat : at::kBFloat16, 2);
    require(write, at::kFloat, 1);
    require(retention, at::kFloat, 1);
    TORCH_CHECK(update.size(0) == s.size(0) && update.size(1) == 3072 && write.numel() == 3 &&
                retention.numel() == 3 && uintptr_t(update.const_data_ptr()) % (wide ? 8 : 4) == 0,
                "invalid Nano writer");
    auto y = at::empty(s.sizes(), s.options());
    strata::nano::write_streams(s.const_data_ptr(), update.const_data_ptr(), write.const_data_ptr<float>(),
                                retention.const_data_ptr<float>(), y.mutable_data_ptr(), s.size(0),
                                broadcast, wide, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
} // namespace

void bind_nano_ops(pybind11::module_& module) {
    module.def("select_prefix", &select_prefix);
    module.def("wide_read", &wide_read);
    module.def("wide_write", &wide_write);
    module.def("write_index", &write_index);
    module.def("write_kv", &write_kv);
    module.def("unpack_index", &unpack_index);
    module.def("attend", &attend);
    module.def("attention_parts", &attention_parts);
    module.def("window", &window);
    module.def("quantize", &quantize);
    module.def("activate", &activate);
    module.def("combine", &combine);
    module.def("routed", &routed);
    module.def("route", &route);
    module.def("project", &project);
}
