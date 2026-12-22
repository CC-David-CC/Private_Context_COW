// Allocate outputs with torch's graph-aware allocator and launch on the active stream.
#include <algorithm>
#include <torch/csrc/utils/pybind.h>
#include <ATen/ops/empty.h>
#include <ATen/cuda/CUDAContextLight.h>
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

// X and W are row-major. Compute the transposed result in cuBLAS storage.
// Keep partial sums in FP32, including algorithms that split the inner axis.
Tensor multiply(const Tensor& x, const Tensor& weight, bool logits, cublasHandle_t handle) {
    const bool fp32 = x.scalar_type() == at::kFloat;
    const auto type = fp32 ? at::kFloat : at::kBFloat16;
    require(x, type, 2);
    require(weight, type, 2);
    const auto m = x.size(0), k = x.size(1), n = weight.size(0);
    TORCH_CHECK(m <= 256 && k <= 12288 && weight.size(1) == k && n <= 262144,
                "invalid Nano dense projection extent");
    const auto dtype = fp32 ? CUDA_R_32F : CUDA_R_16BF;
    auto result = at::empty({m, n}, x.options().dtype(logits ? at::kFloat : type));
    cublasMath_t prior;
    TORCH_CHECK(cublasGetMathMode(handle, &prior) == CUBLAS_STATUS_SUCCESS, "Nano cuBLAS math mode");
    const auto math = fp32 ? CUBLAS_DEFAULT_MATH : CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION;
    if (prior != math)
        TORCH_CHECK(cublasSetMathMode(handle, math) == CUBLAS_STATUS_SUCCESS, "Nano FP32 reduction mode");
    const float alpha = 1.f, beta = 0.f;
    const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k,
                                     &alpha, weight.const_data_ptr(), dtype, k,
                                     x.const_data_ptr(), dtype, k,
                                     &beta, result.mutable_data_ptr(), logits ? CUDA_R_32F : dtype, n,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (prior != math)
        TORCH_CHECK(cublasSetMathMode(handle, prior) == CUBLAS_STATUS_SUCCESS, "Nano restore math mode");
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "Nano dense GEMM failed: ", int(status));
    return result;
}

Tensor dense(const Tensor& x, const Tensor& weight, bool logits) {
    return multiply(x, weight, logits, at::cuda::getCurrentCUDABlasHandle());
}

// A captured split-K reduction retains the workspace address through replay.
// A handle from the framework may release that workspace before the graph dies.
// Each exclusive Nano owner serializes its graph replays, so all its shapes
// can share one allocation. Keep eager work on the original framework handle.
class GraphDense {
    Tensor scratch;
    cublasHandle_t handle = nullptr;
public:
    GraphDense() {
        const auto bytes = at::cuda::getChosenWorkspaceSize();
        scratch = at::empty({static_cast<int64_t>(bytes)},
                            at::TensorOptions().device(at::kCUDA).dtype(at::kByte));
        TORCH_CHECK(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "Nano graph cuBLAS handle");
    }
    GraphDense(const GraphDense&) = delete;
    GraphDense& operator=(const GraphDense&) = delete;
    ~GraphDense() { if (handle) cublasDestroy(handle); }

    Tensor project(const Tensor& x, const Tensor& weight, bool logits) {
        auto stream = c10::cuda::getCurrentCUDAStream();
        cudaStreamCaptureStatus status;
        C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status == cudaStreamCaptureStatusNone) return dense(x, weight, logits);
        TORCH_CHECK(status == cudaStreamCaptureStatusActive &&
                    scratch.get_device() == c10::cuda::current_device(), "invalid Nano capture");
        // Changing streams resets the handle's workspace, so bind in this order.
        TORCH_CHECK(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS &&
                    cublasSetWorkspace(handle, scratch.mutable_data_ptr(), scratch.nbytes()) ==
                        CUBLAS_STATUS_SUCCESS, "Nano graph cuBLAS workspace");
        return multiply(x, weight, logits, handle);
    }
};

int blas_version() {
    int version = 0;
    TORCH_CHECK(cublasGetVersion(at::cuda::getCurrentCUDABlasHandle(), &version) == CUBLAS_STATUS_SUCCESS,
                "Nano could not identify cuBLAS");
    return version;
}

Tensor round_query(const Tensor& raw) {
    require(raw, at::kBFloat16, 2);
    TORCH_CHECK(raw.size(0) <= 256 && raw.size(1) == 512, "invalid Nano query extent");
    auto y = at::empty({raw.size(0), 4, 128}, raw.options().dtype(at::kFloat));
    strata::nano::round_query(raw.const_data_ptr(), y.mutable_data_ptr<float>(), raw.size(0) * 4,
                              c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// Prefix lengths grow on each step. Round workspace capacity up to a power
// of two while preserving the exact live matrix dimensions passed to cuBLAS.
int score_capacity(int length) {
    int capacity = 4096;
    while (capacity < length) capacity *= 2;
    return capacity;
}

Tensor rank_index(const Tensor& query, const Tensor& weights, const Tensor& packed, int active,
                  bool return_scores) {
    require(query, at::kFloat, 3);
    require(weights, at::kFloat, 2);
    cache_rows(packed, 132);
    const int length = packed.size(0);
    TORCH_CHECK(query.size(0) <= 256 && query.size(1) == 4 && query.size(2) == 128 &&
                weights.size(0) == query.size(0) && weights.size(1) == 4 &&
                length > 2048 && active > 0 && active <= query.size(0) &&
                (active == query.size(0) || query.size(0) == 4), "invalid Nano index scoring extent");
    const int rows = query.size(0);
    const int capacity = score_capacity(length);
    // A window crossing 2048 uses the original single GEMM shape.
    const int limit = length <= 8192 ? 128 : length <= 65536 ? 64 : length <= 196608 ? 32 : 16;
    const int tile = length - active < 2048 ? rows : std::min(rows, limit);
    TORCH_CHECK(!return_scores || rows <= tile, "invalid Nano score diagnostic extent");
    auto keys = at::empty({capacity, 128}, query.options());
    auto dots = at::empty({tile * 4, capacity}, query.options());
    auto rank = at::empty({tile, capacity}, query.options());
    auto result = at::empty({active, 2048}, query.options().dtype(at::kInt));
    auto bytes = static_cast<int64_t>(strata::nano::selection_bytes(tile, capacity));
    auto scratch = at::empty({bytes}, query.options().dtype(at::kByte));
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto handle = at::cuda::getCurrentCUDABlasHandle();
    strata::nano::unpack_index(packed.const_data_ptr<uint8_t>(), keys.mutable_data_ptr<float>(), length, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const float one = 1.f, zero = 0.f;
    for (int start = 0; start < rows; start += tile) {
        const int count = std::min(tile, rows - start);
        const int cols = length - rows + start + count;
        // Row-major Q @ K.T is column-major K.T @ Q. Never enable TF32.
        const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, cols, count * 4, 128,
                                        &one, keys.const_data_ptr(), CUDA_R_32F, 128,
                                        query.const_data_ptr<float>() + start * 512, CUDA_R_32F, 128,
                                        &zero, dots.mutable_data_ptr(), CUDA_R_32F, cols,
                                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "Nano FP32 index GEMM failed: ", int(status));
        strata::nano::reduce_index(dots.const_data_ptr<float>(), weights.const_data_ptr<float>() + start * 4,
                                   rank.mutable_data_ptr<float>(), count, cols, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (return_scores) return rank.view({-1}).narrow(0, 0, rows * cols).view({rows, cols});
        C10_CUDA_CHECK(strata::nano::select_prefix(rank.const_data_ptr<float>(),
                       result.mutable_data_ptr<int>() + start * 2048, scratch.mutable_data_ptr(),
                       std::min(count, active - start), cols, stream));
    }
    return result;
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
    pybind11::class_<GraphDense>(module, "GraphDense")
        .def(pybind11::init<>())
        .def("__call__", &GraphDense::project);
    module.def("dense", &dense);
    module.def("blas_version", &blas_version);
    module.def("round_query", &round_query);
    module.def("rank_index", &rank_index);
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
