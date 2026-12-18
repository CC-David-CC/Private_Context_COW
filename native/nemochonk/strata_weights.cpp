// In-process bridge. Each exported DLPack view owns a share of the Strata
// allocation, including views that survive the Python release context.
#include <pybind11/pybind11.h>
#include "strata/core/checkpoint_weights.hpp"

#include <ATen/dlpack.h>
#include <pybind11/stl.h>

#include <limits>
#include <sstream>

namespace py = pybind11;
using strata::core::CheckpointWeights;

namespace {
struct View {
    DLManagedTensor tensor{};
    std::shared_ptr<CheckpointWeights> owner;
    int64_t bytes = 0;
};

struct Weights {
    int device;
    std::shared_ptr<CheckpointWeights> weights;

    Weights(const std::string& directory, const std::string& plan, int ordinal) : device(ordinal) {
        std::istringstream input(plan);
        py::gil_scoped_release unlock;
        const auto info = strata::core::device_info(device);
        if (info.cc_major != 12 || info.cc_minor != 0) throw std::runtime_error("Nano requires SM120");
        weights = std::make_shared<CheckpointWeights>(
            CheckpointWeights::NanoRanges{}, directory, input, device, 8ull << 30, true);
    }

    py::capsule view(const std::vector<std::string>& names) const {
        if (names.empty()) throw std::invalid_argument("empty weight view");
        const auto& first = weights->tensors().at(names.front());
        const auto* base = static_cast<const char*>(first.device_data);
        auto v = std::make_unique<View>();
        v->owner = weights;
        for (const auto& name : names) {
            const auto& t = weights->tensors().at(name);
            if (t.device_data != base + v->bytes || t.dtype != first.dtype || t.shape != first.shape ||
                t.bytes > uint64_t(std::numeric_limits<int64_t>::max() - v->bytes))
                throw std::invalid_argument("noncontiguous or incompatible Nano group at " + name);
            v->bytes += static_cast<int64_t>(t.bytes);
        }
        auto& dl = v->tensor;
        dl.dl_tensor = {const_cast<char*>(base), {kDLCUDA, device}, 1, {kDLUInt, 8, 1}, &v->bytes, nullptr, 0};
        dl.manager_ctx = v.get();
        dl.deleter = [](DLManagedTensor* t) { delete static_cast<View*>(t->manager_ctx); };
        py::capsule result(&dl, "dltensor", [](PyObject* capsule) {
            if (PyCapsule_IsValid(capsule, "dltensor")) {
                auto* t = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
                t->deleter(t);
            }
        });
        v.release();
        return result;
    }
};
} // namespace

void bind_nano_ops(py::module_&);

PYBIND11_MODULE(_nano_strata, module) {
    bind_nano_ops(module);
    py::class_<Weights>(module, "Weights")
        .def(py::init<const std::string&, const std::string&, int>())
        .def("view", &Weights::view)
        .def_property_readonly("arena_bytes", [](const Weights& w) { return w.weights->device_bytes(); });
}
