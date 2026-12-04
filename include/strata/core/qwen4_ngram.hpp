#pragma once

#include "strata/core/qwen4_model.hpp"

namespace strata::core {

/// Stage one lexical embedding in the caller's session on its ordered stream.
/// The preceding tokens are oldest first. A negative predecessor denotes an
/// empty slot. File-backed reads finish using the host buffer before returning.
void qwen4_ngram_embedding(const Qwen4Model& model, int32_t token, const int32_t* previous,
                           float* device_output, void* stream);

} // namespace strata::core
