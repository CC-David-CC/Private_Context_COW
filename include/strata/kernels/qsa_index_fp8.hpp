#pragma once

#include <cstdint>

namespace strata::kernels {

// Qwen4's indexer uses unscaled E4M3 for four query heads and its pooled
// keys. The open four-cell group retains three raw BF16-rounded rows.
struct QsaFp8Indexer {
    float* tail;
    uint8_t* pooled;
    int32_t* block_position;
    const float* cos_tab;
    const float* sin_tab;
};

bool qsa_fp8_index_supported();

void qsa_fp8_index_append(const QsaFp8Indexer& cache, const float* raw, const float* norm,
                          const int32_t* step, float epsilon, void* stream);

// The caller already knows the number of completed groups for this direct
// sequence. The top-k reader also expects a forced score for the open group.
void qsa_fp8_index_score(const uint8_t* pooled, const float* query, uint8_t* query_codes,
                         int completed, bool incomplete, float* scores, void* stream);

} // namespace strata::kernels
