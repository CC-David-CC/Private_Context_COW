// Exact causal top-2048 in descending score order, with earlier positions first.
#include "strata_ops.hpp"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace strata::nano {
namespace {
using Key = unsigned long long;
constexpr int k = 2048;
constexpr int mask = (1 << 20) - 1;
constexpr int tile = 4096;
constexpr int threads = 256;
using Scan = cub::BlockScan<int, threads>;

struct State {
    unsigned prefix;
    int remaining, size;
    int hist[256];
};

__device__ unsigned sortable(float v) {
    // Treat both zeros as equal. Descending torch sort puts NaNs first.
    if (isnan(v)) return 0xffffffffu;
    unsigned raw = __float_as_uint(v == 0.f ? 0.f : v);
    return raw ^ ((raw >> 31) ? 0xffffffffu : 0x80000000u);
}

// Refine the score of the kth item one byte at a time. The last pass saves
// per-tile counts so that ties at that score can be resolved in input order.
template<int Shift>
__global__ void count(const float* scores, State* states, int cols, int* ties) {
    const int row = blockIdx.y, t = threadIdx.x;
    const int length = cols - gridDim.y + row + 1;
    State* s = states + row;
    __shared__ int bins[256];
    bins[t] = 0;
    __syncthreads();
    const unsigned prefix = s->prefix;
    const int begin = blockIdx.x * tile;
    const int end = min(begin + tile, length);
    for (int i = begin + t; i < end; i += threads) {
        const unsigned code = sortable(scores[row * cols + i]);
        if ((code & (0xffffff00u << Shift)) == prefix)
            atomicAdd(bins + ((code >> Shift) & 255), 1);
    }
    __syncthreads();
    if (bins[t]) atomicAdd(s->hist + t, bins[t]);
    if constexpr (Shift == 0) ties[(row * gridDim.x + blockIdx.x) * 256 + t] = bins[t];
}

template<int Shift>
__global__ void choose(State* states) {
    __shared__ Scan::TempStorage tmp;
    const int i = 255 - threadIdx.x;
    State* s = states + blockIdx.x;
    const int n = s->hist[i], target = Shift == 24 ? k : s->remaining;
    int offset;
    Scan(tmp).ExclusiveSum(n, offset);
    s->hist[i] = 0;
    __syncthreads();
    if (offset < target && target <= offset + n) {
        s->prefix |= unsigned(i) << Shift;
        s->remaining = target - offset;
    }
}

// At most 256 tiles for a million-position prefix.
__global__ void offsets(const State* states, int* ties, int tiles) {
    __shared__ Scan::TempStorage tmp;
    const int t = threadIdx.x;
    const int base = (blockIdx.x * tiles + t) * 256;
    const int pos = states[blockIdx.x].prefix & 255;
    const int n = t < tiles ? ties[base + pos] : 0;
    int before;
    Scan(tmp).ExclusiveSum(n, before);
    if (t < tiles) ties[base] = before;
}

__global__ void gather(const float* scores, State* states, int cols, const int* ties, Key* keys) {
    const int row = blockIdx.y, t = threadIdx.x;
    const int length = cols - gridDim.y + row + 1;
    if (length <= k) return;
    State* s = states + row;
    const unsigned threshold = s->prefix;
    int remaining = s->remaining - ties[(row * gridDim.x + blockIdx.x) * 256];
    __shared__ Scan::TempStorage tmp;
    const int begin = blockIdx.x * tile;
    const int end = min(begin + tile, length);
    for (int base = begin; base < end; base += threads) {
        const int i = base + t;
        const unsigned code = i < end ? sortable(scores[row * cols + i]) : 0;
        int prior, total;
        Scan(tmp).ExclusiveSum(int(code == threshold), prior, total);
        if (i < end && (code > threshold || (code == threshold && prior < remaining))) {
            // Arrival order is immaterial. The final sort uses a unique key.
            const int dest = atomicAdd(&s->size, 1);
            keys[row * k + dest] = (Key(code) << 20) | (mask - i);
        }
        remaining -= total;
        __syncthreads();
    }
}

__global__ void finish(const Key* keys, int* out, int cols) {
    using Sort = cub::BlockRadixSort<Key, threads, k / threads>;
    __shared__ Sort::TempStorage tmp;
    const int length = cols - gridDim.x + blockIdx.x + 1;
    const int start = blockIdx.x * k + threadIdx.x;
    if (length <= k) {
        for (int j = threadIdx.x; j < k; j += threads)
            out[blockIdx.x * k + j] = j < length ? j : -1;
        return;
    }
    Key data[k / threads];
    #pragma unroll
    for (int i = 0; i < k / threads; ++i) data[i] = keys[start + i * threads];
    Sort(tmp).SortDescendingBlockedToStriped(data, 0, 52);
    #pragma unroll
    for (int i = 0; i < k / threads; ++i) out[start + i * threads] = mask - (data[i] & mask);
}
} // namespace

size_t selection_bytes(int rows, int cols) {
    const int tiles = (cols + tile - 1) / tile;
    return rows * (k * sizeof(Key) + sizeof(State) + tiles * 256 * sizeof(int));
}

cudaError_t select_prefix(const float* rank, int* out, void* tmp, int rows, int cols, cudaStream_t stream) {
    const int tiles = (cols + tile - 1) / tile;
    auto* keys = static_cast<Key*>(tmp);
    auto* states = reinterpret_cast<State*>(keys + rows * k);
    auto* ties = reinterpret_cast<int*>(states + rows);
    const auto err = cudaMemsetAsync(states, 0, sizeof(State) * rows, stream);
    if (err != cudaSuccess) return err;
    const dim3 grid(tiles, rows);
    count<24><<<grid, threads, 0, stream>>>(rank, states, cols, ties);
    choose<24><<<rows, threads, 0, stream>>>(states);
    count<16><<<grid, threads, 0, stream>>>(rank, states, cols, ties);
    choose<16><<<rows, threads, 0, stream>>>(states);
    count<8><<<grid, threads, 0, stream>>>(rank, states, cols, ties);
    choose<8><<<rows, threads, 0, stream>>>(states);
    count<0><<<grid, threads, 0, stream>>>(rank, states, cols, ties);
    choose<0><<<rows, threads, 0, stream>>>(states);
    offsets<<<rows, threads, 0, stream>>>(states, ties, tiles);
    gather<<<grid, threads, 0, stream>>>(rank, states, cols, ties, keys);
    finish<<<rows, threads, 0, stream>>>(keys, out, cols);
    return cudaGetLastError();
}
} // namespace strata::nano

namespace strata::nano {
namespace {
// Preserve the four rounded products and left-to-right sum of the FP32
// reference. Each block reads adjacent positions from the same query.
__global__ void reduce_heads(const float* dots, const float* weights, float* rank, int length) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= length) return;
    const int row = blockIdx.y;
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int head = row * 4 + i;
        const float dot = dots[head * length + col];
        const float value = dot < 0.f ? 0.f : dot;
        sum = __fadd_rn(sum, __fmul_rn(value, weights[head]));
    }
    rank[row * length + col] = sum;
}
} // namespace

void reduce_index(const float* dots, const float* weights, float* rank, int rows, int length,
                  cudaStream_t stream) {
    reduce_heads<<<dim3((length + 255) / 256, rows), 256, 0, stream>>>(dots, weights, rank, length);
}
} // namespace strata::nano
