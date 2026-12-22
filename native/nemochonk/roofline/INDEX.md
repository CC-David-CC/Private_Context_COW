# Saving expanded keys for sparse attention

The [long-context graphs](LONG.md) leave sparse attention unchanged. After 2,048 positions each layer ranks earlier positions to choose up to 2,048 keys. The original native scorer expands every packed row before computing the ranking. This [synthetic experiment](../qualify_index_reuse.py) measures the cost of keeping expanded FP32 keys and refreshing only the last one to four rows. No model weights are needed.

**[Full-model follow-up](EXPANDED.md)** measured 6.66% faster assisted generation near 400K, a smaller gain at 262K and a slight regression at 131K.

## Time per layer

One RTX PRO 6000 Blackwell, microseconds per replay, lower is faster. Both variants include ranking and causal selection. The change column measures time relative to the original scorer. Each query batch has four physical rows and one to four live positions. [Raw samples for every width](index305.json) include the middle two widths.

| Prefix tokens | Original, one | Cached, one | Change | Original, four | Cached, four | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 2,049 | 32.88 | 36.97 | +12.4% | 32.80 | 35.09 | +7.0% |
| 4,096 | 41.11 | 44.33 | +7.8% | 40.98 | 45.07 | +10.0% |
| 32,768 | 53.43 | 53.38 | -0.1% | 53.28 | 55.31 | +3.8% |
| 131,072 | 86.76 | 82.69 | -4.7% | 88.11 | 82.58 | -6.3% |
| 262,144 | 217.98 | 149.71 | -31.3% | 217.84 | 149.95 | -31.2% |
| 399,968 | 353.97 | 201.26 | -43.1% | 354.61 | 201.19 | -43.3% |
| 400,000 | 354.38 | 201.36 | -43.2% | 354.17 | 201.39 | -43.1% |

At 400,000 positions the alternative took about **43% less time** for this operation. At 262,144 the saving was about 31%. The alternative lost time at 2,049 and 4,096 positions. At 32,768 the result depended on window width. These data favor evaluating a length threshold before using extra memory for a persistent copy.

## What the result covers

The control calls the existing native ranker. The alternative uses the existing Torch FP32 scoring expression, native selection and one small unpack and copy on each replay. This compares both implementations as a whole. The isolated timing includes differences in score kernels and scratch management. It excludes the first expansion and any rebuild. Repeatedly reading the same matrix can favor the GPU cache. Full model throughput is measured separately.

The original 132-byte index rows stay in place. Each extra copy uses 128 FP32 values per row. At 400,000 positions that is 204,800,000 additional bytes per layer, or **1.72 GiB** for eight target layers and one draft layer, before allocators and temporary buffers.

## Correctness and invalidation

All 28 prefix and width combinations compare score bits and selected positions before and after a tail change. Each test also deliberately replaces 128 earlier packed rows without updating the expanded copy. This makes the scores stale in every case. Rebuilding the copy restores agreement. A matching length by itself cannot establish that the cache is valid.

A runtime implementation must bind each copy to its owner and prefix, discard tentative rows after rollback, and invalidate or rebuild after reset, replacement, restore or a change of session. See the linked follow-up for paired generation and state comparisons. This probe leaves all runtime profiles unchanged.

## Reproduce

Use the same isolated CUDA environment, native extension and GPU as [qualification](QUALIFICATION.md). Choose a fresh output file. The test seeds the synthetic tensors with 304. It alternates the order of the two CUDA graphs, discards two warmups and reports the median of eight timed batches of 16 replays per implementation.

```bash
python -Bu qualify_index_reuse.py "$OUT/index.json"
```
