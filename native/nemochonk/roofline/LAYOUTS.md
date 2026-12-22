# More layouts for NemoChonk text decoding

The [expanded-key experiment](EXPANDED.md) left a minimum **sampled** 15.86 GiB free during a paired 400K test. With the existing 8 GiB reserve, the observed margin was 7.86 GiB. That is enough to prototype additional matrix copies one family at a time. It cannot cover another 47.92 GB copy of the target experts. Single-stream testing excludes other users and concurrent live snapshots.

## Which weights still have room?

The [existing inventory](WEIGHTS.md) covers the full target. The [additional scan](../qualify_extra_weights.py) inspected the remaining dense text projections on the pinned release, including the draft. All byte figures below are MiB of **matrix payload**. They include the lookup codes, start bytes and tables or the indicated scale storage. Packing a second copy uses extra VRAM while the original stays available. Less data to read in a kernel does not imply a smaller resident model.

| Matrix family | Count | Current | Lookup | FP8 codes with one-byte scales |
|---|---:|---:|---:|---:|
| Target recurrent outputs | 32 | 288.00 | 221.20 | — |
| Target projections into the experts | 28 | 126.00 | 96.47 | — |
| Target projections out of the experts | 28 | 126.00 | 96.47 | — |
| Target routers | 28 | 168.00 | 64.31 | — |
| Target recurrent decay and beta | 64 | 18.00 | 13.78 | — |
| Target index keys and mixing weights | 16 | 6.19 | 4.74 | — |
| Target small scaled matrices | 24 | 48.00 | 36.75 | 24.75 |
| Draft input | 1 | 36.00 | 27.56 | 18.56 |
| Draft scaled matrices | 7 | 102.00 | 82.78 | 52.59 |
| Draft expert projections | 2 | 9.00 | 6.89 | — |
| Draft router | 1 | 6.00 | 2.30 | — |
| Draft index keys and mixing weights | 2 | 0.77 | 0.59 | — |

[Aggregate inventory](survey313.json). For BF16 lookup, a 128-word group needs a shared range of 12 exponents and space for at most four other exponents. The scan keeps any unsupported strip of up to 1,024 output rows dense. One recurrent output strip and three draft strips needed that fallback. Each eligible strip matched every original BF16 bit after decoding. The optimized scanner used offending groups to rule out impossible ranges. Its aggregate counts matched the slower exhaustive range scan.

For scaled matrices, the reference is the BF16 weight produced by the current scaled FP8 loader. The alternate storage retains the existing code and each exact power-of-two scale. It applies only where a matching scale tensor exists. The 28 target routers begin as BF16 weights and use FP32 for computation. Their original BF16 values alone take 84 MiB. Restoring weight bits is insufficient to establish the same routing because the matrix product must also round identically.

## Other groups

- The largest recurring reads already have [packed BF16 lookup for recurrent inputs and output scores](LOOKUP.md). The existing [scale experiments](SCALES.md) favor selective changes over uniformly smaller scales.
- Routed experts use packed MXFP4. The target holds 47.92 GB across all experts, with 0.936 GB of selected payload for one token at ten experts per block. Wider verification windows can select more unique experts. A future layout experiment should measure expert reuse before allocating a cache for a subset.
- A lookup of one input embedding row reads 6 KiB. Compacting the entire embedding table could reduce capacity pressure, with little direct impact on single-token bandwidth. Image encoding, prefill-only tensors, small norms, convolution history and state have different access patterns. This screen concerns text generation.

## What changed on the GPU?

The [projection screen](../qualify_extra_projection.py) used the trained weights, four rows of synthetic BF16 activations per matrix and ten input draws. Times are microseconds per projection on the same RTX PRO 6000 Blackwell. They are medians of eight batches of 24 CUDA graph replays after two warmup batches. Graph order rotates each batch. Each family tests lookup tiles of 16 columns with one warp, 32 with two or four warps and 64 with four warps. The fastest lookup tile was 32 columns with four warps in every family. Selecting the best observed tile favors lookup.

| Target family | Eligible matrices timed | Native µs | Best lookup µs | Changed output values / tested |
|---|---:|---:|---:|---:|
| Recurrent output | 31 | 8.260 | 13.298 | 1,437 / 3,809,280 |
| Into experts | 28 | 3.316 | 18.719 | 678 / 860,160 |
| Out of experts | 28 | 2.790 | 5.475 | 653 / 3,440,640 |
| Router | 28 | 21.571 | 18.646 | 564,283 / 573,440 |

[All tile results](proj314.json). The screen omits an entire recurrent matrix if any strip requires fallback. All eligible decoded weights passed bit comparisons. Every lookup tile produced the same count of output mismatches for each family. The router outputs are FP32 and the other outputs are BF16. None of these kernels qualifies for Exact.

### Did the router choose different experts?

A separate dense multiplication with BF16 inputs and FP32 output took **2.558 µs** per router, down from 21.571 µs with the FP32 path. This changes 460,127 of 573,440 router scores in the projection screen. The [follow-up](../qualify_router_choices.py) then ran both score vectors through the same native selection function with the release biases. It used 256 new synthetic rows per router across the 28 target routers.

| Mutually exclusive outcome | Rows |
|---|---:|
| Different set of ten experts | 0 |
| Same set with a different order | 0 |
| Identical order with different mixture weights | 4,953 |
| Identical indices and bitwise identical mixture weights | 2,215 |

[Raw routing counts](router318.json). The expert order matched on all 7,168 rows. The mixture weights changed on 69.1% of them. A real activation near a selection boundary could change the chosen experts as well. This is a candidate for a separate Fast trial with end-to-end agreement checks. The isolated ratio measures one projection, excluding routing and expert execution.

### Which change should go into the next Exact trial?

[Full-model measurements of all four draft projections](DRAFT-FP8.md) are available, including a separate attention and FFN comparison.

Start with the four large draft projections. The [draft screen](../qualify_draft_storage.py) measured the query and output projections plus both shared expert matrices. The table reports microseconds **per set of four**. The rotating case uses four independent allocations of the same trained values to put pressure on the cache. Neither case measures the full decoder.

| Storage | MiB per set | Repeated set µs | Rotating sets µs |
|---|---:|---:|---:|
| Dense BF16 | 96 | 26.652 | 70.953 |
| FP8 with FP32 scales | 54 | 29.432 | 45.539 |
| FP8 with one-byte scale exponents | 49.5 | 32.520 | 49.867 |

[Draft measurements](draft316.json). Timings use nine batches of 24 graph replays after three warmups. Each alternative matched all 688,128 BF16 output values for one set and all 2,752,512 for four sets across twelve draws. Reconstructing from FP8 with FP32 scales took 35.8% less time in the rotating test and 10.4% more in the repeated test. Retaining both the dense and packed copies would cost an extra 54 MiB. Test the packed path inside the real draft graph with target layers interleaved before deciding which layout to use. A full run still needs score, token and restore agreement checks.

## Reproduce

Use the [pinned CUDA environment](QUALIFICATION.md) with the original checkpoint, native extension, isolated scratch paths, a fresh output directory and an exclusive GPU for the last three tests. The first command is CPU only. The last command imports a temporary module using the existing scale experiment patch.

```bash
set -euo pipefail
CUDA_VISIBLE_DEVICES="" python -B qualify_extra_weights.py "$MODEL" "$OUT/inventory.json"
python -Bu qualify_extra_projection.py "$MODEL" "$OUT/projections.json"
python -Bu qualify_router_choices.py "$MODEL" "$OUT/router.json"
patch -o "$OUT/scale8.py" reconstruction.py <roofline/experiments/scale8.patch
PYTHONPATH="$OUT:${PYTHONPATH:-}" python -Bu qualify_draft_storage.py "$MODEL" "$OUT/draft.json"
```
