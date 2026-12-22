# NemoChonk decode study on RTX PRO 6000 Blackwell

[Native 800K and 1M capacity, retrieval and restore](CAPACITY.md)

[Confidence-guided draft windows and paired timings](DEVICE.md) · [Integrated math profiles, speed and top-token agreement](MATH.md) · [How to qualify a worker](QUALIFICATION.md)

December 21, 2026. Single greedy sequence, SM120, [reconstruction beta](../README.md#optional-nano-reconstruction-beta), cached accepted tokens and 400,000 token capacity. Tested against PCC 994fb471c8873f59a78231a32f5fbe5557a71994 in isolated processes. The experiments changed the runtime in memory. No server changes.

## How much should the draft predict?

Decode speed in tokens per second on the first panel. Pool tokens and synchronized wall seconds across two passes per condition. Rotate the starting condition by prompt and reverse the order on the second pass. Exclude loading, graph capture, warmup and prefill. Ordinary target decoding ran once per prompt and pooled 106.75 tokens/s. Six prompts with a 192-token limit are a short screen. The longest prefix used 3,612 tokens.

| Task | One | Two | Three | Adaptive |
|---|---:|---:|---:|---:|
| Sailing explanation | 140.0 | 149.0 | 145.6 | 142.1 |
| Python queue | 137.7 | 133.8 | 128.5 | 133.3 |
| Squares in JSON | 164.3 | 186.4 | 202.0 | 220.4 |
| French story | 130.4 | 124.3 | 116.2 | 133.5 |
| Sequence continuation | 156.7 | 173.8 | 183.4 | 185.2 |
| Long pattern | 129.5 | 132.0 | 128.4 | 134.1 |
| Pooled | 141.97 | 146.63 | 144.76 | **152.21** |

Adaptive starts with two proposals. Increase by one after accepting the entire window, otherwise decrease by one. Clamp to one through three and reset for each request. The target still verifies each window. All 48 generated sequences matched the target tokens. Adaptive gained 3.8% over fixed two overall, with losses on individual prompts.

## Spending memory on launch overhead

The original graph handles a four-row verification window. Added two- and three-row captures using the same rollback slots, about 188 MiB extra by free device memory at setup. The shorter windows otherwise fall back to eager execution. A separate six-prompt, 64-token timing screen saw two proposals go from 92.69 to 158.24 tokens/s. Keep that workload separate from the longer panel.

Then capture the single-token draft projection and feed-forward work on either side of position-dependent sparse attention. Leave cache writes and position handling outside capture. Use the existing path for cache-only calls. Free device memory fell by another 36 MiB at setup. These are allocation deltas, not simultaneous serving peaks.

| Draft count | Verification graphs only | Plus draft graphs | Gain |
|---|---:|---:|---:|
| Two | 146.19 | 151.44 | 3.6% |
| Three | 144.35 | 151.35 | 4.8% |

All 48 sequences matched. Every prompt improved at both depths. The two graph-enabled rates are too close to rank reliably.

## Roofline and limits

For each measured window, divide accepted tokens by elapsed seconds. A bandwidth bound for that window is sustainable device bytes/s times accepted tokens divided by actual DRAM bytes for drafting, verification and cache maintenance. A weight inventory alone cannot supply that denominator. Next measure traffic and elapsed time separately for sparse attention, projections, experts and draft work. Test cached layouts against a paired original with the same verification decisions.

These tests cover text and greedy token equality. They do not establish logit identity, full-context throughput, constrained output, image handling, restoration or concurrent service readiness. Extra captures require stable buffers and must not overwrite a prior user's cache. No promotion based on this panel alone.

## Reproduce the arithmetic

Run `python3 report.py` here. [Verification timing rows](varied236.json) and [draft timing rows](draft237.json) contain seconds, generated lengths, exact-match flags and counts by requested draft depth. The target timing repeats within each prompt's records and enters the target rate only once. Match flags record the runtime comparison. The published rows exclude generated content and cannot independently verify the token comparison. The harness used one window per generate call with publication deferred. No network, billing or disk persistence time is included.

## Combined follow-up

[Paired measurements](combined238.json) with both extra verification graphs enabled. All 48 replies matched ordinary decoding. The adaptive policy gained 3.2% from the draft graphs in this paired run. The same policy still lost to fixed two on the sailing explanation and Python queue.

| Draft setting | Draft graphs | Pooled tokens/s |
|---|---|---:|
| Adaptive | Off | 152.10 |
| Adaptive | On | **157.02** |
| Two | On | 151.52 |
| Three | On | 151.58 |

### How much bandwidth is available?

The [isolated Triton read test](bandwidth.py) achieved [median rates of 1.6391–1.6499 TB/s](bandwidth.txt) counting only input bytes. Each row gives input MiB, FP32 elements per block, median and seven timed trials of 50 scans each. The arrays contain pseudorandom values and the reduction is checked against PyTorch. Run in isolation with the model unloaded.

At 1.6499 TB/s, sustaining 157.02 tokens/s would allow about 10.51 decimal GB of reads per emitted token under this idealized streaming assumption. At 500 tokens/s the allowance falls to 3.30 GB. These are bandwidth budgets, not measurements of model traffic. The host restricts profiling counters to administrators. A full roofline still needs actual memory traffic and compute measurements. Keep the per-window accepted count in the denominator when comparing speculative policies.

## Layout, transformation reuse and alternative candidates

The next screens use the same six longer prompts. Run `python3 followup.py` to check the paired records. Each comparison uses its own in-process control, adaptive depth and the draft graphs. We retained the same BF16 path for larger batches.

* [Sparse input reuse](cache239.json) quantized the shared input once where multiple projections request it. The pooled rate changed from 157.22 to 157.52 tokens/s. One prompt regressed. This difference is small enough to warrant replication.
* [Tile-first storage](pair241.json) increased 156.99 to 157.94 tokens/s and improved all six prompt means. Both screens reproduced every target sequence and the per-prompt counts by draft depth. Two observations per prompt and arm are exploratory.

For 80 matrices the existing compact codes and scales cost 1.265625 GiB and the dense BF16 equivalents cost 2.25 GiB. The comparison retained both compact layouts and independent graphs. A replacement layout can reuse the original compact storage budget after conversion.

[Projection measurements](layout240.json) use real weights, synthetic BF16 inputs and exact output checks at one through four rows for every matrix. Move each 64-column tile before the output row dimension and reorder the corresponding pairs of FP32 scales the same way. Preserve the reduction order. Times are median microseconds per matrix at four rows, across eight alternating trials of 60 graph replays.

| Output by input | Matrices | Original | Tile first |
|---|---:|---:|---:|
| 12288 by 3072 | 4 | 35.338 | 29.236 |
| 3072 by 12288 | 4 | 32.453 | 30.338 |
| 3072 by 4096 | 36 | 11.258 | 11.110 |
| 4096 by 3072 | 36 | 11.886 | 11.346 |

### Branch potential

[Fixed-depth diagnostic](branch239.json) rows contain windows, first rejections at proposal positions 1–3 and second-choice hits at those positions. Across 507 windows, the alternative matched 45/170, 35/143 and 20/66 times. This retrospective check knows the target answer. It did not execute a second branch. The next target token is already known at rejection, so a useful branch must also avoid later computation or advance beyond that token. No branching speedup is claimed.

### Reproduce the isolated layout screen

Use the pinned beta environment and set PCC_NANO_RECONSTRUCTION to the absolute path of the verified companion file. From the experiments directory with an idle SM120 GPU, use a new scratch directory for each attempt. The patch generates a benchmark-only kernel. Its Projection expects the reordered data supplied by bench.py. Never substitute it directly for the model loader.

```sh
set -eu
nano_root="$(cd ../.. && pwd)"
scratch="$(mktemp -d)"
patch --silent -o "$scratch/tile.py" "$nano_root/reconstruction.py" <tile.patch
cp bench.py "$scratch/"
cd "$scratch"
PYTHONPATH="$nano_root${PYTHONPATH:+:$PYTHONPATH}" python -B bench.py
```

### Cached causal tables

[Paired panel](tables242.json) on top of the tiled layout and adaptive draft graphs. Precompute int32 causal indices at widths 128, 256, 512, 1024 and 2048. Row j contains positions 0 through j followed by minus ones. Slice by the current positions, preserving the original width rule. For longer histories still rank the actual keys. Check all rows against the original expression. The five shared tables cost 22,347,776 bytes (21.31 MiB) and contain no conversation data.

| Prompt | Rebuild indices | Reuse tables |
|---|---:|---:|
| Sailing | 147.27 | 148.86 |
| Python | 138.11 | 139.59 |
| JSON squares | 230.68 | 233.41 |
| French | 138.18 | 139.57 |
| Sequence | 193.01 | 195.27 |
| Long pattern | 138.62 | 138.68 |
| Pooled tokens/s | **157.90** | **159.31** |

All 24 replies matched the target with identical draft-depth counts per prompt. The long prompt bypasses the optimization. Its small difference illustrates timing variation. The separate sparse input reuse treatment was disabled in both arms. Do not add the isolated gains together.
