# NemoChonk decode study on RTX PRO 6000 Blackwell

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
