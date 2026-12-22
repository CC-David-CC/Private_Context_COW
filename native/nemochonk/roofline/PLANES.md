# Preserve the arithmetic when compressing BF16

**Follow-up.** [Direct exponent lookup](LOOKUP.md) removed the prefix sum and made this approach faster on both output and recurrent projections.

**The fastest kernel in the initial screen that passed the output check saved 12.0% of the time for a single output projection.** It used 874.99 µs versus 994.78 µs for the original dense operation. Both values are the medians of seven CUDA graph trials on an RTX PRO 6000 Blackwell. Each trial repeated the projection ten times. A trial covers four rows of width 3,072 times all 262,144 output vectors.

## Why storage equality was insufficient

The [weight inventory](WEIGHTS.md#preserving-bf16-bits) identified 1.611 GB in the original vocabulary projection. A 1.233 GB layout stores the sign and fraction, then a four-bit exponent selector, a base exponent, block offsets and rare full exponents. We verified all 805,306,368 reconstructed words. Loading fewer bytes helps only when unpacking and arithmetic still fit within the time saved.

We first tried a single accumulator. Then we screened addition orders on the full-size dense projections with synthetic inputs and weights, comparing the first 512 outputs on four rows. Three FP32 accumulators with the first and fourth 16-element fragments assigned to the same accumulator reproduced all 2,048 sampled results for both the 262,144 and 18,432 output widths. The order for each 64-element group is A, B, C, A, with final sum (A + B) + C. We then tested those orders on the complete original output weight matrix.

| Output kernel | Best median µs | Paired dense µs | Different FP32 scores in first 1,048,576 | Further differences in 7,340,032 |
|---|---:|---:|---:|---:|
| [Single accumulator](pack276.json) | 857.59 | 994.19 | 1,039,847 | Untested |
| [Reordered columns and wider dot products](plane282.json) | 1,030.20 | 994.81 | 858,825 | 5,999,980 |
| [Explicit 16-value fragments](plane283.json) | 874.99 | 994.78 | 0 | 0 |

The first two candidates still gave all four correct top choices on the first batch. Both fail Exact. The winning version uses groups of 32 output columns and four warps. It keeps the order of the individual fragments within each 64-value group. The failed wider-dot version assigned the same inputs to three streams but grouped their arithmetic differently. These results are specific to the tested SM120 implementation.

[Source](../nano_planes.py) · [Addition order search](../qualify_projection_order.py) · [Order results](reduce279.json) · [Timing harness](../qualify_bf16_planes.py)

## What reached the model

With the smaller INT8 proposal head and an additional packed copy of the target's BF16 vocabulary, median decode reached **180.55 tokens/s**. The 65,536-row draft and full 262,144-row verifier have distinct jobs. Only the verifier's short, four-row output kernel uses the packed BF16 copy. Its arithmetic keeps all original output weights. The draft stays INT8 and the routed experts stay MXFP4.

| Profile | Target alone, tokens/s | Assisted, tokens/s | Minimum sampled free GiB |
|---|---:|---:|---:|
| Reconstruction reference | 106.55 | 142.73 | 30.446 |
| Exact with 65,536-row INT8 proposals | 108.18 | 178.86 | 27.875 |
| Same with packed BF16 output | 109.51 | 180.55 | 26.108 |

![Reference, Exact, packed Exact with D8, Fast95 and Fast90 on the six-prompt test](math284.svg)

In this figure “Exact + D8” uses both the 65,536-row draft and the packed target output. The [chart generator](math_chart.py) reads [the measured aggregates](math284.json). The other profiles use their previously recorded measurements.

The packed run gained 26.5% over the reference and 0.94% over the previous Exact candidate for assisted generation. The target-only change over that candidate was 1.23%. The 12% improvement in an isolated projection applies to only one part of each verification step. The original dense matrix remains resident for other operations. The additional packed copy plus graph and allocator costs reduced sampled free memory by 1.77 GiB.

| Prompt | Previous Exact tokens/s | Packed output tokens/s |
|---|---:|---:|
| Sailing | 166.36 | 168.43 |
| Python | 159.17 | 161.15 |
| JSON | 267.54 | 270.60 |
| French | 152.82 | 154.76 |
| Sequence | 216.40 | 218.83 |
| Long input | 157.47 | 157.27 |

The first five prompts use the optimized graphs. The 3,612-token prefix bypasses them. Each row is a median of five individual decode rates. The pooled median divides 1,152 tokens by total decode seconds per repetition before taking the median. The profiles ran in separate processes. The short comparison does not predict long-context speed or general answer quality. Feed partitioning still matters.

### Qualification

The full-logit digests and all 5,760 next-token choices matched the reference on 36 prompts of 160 steps at common prefixes. Six additional prompts covered 48 positions each across the full vocabulary. Tests also covered rollback after one to four positions, routes and recurrent state, restore, abort, schema and grammar constraints, an image, and speculative generation. The capacity test reached 399,984 positions, generated 16 more and rejected the next token.

A separate PCC backend replay used both a whole prompt and a final input token sent separately. For each schedule the candidate and the original produced identical token and final score digests. Cancellation after one token and checkpoint reload after five both passed. **Keep the input batching consistent.** Only two of the first 16 choices agreed across the two schedules on this example, including on the original. These are finite qualification results for the recorded execution profile.

[Smaller draft data](math277.json) · [Packed output data](math284.json) · [Qualification and rollback](QUALIFICATION.md#optional-bf16-output-layout)

## How to reproduce

Run in the isolated SM120 environment from `native/nemochonk` with the original model and native extension. Use a new private output directory and a dedicated device.

```bash
python -B qualify_projection_order.py "$OUT/order.json"
python -B qualify_bf16_planes.py "$MODEL" "$OUT/single.json"
python -B qualify_bf16_planes.py "$MODEL" "$OUT/wide.json" --ordered
python -B qualify_bf16_planes.py "$MODEL" "$OUT/fragments.json" --fragments
```

The benchmark records each attempt, even when it differs. Inspect both mismatch fields and the timing distribution. The [qualification procedure](QUALIFICATION.md) separately checks generated outputs, full scores, state, routing, interruption and resumption. No mismatch is permitted for Exact.
