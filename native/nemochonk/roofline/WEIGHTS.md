# How fast could a single Nano target be at 1,500 GB/s?

**At 1,500 GB/s the one-read estimate for short unassisted Exact decoding rises from 180 to 211 tokens/s using [direct lookup](LOOKUP.md).** The measured target rates were about 108 and 113 respectively on the six-prompt panel. The calculation gives a bandwidth budget. Cache reuse can beat the one-read assumption, while extra reads, activation traffic, arithmetic, routing, synchronization and latency consume time it omits.

[Recalculate the inventory](nano_budget.py) · [First measurements](math267.json) · [Packed measurements](math284.json) · [Qualification](QUALIFICATION.md) · [Eight-bit comparison](EIGHT_BIT.md)

| Target | Active weight GB | Ideal tokens/s at 1,500 GB/s | Measured tokens/s without proposals | Measured tokens/s with proposals |
|---|---:|---:|---:|---:|
| BF16 shared projections, original routed experts | 9.384 | 159.8 | — | — |
| PCC reconstruction reference | 8.327 | 180.1 | 106.55 | 142.73 |
| Exact | 8.327 | 180.1 | 108.19 | 160.01 |
| Exact with packaged INT8 draft | 8.327 | 180.1 | 108.11 | 172.26 |
| Exact with 65,536-row draft | 8.327 | 180.1 | 108.18 | 178.86 |
| Exact with shorter draft and packed BF16 output | 7.950 | 188.7 | 109.51 | 180.55 |
| Exact with shorter draft and direct lookup | 7.100 | 211.3 | 112.78 | 185.01 |
| Exact with [extended lookup](LONG.md) | 7.100 | 211.3 | 113.80 | 186.56 |
| Fast95 | 7.523 | 199.4 | 114.39 | 178.63 |
| Fast90 | 5.713 | 262.5 | 132.02 | 196.95 |

Rates are per second on one RTX PRO 6000 Blackwell. Divide decimal GB/s by GB per step for the third column. The measured columns come from a six-prompt panel including one longer input. The idealized inventory counts one token at context lengths up to 2,048. It omits long-context index queries, activations, KV traffic, mutable state, allocator overhead, cache-line rounding and repeated reads. The dense estimate is a layout comparison only. Different inventory conventions can change a rounded estimate such as 9.41 GB. Speculative decoding amortizes some target reads across multiple emitted tokens and adds the draft's work. Its budget must count both.

[Follow-up on remaining text matrices, expert routing and draft cache pressure](LAYOUTS.md)

## Active weight accounting

| Weight group | Exact GB | Fast95 GB | Fast90 GB |
|---|---:|---:|---:|
| Recurrent Q, K, V and output gate input projections | 3.624 | 3.624 | 1.814 |
| Output vocabulary | 1.611 | 0.806 | 0.806 |
| 80 compact projections and their FP32 scales | 1.359 | 1.359 | 1.359 |
| Ten active MXFP4 experts per routed block with scales | 0.936 | 0.936 | 0.936 |
| FP32 routers | 0.176 | 0.176 | 0.176 |
| Other projections, norms, convolution and readout | 0.622 | 0.622 | 0.622 |

[The smaller INT8 draft](SHORTLIST.md) changes the proposal traffic only. The optional [packed BF16 output](PLANES.md) replaces 1,610,612,736 bytes of dense reads with 1,233,305,912 bytes for eligible short verification windows in the estimate. The full dense copy stays available. The original experts are already packed. All three targets retain that representation. Each selected INT8 projection uses one float scale per output row. The Exact draft may read an additional 0.806 GB for each complete proposal projection. That is separate from target-only traffic. At 500 unassisted tokens/s the assumed bandwidth permits just 3 GB per token.

The [direct lookup run](math292.json) used 2,774,532,672 bytes for the 32 recurrent projections plus 1,233,125,632 bytes for the output projection on the eligible path. Subtracting the original 5,234,491,392 bytes from the 8,327,184,252-byte Exact inventory and adding these two gives 7,100,351,164 bytes. This is a weight inventory. It excludes any proposal reads and does not measure DRAM traffic. The extended lookup profile also uses these weights past 2,048 positions. Its short-context budget stays the same. At longer contexts the index and cache work grows with the actual prefix length.

Run the following in the tested environment from `native/nemochonk`. The first two commands are CPU-only and need the original checkpoint. The GPU screen requires an exclusive device and no loaded model.

```bash
python -B roofline/nano_budget.py "$MODEL" --gbps 1500
python -B roofline/bf16_planes.py "$MODEL"
python -B qualify_int8_tiles.py "$OUT/tiles.json"
```

## Where the INT8 projections spend time

[Fourteen configurations](tiles271.json) used the same kernel and changed the number of output columns per block, inner tile and warps. The control was 64, 128 and 4 respectively. The best median in all three cases used 64, 256 and 4. All outputs matched on the synthetic inputs. The experiment timed seven trials of 24 captured replays after warmup. The smaller projection cycled through eight distinct matrices to avoid measuring a single L2-resident matrix.

| Projection | Control µs | Best µs |
|---|---:|---:|
| Recurrent inputs, four rows | 38.00 | 37.61 |
| Vocabulary, four rows | 499.61 | 497.73 |
| Vocabulary, one row | 496.84 | 494.07 |

A one-row scan reads 806,354,944 bytes of codes and scales. Dividing by 496.84 µs gives about 1.62 TB/s of useful weights, close to the [isolated streaming test](bandwidth.txt) at 1.64–1.65 TB/s. The hardware can exceed the hypothetical 1.50 TB/s used above. Actual DRAM traffic remains unmeasured. Changing these tile sizes offers little headroom in isolation. We left the defaults alone.

## Preserving BF16 bits

The [CPU experiment](bf16_planes.py) keeps sign and fraction in one byte per weight. It picks 15 consecutive exponent values per strip of up to 1,024 rows, stores two four-bit selectors per byte and preserves other exponents in an exception array. Each 128-weight block has a 32-bit starting offset. The totals include the exponent base, offsets and exceptions. They exclude allocator alignment and any additional file or tensor headers.

| Scope | Original bytes | Encoded bytes | Escapes |
|---|---:|---:|---:|
| 128 recurrent input matrices | 3,623,878,656 | 2,774,859,065 | 326,361 |
| Vocabulary projection | 1,610,612,736 | 1,233,305,912 | 180,280 |
| Total | 5,234,491,392 | 4,008,164,977 | 506,641 |

All 2,617,245,696 inspected BF16 words decoded bit for bit. The 23.43% saving would lower Exact's modeled target inventory to 7.101 GB with an ideal rate of 211.2 tokens/s if fused decoding were free. Weight reconstruction alone gives no assurance that a different matrix multiplication will reproduce the same floating-point reductions.

## Applying the same decoder to smaller projections

The [recurrent screen](recur286.json) concatenates the four matrices per layer in the same order as the runtime. This changes the strip boundaries slightly. Its actual packed size was 2,774,859,249 bytes. Every weight was checked. Across 32 layers and eight batches of four synthetic inputs, all 18,874,368 BF16 output words matched per setting.

| Output tile and warps | Median µs per matrix |
|---|---:|
| Original dense | 73.091 |
| 32 and 2 | 95.737 |
| 64 and 4 | 98.342 |
| 32 and 4 | 74.928 |

Each of eight timings covers eight replays through all 32 layers. Two warmups were discarded. The harness alternates order and uses the original prototype's output stride. The best packed time was 2.5% **slower** than dense. This is why the first [packed implementation](PLANES.md) applies only to the vocabulary. Run `python -B qualify_qkvg_planes.py "$MODEL" "$OUT/recurrent.json"` to [repeat the test](../qualify_qkvg_planes.py).

## How many bits should identify the exponent?

The [selector inventory](exponent288.json) counts the same 2,617,245,696 weights with one to seven selector bits. It keeps the original sign and fraction. For each strip it chooses the most frequent contiguous range of 2^b − 1 exponents and reserves the last code for exceptions. Each exception needs one extra byte. The estimated sizes include one byte for the strip base and four offset bytes per group of 128 weights.

| Selector bits | Total bytes | Exception values |
|---:|---:|---:|
| 1 | 4,849,731,058 | 1,823,539,858 |
| 2 | 4,075,111,142 | 721,764,230 |
| 3 | 3,753,023,247 | 72,520,623 |
| 4 | 4,008,164,977 | 506,641 |
| 5 | 4,334,814,071 | 23 |
| 6 | 4,661,969,760 | 0 |
| 7 | 4,989,125,472 | 0 |

Three bits gave the smallest estimate, 28.3% below the original 5.234 GB. It saves a further 255 MB compared with four bits but needs about 143 times as many exception values. Only the four-bit selector has an end-to-end GPU result here. Run `python -B roofline/exponent_budget.py "$MODEL" "$OUT/selectors.json"` to [repeat the count](exponent_budget.py).

## GPU test of the compressed output matrix

**Follow-up** — [Matching the original addition order](PLANES.md) recovered exact scores on the projection test. The first attempt below remains excluded. The [scale experiment](SCALES.md) covers the other compact matrices.

[Timings and score differences](pack276.json) · [Fused kernel and test](../qualify_bf16_planes.py)

The GPU first reconstructed all 805,306,368 BF16 output weights bit for bit. We then multiplied the packed weights directly, using four synthetic BF16 rows of width 3,072. This experimental kernel unpacks the sign, fraction and exponent inside each matrix tile. In seven trials of ten CUDA graph replays after warmup, the best of four settings took 857.59 µs per projection versus 994.19 µs using the original dense projection. This is a 13.7% time reduction for a single operation. A real workload also needs the remaining layers.

**Excluded from Exact.** All four top choices happened to agree, but 1,039,847 out of 1,048,576 FP32 scores differed in their bits. The maximum absolute difference was 0.00001335144. Changing the accumulation order is enough to lose bit equality even when all the weights match. The kernel remains an offline experiment.

Run with the same SM120 extension in the candidate directory, outside any active worker.

```bash
python -B qualify_bf16_planes.py "$MODEL" "$OUT/packed-head.json"
```
