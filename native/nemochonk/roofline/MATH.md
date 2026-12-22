# NemoChonk math profiles on RTX PRO 6000 Blackwell

[Confidence-guided Exact windows](DEVICE.md) reached 199.00 verified tokens/s on the six-prompt panel and matched all 5,760 reference positions. The original profile comparison below retains its historical results.

December 21, 2026 · [Qualification and rollback](QUALIFICATION.md) · [Aggregate results](math262.json) · [INT8 draft](https://github.com/CC-David-CC/Private_Context_COW/commit/a53028219d38b3af3324aa930057c3e36d653dc2) · [Original profiles](https://github.com/CC-David-CC/Private_Context_COW/commit/a83811992e28b9ebc6be589ae258b3e6262c3aa2)

**[Extended lookup Exact](LONG.md) reached 186.56 tokens/s with matching reference logits at identical feed boundaries. Fast90 reached 196.95 tokens/s with 96.30% top-token agreement.** Fast95 reached 178.63 tokens/s and 99.65% agreement. The comparison is against the installed [PCC reconstruction profile](https://github.com/CC-David-CC/Private_Context_COW/commit/994fb471c8873f59a78231a32f5fbe5557a71994). The 400K capacity remained available in each process.

## Original comparison before the smaller draft and packed output

![Horizontal bars comparing ordinary and speculative decoding with top-token agreement. Values follow in the table.](math262.svg)

| Profile | Target tokens/s | Assisted tokens/s | Assisted change | Matched choices | Prompts with all 160 matches |
|---|---:|---:|---:|---:|---:|
| Installed reference | 106.55 | 142.73 | Base | Reference | Reference |
| Exact | 108.19 | 160.01 | +12.1% | 5,760 / 5,760 | 36 / 36 |
| Exact + D8 | 108.24 | 172.49 | +20.9% | 5,760 / 5,760 | 36 / 36 |
| Fast95 | 114.39 | 178.63 | +25.2% | 5,740 / 5,760 | 21 / 36 |
| Fast90 | 132.02 | 196.95 | +38.0% | 5,547 / 5,760 | 0 / 36 |

D8 means only the accelerated draft output head uses INT8. The target evaluates the proposals using the same arithmetic as Exact. The [first three-profile run](math253.json) remains available.

[Compare INT8, FP8 and block formats with the same Exact target](EIGHT_BIT.md)

## Follow-up with a smaller draft

**[Exact with the smaller INT8 draft](SHORTLIST.md) reached 178.86 tokens/s** in the later run with 5,760/5,760 top choices and matching full-logit digests. The table and chart above preserve the original experiment. The candidate keeps all 262,144 target choices and reduces only the accelerated proposal read. See the [new report](math277.json) and [weight budgets](WEIGHTS.md).

[Preserving the BF16 output calculation with fewer weight reads](PLANES.md) raised this to **180.55 tokens/s**. See the [current bandwidth estimates](WEIGHTS.md) and the [setup for this profile](QUALIFICATION.md#optional-bf16-output-layout).

[Direct exponent lookup](LOOKUP.md) improved both the recurrent and output projections. It reached **185.01 tokens/s** assisted and **112.78 tokens/s** without proposals. Compare [all eight profiles](lookup292.svg) and the [latest numerical report](math292.json).

[Extending the same projections to longer inputs](LONG.md) raised the panel to **186.56 tokens/s** assisted and **113.80 tokens/s** without proposals. The 3,612-token prompt went from 157.26 to 163.62 tokens/s assisted. See the [extended measurements](math301.json) and [separate qualification](QUALIFICATION.md#extending-lookup-to-long-text).

## Choosing a mode

* **100% with full reference checks** requires Exact. The full D8 option led the initial comparison. The 65,536-row D8 follow-up, packed BF16 output and direct lookup improved on it. Both fast receipts were rejected under this policy. Exact matched stored hashes of the full logits on 5,760 positions and another 288 positions on six separate tasks. Identical finite logit vectors imply zero KL on those rows.
* **95% aggregate agreement** admits all three builds on this bank. Fast90 is the quickest eligible one. To require the stronger floor with this kernel set `PCC_NANO_MATH=fast90` and `PCC_NANO_MIN_TOP1=95`. Use Fast95 for fewer mismatches or faster prefill on this panel.
* **90% aggregate agreement** has the same speed winner. There is no need to introduce additional errors to hit a threshold.

The harness feeds the original reference choice at every step. Fast90 matched 148 to 158 of 160 decisions per prompt. One prompt fell below 95%. Fast95 matched 157 to 160. The aggregate measures agreement on common prefixes. A live answer can diverge after the first disagreement. No sequence-level quality floor follows from the percentages.

## Prompt cost and memory

| Profile | Assisted prefill tokens/s | Tokens per verification window | Minimum sampled free GiB during timed panel | 3,612-token feed ms | Same feed plus 192 generated tokens ms |
|---|---:|---:|---:|---:|---:|
| Installed reference | 6,700 | 2.272 | 30.45 | 474 | 1,985 |
| Exact | 6,686 | 2.043 | 28.66 | 475 | 1,854 |
| Exact + D8 | 6,714 | 2.035 | 27.84 | 474 | 1,753 |
| Fast95 | 6,740 | 2.014 | 27.91 | 474 | 1,700 |
| Fast90 | 6,237 | 1.990 | 26.22 | 514 | 1,669 |

Fast90 uses the approximate attention projections during prefill too. That costs about 40 ms on the longest timed prompt versus Fast95. With 192 output tokens it recovers that time. Short answers to long prompts can favor Fast95. A separate capacity test interleaved feeds, generation and state checks up to 400,000 tokens. Its duration includes diagnostic work. The throughput table describes the six-prompt panel only.

## What changed

All three modes reorder the compact codes and scales for 80 decode matrices, retain dense BF16 counterparts, cache five small causal index tables and capture more CUDA graphs. Graphs cover target verification with two, three or four input rows, rollback to any accepted boundary, draft front and back operations, and full short text windows up to 2,048 positions. For longer sequences the sparse selection still examines current keys. The extra graphs reduce host submissions while keeping the surrounding controller in Python.

The unconstrained text policy begins with two proposals, increases depth after accepting the entire window, and decreases it after rejection. It proposes one to three tokens alongside the known token. Acceptance windows got smaller on average, yet they ran fast enough to improve useful throughput. Earlier [controlled studies](README.md) separate the effects of depth, weight layout and table reuse. The new profiles add row-scaled INT8 kernels for selected projections as described in the [arithmetic contract](QUALIFICATION.md).

## Evidence and limits

The timing panel covers sailing, a Python queue, JSON squares, a French story, a repeated sequence and a long pattern. Prefixes have 28, 26, 33, 28, 147 and 3,612 tokens. Each run warms all pairs once, alternates the ordinary and assisted order by prompt and repetition, then records five trials. A trial divides 1,152 generated tokens by pooled synchronized decode seconds. Tables give medians. Latencies measure feed and decode within the worker. Loading, graph capture, HTTP, tokenization and checkpoint export are excluded. Profiles ran in separate processes on one SM120 GPU, so the comparisons can include between-process variation. The earlier 153 tokens/s estimate used a different panel.

Each mode reproduced its own target choices under assisted decoding. The four forced verification boundaries matched the corresponding live rows and recurrent tensors, with zero next-logit difference within each mode. Exact also matched all 66 reference records covering 28 routing layers, 12 timed-panel endpoints, six token sequences, six additional full-logit comparisons, ten long-context boundaries, interruption, constrained JSON, grammar and an image. Private answers and state remain outside the repository. Memory values are samples. The tests required 8 GiB of free headroom at the checks.

[Streaming reads](bandwidth.txt) previously reached 1.65 decimal TB/s. At 196.95 useful tokens/s that would allow about 8.38 GB per generated token if reads alone saturated that rate. This is a budget estimate. Device performance counters were restricted, so actual DRAM traffic, occupancy and stall attribution remain unknown. The next decode targets of 230 and 300 tokens/s remain open.

## Expert scheduling screen

[Layer 5 results](order250.json) compare scanning all 512 expert IDs with scheduling from the 10 to 40 active assignments. Both schedules produced identical output bytes, route IDs and weights on the eight synthetic cases with real packed expert weights. The table gives median microseconds per routed block across eight alternating trials of 256 graph replays.

| Rows | Shared routes, scan | Shared routes, active | Independent logits, scan | Independent logits, active |
|---:|---:|---:|---:|---:|
| 1 | 36.883 | 36.880 | 36.884 | 36.885 |
| 2 | 36.885 | 36.889 | 41.673 | 41.048 |
| 3 | 36.890 | 36.893 | 47.360 | 47.239 |
| 4 | 36.890 | 36.890 | 67.235 | 67.422 |

The two-row improvement did not extend consistently to other shapes. The worker keeps the existing Humming schedule. Run `python -B qualify_order.py "$MODEL" "$OUT/order.json"` on an otherwise idle GPU to reproduce this screen.

## Where the Exact guarantee stops

**Input boundaries matter.** In a PCC backend replay, sending the first timing prompt as 28 tokens together and sending it as 27 plus one yielded matching token IDs at only two of the next 16 positions. The installed reference did this too. The first comparison incorrectly paired the split candidate with the whole reference. A subsequent test also cleared an unsaved comparison state. The corrected test reads the comparison frontier before evicting the cache.

We repeated both schedules in fresh stores with the original build and both Exact configurations, including the private INT8 draft head. Each Exact configuration matched the corresponding original, including the full final logit digest. Direct and PCC requests agreed within each schedule. Cancelling after the first delivered token and retrying gave the original continuation. Saving at five tokens, clearing the cache and resuming for eleven more reproduced all 16 tokens and the final logits. This isolates sensitivity to prefill partitioning. It does not establish which arithmetic operation first diverged. No change was made to the original partitioning rules.

[Replay commands](QUALIFICATION.md#replaying-a-split-prompt-and-testing-alternative-proposals) · [PCC comparison](../qualify_pcc_math.py)

## Alternative proposals with the exact target

[Paired measurements](proposals258.json) · [Benchmark](../qualify_proposals.py) · [Recalculate](prop_report.py)

Hold the target and six prompts fixed. Rotate the starting arm by repetition and prompt, reverse direction on odd repetitions, warm up once and time five trials. All 90 measured answers and endpoints matched the original 192-token reference, including the live caches and final logits. These are decode-only proposal experiments.

| Proposals | Median tokens/s | Change vs paired control |
|---|---:|---:|
| Ordinary exact draft | 160.205 | Base |
| INT8 draft output projection only | 172.712 | +7.8% |
| Two recent continuations per matching trigram | 162.933 | +1.7% |

The INT8 proposal head improved all six prompt medians. Only the draft can use the cheaper scores. Every committed token still goes through the original target. The history experiment considered two options in seven windows per trial. It found 31 matching windows and committed 73 tokens there. No second sibling met the rule for additional verification on these prompts. A CPU test forces that branch and checks rollback. The measured improvement here comes from reusing earlier continuations. A parallel branching speedup remains unproven.
