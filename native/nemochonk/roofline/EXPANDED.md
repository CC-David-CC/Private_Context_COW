# Expanding attention index keys once

At 399,968 tokens the new PCC graph generated the last 32 tokens at **170.57 tokens/s with proposals** and **91.57 tokens/s without them**. Against the original [extended lookup graph](LONG.md) in the same process that was a gain of 6.66% and 8.04% respectively. This is the full-model follow-up to the [isolated ranking measurement](INDEX.md).

![Paired throughput at six context lengths](compare309.svg)

[Next storage candidates and measured VRAM margin](LAYOUTS.md)

## Paired full-model measurements

One RTX PRO 6000 Blackwell, one sequence, 400,000 positions allocated. A warmup pair precedes four timed pairs with alternating order. Both arms use the same model, packed BF16 projections, original experts, prefix, short graphs and 65,536-row INT8 proposal head. The control reinstalls the original sparse blocks. The candidate adds the expanded keys. The timers include the initial expansion on each resume and exclude prompt processing, snapshot restore and comparison overhead.

| Prefix tokens | Mode | Output tokens | Windows | Original tokens/s | Expanded tokens/s | Rate change | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2,046 | target | 32 | 32 | 108.24 | 108.24 | -0.00% | 2/4 |
| 2,046 | mtp | 32 | 15 | 187.34 | 186.96 | -0.20% | 0/4 |
| 4,096 | target | 32 | 32 | 107.18 | 107.18 | +0.00% | 3/4 |
| 4,096 | mtp | 32 | 14 | 197.52 | 197.18 | -0.17% | 0/4 |
| 32,768 | target | 32 | 32 | 105.11 | 105.13 | +0.01% | 3/4 |
| 32,768 | mtp | 32 | 16 | 172.42 | 172.02 | -0.23% | 0/4 |
| 131,072 | target | 32 | 32 | 100.95 | 101.33 | +0.37% | 4/4 |
| 131,072 | mtp | 32 | 13 | 202.53 | 201.67 | -0.42% | 0/4 |
| 262,144 | target | 32 | 32 | 93.33 | 96.02 | +2.89% | 4/4 |
| 262,144 | mtp | 32 | 18 | 138.53 | 141.81 | +2.36% | 4/4 |
| 399,968 | target | 32 | 32 | 84.75 | 91.57 | +8.04% | 4/4 |
| 399,968 | mtp | 32 | 14 | 159.92 | 170.57 | +6.66% | 4/4 |

The target row uses one greedy token per call. The MTP row uses adaptive proposals and full target verification. The synthetic color sequence ends with a numbered-list task. All comparisons use identical input boundaries. Different numbers of accepted proposals explain part of the variation between prompts. The paired medians cover one synthetic sequence per length.

Both modes won all four pairs at 262,144 and 399,968. At 131,072 the assisted path lost all four pairs, by 0.42% on the medians. All shorter assisted rows also lost a little time even though the expanded ranker remained inactive. The current experimental cutoff is 131,072 positions. Use the original graph for predominantly short requests. Test a higher cutoff or a separate short-request path before considering any service change.

The [six-prompt panel](math308.json) includes 192 generated tokens per prompt and five timed repetitions. It stayed below the cutoff. Assisted throughput went from 186.56 to 186.26 tokens/s. Target-only throughput went from 113.80 to 113.73 tokens/s.

## State and memory

Each sparse layer retains its ordinary packed 132-byte rows. A second buffer stores expanded FP32 keys, 128 values per row. Eight target layers and one draft layer add 1,843,200,000 bytes at full capacity, about 1.72 GiB. All proposal widths share each layer's copy. Query scores, selected positions and KV payloads are never reused through this buffer.

The lowest sampled free memory was 21.49 GiB in the short panel and 15.86 GiB in the paired test with extra state comparison copies. An 8 GiB reserve leaves 7.86 GiB of observed margin in the latter test. These are samples from an exclusive device. More concurrent sessions and temporary allocations can consume that margin.

The [implementation](../nano_index.py) treats expanded keys as disposable workspace. New writes shorten the valid prefix before any reuse. Draft cache-only writes also truncate it. Access to canonical sparse buffers for prefill, snapshot export or restore invalidates the corresponding derived prefix, including equal-length replacements. A new session rebuilds from validated packed rows. The extra buffers never enter the serialized checkpoint.

## Resuming with the expanded keys

The [PCC benchmark](../qualify_pcc_resume.py) and [measurements](resume310.json) use the same Python question as the [50K resume test](RESUME.md) at a total of 131,072 input tokens. Each arm has three trials of 192 generated tokens. The first case saves the complete prompt. The second appends a 26-token question to 131,046 saved tokens. All 18 trials matched their uncached reference tokens and final scores. All 12 resumes showed zero repeated prefix tokens. A separate cancellation and restore replay matched the trusted PCC reference for each feed schedule.

| Added tokens | Start | First token, s | Decode tokens/s | Last token, s | Request complete, s | Effective tokens/s |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Fresh prefix | 18.609 | 156.05 | 19.827 | 20.441 | 9.39 |
| 0 | Resident snapshot | 0.641 | 156.11 | 1.857 | 2.477 | 77.53 |
| 0 | Checkpoint file | 2.310 | 156.27 | 3.525 | 4.144 | 46.34 |
| 26 | Fresh prefix | 18.659 | 143.14 | 19.988 | 20.603 | 9.32 |
| 26 | Resident snapshot | 0.679 | 143.00 | 2.008 | 2.626 | 73.13 |
| 26 | Checkpoint file | 2.344 | 143.20 | 3.672 | 4.299 | 44.66 |

The first case used 104 generation windows and the split case used 114. Changing the feed boundary can affect the generated continuation. Compare within each schedule. First and last token times refer to the local callback. Effective throughput divides output length by total time including publication of the child snapshot. Opening a checkpoint uses an empty PCC cache with the model loaded, and the operating system may cache the file. The complete prefix used an 833.60 MiB checkpoint payload and one measured save took 3.016 seconds. Loading the model, tokenizing, saving the parent and sending data over a network are outside the request timers.

## Evidence

The [comparison](../qualify_expanded.py) checks emitted tokens, window counts, full frontier scores, live hidden, recurrent, convolution, KV and index state plus the draft cache when active. At each length it forces acceptance of one to four positions. Counters cover all nine layers across one warmup and four timed candidate runs. They reject repeated full expansion, inactive draft work and reuse below the threshold. The [offline report](long_report.py) checks the [raw measurements](compare309.json) and reproduces the chart.

The [qualification summary](math308.json) records matching next-token choices on all 5,760 fixed positions. The separate long test reached capacity, rejected an additional token and matched the trusted state at the ten checkpoints. Qualification also covers full scores, rollback, abort, restore, grammar, structured output, routes and a visual example. These are finite checks with the same feed boundaries. The [PCC adapter](../pcc_backend.py) requires the matching execution profile and store.

[Run the profile and reproduce the measurements](QUALIFICATION.md#expanded-index-keys)
