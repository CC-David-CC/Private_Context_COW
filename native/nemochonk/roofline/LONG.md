# Direct lookup beyond 2,048 tokens

The [first lookup layout](LOOKUP.md) accelerated short decode graphs. After 2,048 positions the runtime has to choose which earlier tokens to attend to. The old implementation switched back to the dense matrices along with the attention path.

The [new opt-in layout](../nano_lookup_long.py) reuses exactly the same packed BF16 weights for the 32 recurrent input projections and the full vocabulary. Only the fixed computation between the eight sparse attention layers is captured. Each attention layer still ranks the live keys, applies the causal selection and writes its cache at the actual position.

One graph consumes a single token. Three more verify windows of two, three or four tokens. They use the existing draft rollback buffers. The previous dense graphs stay available for visual input. Short text graphs, wide prefill, position-dependent ranking, the 65,536-row INT8 draft, the full 262,144-row target vocabulary and the original MXFP4 routed experts keep their previous behavior.

## Existing six-prompt benchmark

One RTX PRO 6000 Blackwell. Single-sequence greedy generation with 400,000 positions allocated. Five timed runs followed one warmup. Reported rates exclude prefill, loading and network time. Each prompt has 192 generated tokens. Each panel rate is the median of five pooled rates across all six prompts. The two profiles ran in separate processes.

| Measurement | [Short lookup](math292.json) | [Extended lookup](math301.json) | Change |
|---|---:|---:|---:|
| 3,612-token prefix, target only, tokens/s | 102.08 | 107.05 | +4.9% |
| 3,612-token prefix, assisted, tokens/s | 157.26 | 163.62 | +4.0% |
| Pooled target only, tokens/s | 112.78 | 113.80 | +0.9% |
| Pooled assisted, tokens/s | 185.01 | 186.56 | +0.8% |
| Minimum sampled free GiB during timing | 23.463 | 23.217 | −0.246 |

All five long-input assisted trials improved. The previous range was 156.94–157.34 tokens/s and the new range was 163.56–163.92. For the long input, median feed time was 477.53 ms before and 477.96 ms after. Feeding the prompt and generating 192 tokens took 1,698.44 ms before and 1,651.30 ms after. The five shorter prompts keep their earlier graph path. There is no second set of lookup tables. Additional captured graphs use some GPU memory.

### Qualification

The [new receipt summary](math301.json) reports 5,760 matching next-token choices on 36 fixed prompts. The full-score digests also matched. Six additional prompts covered 48 full-score vectors apiece. Checks included forced rollback, live state, routes, interrupted generation, restore, structured output, an image, assisted and unassisted replay and ten context boundaries. Feeding through 399,984 positions and generating 16 more filled the context. An additional token was refused. The 186.56 tokens/s rate describes the six-prompt panel. It must not be used as the rate at 400,000 tokens.

The separate PCC backend test matched the prior reference's tokens and final scores for each of two feed schedules. It cancelled after one token, then replayed. Restoring from a checkpoint after five tokens reproduced the remaining eleven. As on the reference, sending the last input token separately can change the answer. Use the same feed schedule when comparing revisions. There is no universal guarantee for unseen prompts.

The CPU suite passed 234 tests and lint in a clean environment. The checks cover graph boundaries, visual fallback, buffer identity, failed capture, checkpoint fingerprints, paired measurement validation and offline chart rendering. Run `CUDA_VISIBLE_DEVICES="" python -B -m pytest -p no:cacheprovider -q test_*.py` in the isolated candidate directory before setting profile variables.

## Same-prefix comparison

The [paired test](../qualify_long_lookup.py) starts from a private checkpoint at each length. It alternates between the original dense graph bank and the extended lookup bank in one process. Both arms use identical model weights, draft, attention selection and short graphs. No saved checkpoint is exchanged across profiles. The first prefix crosses the 2,048 boundary during generation.

The context grows by appending a synthetic repeating color sequence and a request to extend a numbered list. This exercises the long cache and offers repeated chances for a draft to match. Use these rates to compare the two paths on the same input. Draft acceptance can differ substantially on other tasks.

A warmup pair precedes four timed pairs per length and mode. Each pair starts with exactly the same saved state. The target-only path directly feeds greedy tokens, one at a time. Assisted timings use PCC's adaptive proposal loop. The harness synchronizes the GPU at timing boundaries. It excludes restore time and correctness checks. Each run generates up to 32 tokens, stopping at EOS. The tables show the median rate for each arm, the relative change between medians and how many individual pairs favored lookup.

![Paired target and speculative decode rates at six lengths](paired302.svg)

**The lookup path won all 48 timed pairs.** Target-only medians improved by 3.87% to 4.79%. Assisted medians improved by 3.28% to 4.13%. At 399,968 positions the last 32 tokens filled the context at **159.73 tokens/s assisted** and **84.76 tokens/s target only**. The lowest sampled free GPU memory in this test was 17.93 GiB with extra state copies for comparison.

In the table, `mtp` means assisted generation. A window is one call to generate one or more tokens. The draft needed 13 windows at 131,072 positions and 18 at 262,144 for the same output length. This helps explain why assisted speed varies more than target-only speed. Compare across columns within a row to isolate the effect of the layout. The repetitions cover one synthetic sequence per length.

| Prefix tokens | Mode | Output tokens | Windows | Dense tokens/s | Lookup tokens/s | Rate change | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2,046 | target | 32 | 32 | 103.65 | 108.47 | +4.66% | 4/4 |
| 2,046 | mtp | 32 | 15 | 180.38 | 187.83 | +4.13% | 4/4 |
| 4,096 | target | 32 | 32 | 102.36 | 107.27 | +4.79% | 4/4 |
| 4,096 | mtp | 32 | 14 | 190.36 | 198.08 | +4.06% | 4/4 |
| 32,768 | target | 32 | 32 | 100.56 | 105.30 | +4.72% | 4/4 |
| 32,768 | mtp | 32 | 16 | 165.96 | 172.69 | +4.06% | 4/4 |
| 131,072 | target | 32 | 32 | 96.53 | 101.00 | +4.63% | 4/4 |
| 131,072 | mtp | 32 | 13 | 195.11 | 202.73 | +3.91% | 4/4 |
| 262,144 | target | 32 | 32 | 89.75 | 93.56 | +4.25% | 4/4 |
| 262,144 | mtp | 32 | 18 | 134.03 | 138.90 | +3.64% | 4/4 |
| 399,968 | target | 32 | 32 | 81.61 | 84.76 | +3.87% | 4/4 |
| 399,968 | mtp | 32 | 14 | 154.66 | 159.73 | +3.28% | 4/4 |

### What the paired test checks

For each length, the benchmark first forces acceptance of one, two, three and four positions. It compares the restored state after each acceptance boundary with serial dense execution. The repeated speed trials compare the emitted tokens, number of calls, full frontier scores, final hidden row, live recurrent state, convolution history, KV and index rows against the dense warmup for the same mode. The assisted trials also compare the live draft cache. Extra rows past the accepted boundary are excluded. All checks run outside the timer. The original and new paths share a single loaded model and a scratch checkpoint. The test alternates the order of the two paths in successive pairs.

[Exact qualification and reproduction](QUALIFICATION.md#extending-lookup-to-long-text) · [Runtime code](../nano_lookup_long.py) · [Paired measurements](paired302.json) · [Offline report](long_report.py)

The option is `PCC_NANO_OUTPUT_LAYOUT=lookup12-long`. It requires its own local qualification and store. The original model files and INT8 draft companion are unchanged. No automatic migration or service configuration change occurs.

## Resuming at 50K

[The PCC resume test](RESUME.md) measured first-token waits of 196 ms from a resident snapshot, 770 ms from the checkpoint file and 6.38 seconds when creating the prefix from scratch. All three paths wrote about 158 tokens/s on the Python question.

## Caching index keys

[The full model comparison](EXPANDED.md) reached 170.57 tokens/s with the draft and 91.57 without it near 400K. The improvement depends on prompt length.

[Keeping expanded attention keys](INDEX.md) cut the time for one isolated ranking operation by about 43% at 400,000 positions and cost time at short lengths. The generation results above use the original ranking code.
