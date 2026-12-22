# How far should the draft look ahead?

**The new Exact profile measured 199.00 verified tokens/s** on the six-prompt panel, up 6.05% from the previous 187.65. It generated 2.12 verified tokens per target call, up from 1.98. The measured difference saves about 304 ms per 1,000 tokens in warm decode at these rates.

The draft proposes a continuation. The full 262,144-token Exact head decides which tokens may be published. A cheap proposal can save an entire target pass. A rejected proposal uses time and makes every subsequent guess in that window unusable.

We tested one greedy sequence at a time on an RTX PRO 6000 Blackwell with room for 400,000 tokens. The [previous graph profile](DRAFT-FP8.md) is the starting point. All numbers below are verified output tokens per second during warm decode. They exclude prefill, model loading, graph capture, networking and saving checkpoints.

![Four paired device-window experiments](device.svg)

## Qualified Exact results

| Prompt | [Previous graphs](math329.json) | [Confidence-guided windows](math341.json) |
|---|---:|---:|
| Sailing explanation | 174.80 | 194.34 |
| Python priority queue | 167.11 | 176.10 |
| Squares in JSON | 280.53 | 288.47 |
| French short story | 160.65 | 164.55 |
| Sequence continuation | 227.18 | 247.73 |
| Long pattern | 165.11 | 174.00 |
| **Six-prompt trial median** | **187.65** | **199.00** |

These qualifications ran in separate processes. Each trial divides 1,152 generated tokens by pooled decode time. There was one warmup and five timed trials. The new rates ranged from 198.88 to 199.09. The minimum sampled free VRAM on the panel was 21.45 GiB. The target alone ran at 113.42 tokens/s. The new Exact result exceeded the older 196.95 Fast90 measurement on this panel. The fast modes still use their earlier draft schedules.

The candidate matched all 5,760 full-vocabulary score digests and token choices on 36 common-prefix prompts. A separate streaming pass on those prompts also matched every generated token. We exercised all four rollback lengths through the original and device verifiers, with identical live state and a maximum next-score difference of zero. Other checks covered routing, abort and replay, a synthetic image, JSON schema and grammar constraints. The long run matched ten reference boundaries, including a start at 2,046 and the last 16 positions of a 400,000-token context. It rejected further generation at capacity. That last run tested correctness at capacity. It did not measure throughput at 400K.

## Removing round trips

| Cumulative change | Median tokens/s | Range across four trials | Target windows per trial |
|---|---:|---:|---:|
| Previous FP8 and CUDA graph path | 187.75 | 187.53–187.90 | 581 |
| Keep tentative IDs on device through target verification | 188.54 | 188.26–188.71 | 581 |
| Reuse the next choice from the last verified row | 189.13 | 188.83–189.26 | 581 |
| Replay existing graphs when repairing accepted draft state | 191.19 | 190.93–191.28 | 581 |

[Matched timings](device331.json). The final change saved the most time in this screen. Each of the three modified paths beat the starting point on all 24 paired prompt timings. These are repeats of six prompts. They establish repeatability on this panel only.

## Paying for an extra guess

The previous controller added one proposal after a fully accepted window and removed one otherwise. The new controller tries one proposal whenever the request has space. Before each extension it multiplies the maximum softmax probabilities seen so far in this window. A product below the cutoff ends drafting. The limit stays at three proposals plus the known target token. This product uses the 65,536-token INT8 shortlist. It is a scheduling heuristic with no authority over the answer.

The controller reads a confidence scalar back to the host when considering an extension. That gives back some of the synchronization savings. It keeps tentative IDs on the GPU until verification returns the draft and target choices together. The host still selects the matching prefix, stops at an accepted end token and counts every actual target row, including discarded rows.

| Screen | Cutoff | Median tokens/s | Target windows per 1,152 tokens |
|---|---:|---:|---:|
| [Initial](device334.json) | Prior adaptive depth with cache repair | 191.08 | 581 |
| Initial | 0.10 | 193.00 | 529 |
| Initial | 0.30 | 197.22 | 530 |
| Initial | 0.55 | 199.44 | 543 |
| [Stricter](device337.json) | 0.55 | 199.32 | 543 |
| Stricter | 0.70 | 196.82 | 559 |
| Stricter | 0.85 | 194.97 | 573 |
| Stricter | 0.95 | 193.87 | 583 |

The 0.10 setting made the fewest target calls and still ran slower than 0.55. The extra draft work cost more than the 14 calls it saved. Raising the threshold beyond 0.55 gave up too many opportunities to accept multiple tokens at once.

## Separate decisions for the second and third guesses

| Second cutoff | Third cutoff | Median tokens/s | Target windows |
|---:|---:|---:|---:|
| 0.55 | 0.55 | 199.439 | 543 |
| 0.45 | 0.55 | 198.159 | 542 |
| 0.55 | 0.40 | 198.571 | 542 |
| 0.55 | 0.70 | 199.461 | 547 |

[Split results](device340.json). The two leading settings were separated by 0.022 tokens/s, well within their trial ranges. We kept 0.55 at both decisions for qualification. It uses one rule and had repeated results on three separate loads. A 200 tokens/s median remains an open target on this panel.

## Six new prompts

After choosing the common 0.55 cutoff, we compared the previous graph loop with the new streaming loop on [six different prompts](../qualify_device.py). Both used the same loaded weights. Each prompt had an untimed warmup followed by two timed pairs in opposite orders. The screen checked every output and compared endpoint scores and state in warmup.

| Prompt | Previous tokens/s | New tokens/s |
|---|---:|---:|
| Museum guide | 187.44 | 204.66 |
| CSS grid | 208.52 | 227.43 |
| German gardening guide | 191.58 | 201.25 |
| Table of English verbs | 172.66 | 185.83 |
| Why snow looks white | 159.63 | 169.88 |
| Short story | 165.95 | 187.16 |
| **Pooled** | **179.47** | **194.41** |

[Transfer measurements](transfer341.json). Both paths generated 1,536 timed tokens. The new one was faster in all 12 pairs and gained 8.33% on pooled throughput. These prompts were outside the cutoff search. Six prompts and two repeats do not establish a guarantee on arbitrary requests.

## Returning to 50,000 tokens

A second process loaded the qualified model, checked cancellation and restore against an independent reference and ran [18 local PCC requests](serve341.json). With all 50,000 input tokens resident, the first token arrived in **199 ms** and generation ran at **179.06 tokens/s**. The [earlier FP8 draft build](resume327.json) measured 181 ms and 156.43 tokens/s on the same case. The faster generation saved 135 ms over the complete 192-token resident request despite the slightly longer initial wait.

| Added tokens | Start | First token, s | Decode tokens/s | Last token, s | Request complete, s | Effective tokens/s |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Fresh prefix | 6.362 | 178.88 | 7.422 | 7.613 | 25.22 |
| 0 | Resident snapshot | 0.199 | 179.06 | 1.258 | 1.450 | 132.39 |
| 0 | Checkpoint file | 0.807 | 179.01 | 1.866 | 2.056 | 93.37 |
| 26 | Fresh prefix | 6.390 | 171.35 | 7.498 | 7.676 | 25.01 |
| 26 | Resident snapshot | 0.221 | 171.27 | 1.329 | 1.520 | 126.29 |
| 26 | Checkpoint file | 0.826 | 171.36 | 1.934 | 2.125 | 90.36 |

Each row gives medians for three requests. Both resident and file restores processed zero cached input tokens again, across 12 resumes. The full snapshot needed 92 verification windows. Appending the last 26 tokens after a 49,974-token prefix needed 96. At least 21.29 GiB of VRAM was free at the sampled points. The model was already loaded and the OS could cache checkpoint files. Request time includes the child snapshot and excludes network and billing. See the [timing definitions](RESUME.md#what-was-measured).

**Preserve prompt boundaries when comparing outputs.** A separate replay found that the reference itself can give different results when fed 28 tokens at once versus 27 followed by one. For each input schedule the candidate matched the reference. The study does not establish independence from input chunking.

## Where more CUDA graphs stopped helping

**Keep the existing graphs.** A separate [four-way screen](device343.json) tested two additional captures. For short prompts we replayed the full draft attention step with a live position. For longer prompts we replayed the target attention projections while leaving index ranking dynamic. All four conditions used the same confidence rule and the same loaded model. The experimental code stays in the [offline benchmark](../qualify_attention_replay.py).

| Graphs replayed | Six-prompt median tokens/s | Short pooled tokens/s | Long pooled tokens/s | Faster pairs out of 24 |
|---|---:|---:|---:|---:|
| Existing graphs | 199.359 | 205.294 | 174.286 | Reference |
| Extra draft graph below 2,048 positions | 199.360 | 205.287 | 174.257 | 10 |
| Extra target projections for longer inputs | 199.238 | 205.297 | 173.656 | 11 |
| Both additions | 199.239 | 205.290 | 173.694 | 11 |

The five short prompts began at 26–147 tokens. Just one prompt began at 3,612 tokens. The short and long rates pool generated tokens and time within each group across four repeats. Each six-prompt trial used 543 verification windows. All 96 timed outputs matched, as did warmup state. The short graph won eight of the 20 short pairs. The extra target projections slowed all four repeats of the longer prompt, including when both additions were active. This test cannot predict the effect at 50K or 400K.

The short graph's 0.001 tokens/s difference in rounded panel medians was much smaller than variation between trials. Neither addition earned a place in the qualified profile. [Reproduce the comparison](QUALIFICATION.md#isolated-attention-comparison).

## Worker verification

On December 22, 2026 UTC, the operator selected the [qualified Exact build](https://github.com/CC-David-CC/Private_Context_COW/commit/263d5146274dcf82549128fbaa3827459339fb58) as the default on one RTX PRO 6000 Blackwell worker. Other installations still opt in. The launcher validates the execution identity and qualification receipt, creates the target and draft, calls `install_draft` once and uses `nano_device.Session` on each request. Each request starts a fresh session. Persistent checkpoint recovery was tested separately in PCC.

With GPU vision loaded, the launcher matched 160 reference tokens before and again after strict JSON, grammar and image-input checks. Each text pass used 81 device windows. The image exercise provided an image as input and generated text. The minimum sampled free GPU memory across those tests was 18.76 GiB.

A signed streaming request with a deliberately small 120-token limit reached the limit before returning any visible text. The same prompt with a 2,048-token allowance returned the correct sum and stopped after 199 generated tokens in 75 device windows. A strict JSON request returned the correct integer in seven tokens with no device windows. Each request settled once. These were functional checks. The 199.00 tokens/s figure above comes from the six-prompt local benchmark.

## Context capacity estimate

The deployed limit remains **400,000 positions shared by input and output**. The checkpoint and the standalone wide runner allow up to 1,048,576. The current qualification covers 400,000. The PCC branching adapter also has a separate 409,600-position guard.

Each position reserves 8 × (528 + 132) bytes for the [target](../nano.py), 512 × 2 + 132 bytes for the [draft](../mtp.py) and 9 × 128 × 4 bytes for [expanded index keys](../nano_index.py). Together they require 11,044 bytes. The recurrent states have fixed size. The table subtracts only the cache increase from a 19,311 MiB free reading after worker verification.

| Combined positions | Cache GiB | Additional GiB | Estimated free GiB |
|---:|---:|---:|---:|
| 400,000 | 4.11 | 0.00 | 18.86 |
| 600,000 | 6.17 | 2.06 | 16.80 |
| 1,000,000 | 10.29 | 6.17 | 12.69 |
| 1,048,576 | 10.79 | 6.67 | 12.19 |

Peak temporary memory, allocator rounding and larger prefill workspaces require a separate full-length test. A capacity change also changes the execution identity. Requalify end-of-context output, rollback, long retrieval and restore on a fresh store before increasing a serving limit. Coordinate client, gateway and metering limits for the selected model.

## Measurement design

Each screen used one loaded model, one warmup round, four timed rounds and four conditions. Each round generated 192 tokens on each of the six [fixed prompts](../qualify_roofline.py). The harness rotated the order within each prompt and checked every answer. During warmup it also compared the final logits, hidden row, recurrent state and live target and draft caches. The score for a round divides 1,152 by the sum of synchronized decode seconds. The tables show the median across rounds. Compare rows within a screen. A repeated control connects adjacent screens.

The initial screens were isolated prototypes on the prior numerical profile. Their control profile field identifies that base, never a serving receipt for an experimental arm. The final candidate has a separate execution identity. Changing the number of proposals can change the timing and work of a request. The target vocabulary and numerical agreement requirements are unchanged.

## Cache and rollback rules

Only deferred one-window greedy text calls use the [device pipeline](../nano_device.py). Images, grammar constraints, tracing, single-token limits and ordinary multi-window calls use the original path. Each draft includes the last committed target hidden row and the target's next choice. Later tentative rows use draft hidden states. After verification, the first draft input remains valid. Replay the input and projection graphs on accepted tokens paired with their actual target predecessors. Write only the accepted KV and index rows and invalidate the affected expanded index suffix. Rejected recurrent updates use the original per-length rollback graphs.

The next-token hint is tied to the exact private logits tensor. Publishing, feeding a new prompt, aborting and restoring replace or clear that tensor. Neither the hint nor draft confidence is part of the checkpoint. The shortlist score tensor stays alive from capture until model teardown. All auxiliary draft captures happen before target lookup initialization. No graphs are added to a running session.

[Reproduction and rollback](QUALIFICATION.md#device-windows) · [Experiment driver](../qualify_device.py) · [Aggregate checks](device_report.py)
