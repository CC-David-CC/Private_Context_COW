# Checkpoint compatibility and measurements

These are isolated measurements on a private LAN using synthetic text, a 40-layer Qwen4 UD-Q4_K_XL trunk, BF16 Engram, two Loop passes, universal coda, INT8 cache, MTP and a 400,000-token engine limit. [Recorded counters](observations.jsonl) accompany the tables. Each timing is from an individual run. Use these as feasibility results. They do not predict a service-level latency, price or throughput.

## Local round trips

The GPU prepared 8,322 input tokens. Its CPU evaluated one last input token, generated four tokens, predicted the stop token and exported a state at 8,327. The GPU then restored 8,327 tokens, read 21 more and matched the reference continuation.

| Machine | CPU | GPU | GPU → CPU → same GPU |
|---|---|---|---|
| A | Ryzen 9 7950X | RTX PRO 6000 Blackwell | Passed |
| B | Ryzen 5 7600X3D | RTX 4090 | Passed |
| C | Ryzen 7 2700 | RX 7900 series, HIP | Passed |
| D | Xeon E5-2697 v3 | Tesla P4 | Passed on one P4 |

All four CPUs also read the same file from A and independently produced the same answer tokens. Each wrote an extension preserving A’s configuration. Both A and B GPUs accepted all four extensions. C and D rejected those extensions with a configuration mismatch. The profile comes from the original producer even if another CPU writes the extension.

| Source state | A GPU | B GPU | C GPU | D GPU |
|---|---|---|---|---|
| A CUDA with vision enabled, text input | Pass | Pass | Refused | Refused with vision off |
| A CUDA with vision off, 320,000 text tokens | Pass | Untested | Untested | Pass |
| C HIP through its local CPU | Untested | Untested | Pass | Untested |
| D text-only CUDA through its local CPU | Untested | Untested | Untested | Pass |

In a second isolated test, enabling vision on D allowed its P4 to restore a text checkpoint extended by A’s CPU under the vision-enabled profile. The P4 reused all 8,327 and read 21. A separate image test ran the image encoder on D’s CPU with GPU visibility disabled. It produced 276 image tokens in 1.92 seconds, and the vision-enabled P4 identified the four digits in the supplied test image. Neither test establishes portability of a checkpoint containing images. The CPU decoder rejects image-bearing snapshots.

The two CUDA configurations differed in the vision setting. A produced a compatible file for D by disabling vision before prefill. The HIP configuration has a distinct identity. Rewriting a header would invalidate the test.

## One 131,072-token GPU prefix, four CPU questions

A read the prompt in 12.05 seconds and saved the common state in 1.83 seconds. Each CPU opened the same checkpoint independently, processed 19 new tokens and answered a different lookup. The reference was the original GPU restoring the same checkpoint for that question.

| Machine | Load (s) | First token from start (s) | CPU total (s) | Peak RSS (MiB) | Exact GPU tokens including stop |
|---|---:|---:|---:|---:|---|
| A | 2.809 | 7.982 | 9.585 | 11,164 | Yes |
| B | 2.975 | 16.119 | 17.883 | 10,516 | Yes |
| C | 3.278 | 13.433 | 15.632 | 11,571 | Yes |
| D | 10.777 | 22.692 | 25.113 | 11,527 | Yes |

Local CPU totals include loading model state. They exclude file distribution, separate digest preflight and saving a reply. A also computed draft state during decode. The other CPUs performed decode only. Earlier eager dequantization caused high memory pressure on B and was stopped. These measurements use selective expansion. CPU thread counts were 12 on A and 10 on B, C and D. OpenBLAS used one thread.

A separate fresh GPU process on A restored a CPU extension at 131,097 tokens and read only the next 21. Its control restored 131,072 and read 46. The continuations matched exactly. That check verifies reuse independently from output similarity.

## One 320,000-token GPU prefix, four remote questions

A in text-only mode read the cold prompt in 33.06 seconds and saved 5,829,874,588 bytes in 4.16 seconds. The engine’s prefill request includes one lookahead token. The saved state stops immediately before that token. A sent a single file to D’s private RAM-backed directory. Transfer took 57.30 seconds and receiver verification brought that to 71.68 seconds. An unrelated transfer shared the network for part of this run.

D ran two CPU and two P4 continuations from the identical parent. Each processed a different 19-token suffix and matched A’s corresponding output token for token. CPU and GPU work overlapped. Each branch reopened the checkpoint.

| D processor | Lookup | Restore or load (s) | Total (s) | Reused | New input |
|---|---|---:|---:|---:|---:|
| CPU | Mercury | 8.493 | 24.096 | 320,000 | 19 |
| CPU | Saturn | 8.471 | 39.691 | 320,000 | 19 |
| P4 | Venus | 6.712 | 8.087 | 320,000 | 19 |
| P4 | Mars | 6.586 | 7.998 | 320,000 | 19 |

P4 totals sum engine-reported restore, read and generation. CPU totals are wall times and include Python overhead. These timings exclude the initial network copy and worker startup. These are four independent branches of one saved parent. They do not establish support for an 80,000-token CPU extension or long-context quality in general.

## Transfer strategies

These measurements used a private authenticated TLS stream from A to B. A receiver already held the exact parent for the incremental tests. Byte counts exclude transport framing. The times include planning or compression, transfer, reconstruction and receiver checksum. Sender digest precomputation and connection setup outside the stream were excluded. The example CLI performs additional hash checks on each invocation and can take longer.

| Prefix | Method | Bytes sent | Measured time (s) |
|---|---|---:|---:|
| 8,322 | Full extended file | 331,973,308 | 3.017 |
| 8,322 | Zstandard level 1 patch | 86,991,549 | 2.263 |
| 8,322 | Changed regions, uncompressed | 92,708,940 | 1.392 |
| 131,072 | Initial full parent | 2,497,184,668 | 22.555 |
| 131,072 | Changed regions after 25 tokens | 93,552,660 | 4.316 |

All twelve directed host pairs reconstructed a small extension from a Zstandard patch. D → A took 4.084 seconds including compression versus 2.976 for the full extension. The smaller payload can cost more time. A full transfer to a new machine also costs more than the GPU’s cold prefill in these long-context tests. Prefer local reuse when possible. Repeated work on another machine can amortize the initial copy. If both GPUs already hold the parent, compare replaying a short suffix before moving an entire recurrent state.

The raw stream sends about 88 MiB of recurrent state even for a small change. It also sends new pages, metadata and history needed for the extension. The receiver still materializes the full output file. This experiment did not implement in-memory network paging, remote execution scheduling or public charging.

## Four CPU readers of one 320,667-token GPU preparation

In a separate synthetic run A prepared a 320,000-token parent with the
two-pass CUDA model and added 667 shared instruction tokens. D reconstructed
the extension and ran four CPU readers concurrently. The 5,829,874,576-byte
parent traveled once. The update was 199,413,409 bytes, 3.41% of the
5,841,650,936-byte prepared file. The receiver still needed space for the
whole prepared file.

| Reader | Reused tokens | New input | Load (s) | Decode and remaining input (s) | Matched GPU tokens through stop |
|---|---:|---:|---:|---:|---|
| 1 | 320,667 | 21 | 6.777 | 15.110 | Yes |
| 2 | 320,667 | 16 | 6.907 | 12.863 | Yes |
| 3 | 320,667 | 15 | 7.016 | 12.055 | Yes |
| 4 | 320,667 | 20 | 6.883 | 23.449 | Yes |

A local memory floor refused the first restore when the parent was held on
tmpfs. File-backed storage on A allowed it to reopen without lowering the
floor. Through the test relay, sending the parent took 477.185 seconds,
packing the update 6.756 seconds, sending it 25.459 seconds and rebuilding
it 18.891 seconds. On a separate authenticated replay the native verifier
accepted the rebuilt file. The simulated transfer estimate was 191 CC,
then zero on duplicate install. No production CC transaction was issued.
These are short lookup tests. They do not qualify arbitrary conversations,
images, or a live GPU preparation tariff.

## Live Q4 preparation through the authenticated gateway

On 2026-12-12 a Qcodex terminal fork on the two-pass CUDA source
continued a saved text turn on two separate CPU readers on host D.
The destination already held the original. The source restored 2,305
tokens from disk, processed 195 shared instruction tokens once, and
generated zero tokens. The sender exported 188,552,659 bytes of ranges.
D rebuilt and verified a 229,174,588-byte native checkpoint. The parent
was not sent again.

| Test | Restored by each reader | New input on reader 1 | New input on reader 2 | Output |
|---|---:|---:|---:|---|
| Interactive terminal | 2,500 | 38 | 40 | 19 tokens each |
| Cold reader digest check | 2,500 | 32 | 31 | 19 tokens each |
| Restart during code review | 2,545 | 43 | 45 | 48 and 69 tokens |

The lead selected different checks across the two report runs. Counts
include the per-question template tail. Each CPU receipt's measured
input equalled its independently rendered question length. The shared
digest matched the source and destination inside each run. The gateway
verified the worker signatures. Both reports quoted the two requested
records from a fixed revision. The code review used a different parent
with 2,350 tokens. Its two original paid execution IDs settled after a
coordinator restart. The combined result passed four project tests.

The first trial encountered an invalid temporary SAVE path. Switching to
a random managed content key in the native pool fixed the refusal.
Native RESTORE refreshes the file's LRU timestamp, so the exporter checks
the file identity and original digest after use. These short live cases
do not qualify other profiles or establish a live long-context speedup.
