# Native context checks on Qwen4 and NemoChonk

22 December 2026 UTC. All runs use one sequence. These are shared windows for input plus output. The public API, credit checks, client compaction and the output limit are independent. The retrieval exercise uses three synthetic registry entries at known token offsets. It checks whether the answer contains exactly those codes once in the requested order. It permits surrounding prose. One passing prompt does not establish general long-context quality.

## Why a successful prefill was insufficient

The first Nano builds passed a full-context boundary test at both sizes. They then failed a different test. At position 262,144 we published a 1,716,622,276-byte checkpoint, saved it to disk, released the materialized state, cleared unused device allocations, displaced the model state and reloaded the prefix. Restored state matched both times. Resume took about 2.19 s at 800,000 and 2.24 s at 1,048,576. Reading the rest of each prompt succeeded. Generating the reply raised a CUDA illegal-address error.

We reduced the fault to 4,096 tokens with no checkpoint restore. Garbage collection alone passed. Clearing the CUDA allocator cache reproduced the failure on the first segment of the three-row target verification graph. Comparing its captured kernel arguments to released allocations identified a 33,554,432-byte block used by a cuBLAS split-K reduction. Keeping the allocator cache masked the error. It also allowed successful file restores at 8,192 and 135,168 tokens.

The new [binding](../strata_bindings.cpp) gives the target and draft separate cuBLAS handles and private workspaces for capture. The framework still owns eager projections. A stream change resets the handle's workspace, so the binding sets the stream first. [WorkspaceOps](../strata_release.py) keeps the allocation alive for the graph lifetime. The two workspace allocations total 64 MiB here. This design assumes serialized replay in an exclusive Nano session. Never run overlapping requests on the same model workspace.

The change alters the extension and loader fingerprints. Rebuild, qualify and open a new store before serving. Keep prior receipts and stores paired with their prior builds. The [small regression](../qualify_blas.py) captures six projections, releases temporary workspaces three times and compares every output byte against eager execution. Use a separate process for this test.

## NemoChonk Nano 95B Exact

The [confidence-guided draft](DEVICE.md) uses the reconstruction weights, lookup tables and expanded keys on one RTX PRO 6000 Blackwell. Each capacity uses its own reference, prompts, boundary tests and profile. Exact means matching the original reference with the same input partition on these tests. Splitting one short prompt before its final token changed the free-running answer even on the 1M reference. Only two positions out of 16 stayed equal after the different feeds.

### 800,000 positions with a private graph workspace

The 800K build matched 5,760/5,760 top choices on common prefixes, all 36 streamed prompts and the full logit digests. It passed the route, state, rollback, image and grammar comparisons. The reference reached 799,984 input tokens in 241.93 s and the candidate in 242.03 s. These times include checks and intermediate generations. Both filled the final 16 positions and rejected overflow.

The same allocator clear that triggered the failure now released 1,256,194,048 bytes without removing any of the tracked addresses in the failing segment. The 4,096-token query and the file reloads at 8,192 and 135,168 all passed. At long context the model found all three registry entries at offsets 39,948, 399,488 and 759,027. It returned their codes in order after an exact file restore of the first 262,144 positions. Total prefill was 242.62 s across 798,976 tokens, excluding the checkpoint save and restore. The reply took 0.906 s for 141 generated tokens including the stop, or **155.6 tokens/s**. That is one retrieval example. The 1,048,576-position run ended with the earlier failure and the new extension has no 1M qualification.

* Extension SHA-256 `eabf903c47e2d1acfdc039203e331819dc4d5f1e3c7302457e1379baf62a276a`
* Reference profile `f0a8377ea7988a6d70240317688d2ec37865e20c8d40d2ff337113702dcd8531`
* Exact profile `39c806b652283548b703627b9a64e06987285dc60b3473581fa9121e96685d1f`

### A 50K conversation in the 800K configuration

Each arm returned 192 tokens. Latencies are medians from three samples. Generation throughput divides total returned tokens by summed generation time. The second group reads another 26 tokens after restoring the prefix. The 50,000-token file occupied 352,312,068 bytes. File tests used a fresh model wrapper with no in-process cache hit. Operating system page caching may contribute to these timings.

| Prefix | Read from | First token (s) | Completed (s) | Generation tokens/s |
|---:|---|---:|---:|---:|
| 50,000 | Memory | 0.1848 | 1.4502 | 178.96 |
| 50,000 | File | 0.7975 | 2.0582 | 178.96 |
| 50,000 | Fresh | 6.3639 | 7.6452 | 178.80 |
| 49,974 | Memory | 0.2220 | 1.5230 | 171.30 |
| 49,974 | File | 0.7934 | 2.0894 | 171.32 |
| 49,974 | Fresh | 6.4345 | 7.7498 | 171.25 |

The live 800K deployment subsequently accepted a separate authenticated request containing 401,038 input tokens. Its response completed once in 88.21 s and returned all three codes in order. Three independent image cases including a follow-up also passed. These checks cover the API path and text extraction on synthetic inputs.

## Qwen4 35B on the same synthetic task

The [Qwen4-35B-A3B configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B) specifies 1,048,576 positions. The local UD-Q4_K_XL trunk declares `qwen4exp.context_length=1048576` and a RoPE base of 10,000,000. This engine's startup warning falls back to 262,144 when a separate original-context scaling field is absent. Both trials used the native positions without added RoPE scaling.

Use the [same filler](context_probe.py), Qwen chat framing with reasoning off, greedy generation, seed 71 and 128 positions for the answer. A follow-up with one available token checks prefix reuse and position accounting only. All three entries must be present and ordered in the long reply. The eight reserved positions are native engine slack.

| One RTX 4090 | 800,000 | 1,048,576 |
|---|---:|---:|
| Long input | 799,864 | 1,048,440 |
| Read time (s) | 172.56 | 264.75 |
| Long read tokens/s | 4,635 | 3,960 |
| Entries correct in order | 3/3 | 3/3 |
| Requested 129 instead of 128 | Rejected | Rejected |
| Reused positions | 799,884 | 1,048,460 |
| Additional positions read | 107 | 107 |
| Follow-up wall time (s) | 0.728 | 0.931 |
| Pinned host KV (GiB) | 11.01 | 14.44 |
| GPU expert slots | 8,242 | 7,991 |

Both replies included all three codes in the same order as the 4,096-position control. In a separate authenticated Responses exercise the 800K worker accepted 401,023 input tokens and returned the three codes in 21 tokens. The request completed once and settled once. The API transport, pricing and launcher are independent from the native benchmark. The [QCodex launcher](https://github.com/CC-David-CC/codex/commit/2f957069432a10569ad552ffedc23f7f20ad87be) starts compaction at 600,000 for the 800,000-token profile and keeps a 400,000 reply ceiling.

### Three Tesla P4 cards

All seven compared model artifacts match the 4090 machine byte for byte, including the GGUF trunk, BF16 engram table, expert pack and ranking, loop adapter and draft files. The core repeats layers 12 through 27 twice for 56 executions overall. Both use INT8 KV and 20,480 GPU-resident positions. The 4090 allows five draft steps and the P4s allow three. Splitting after physical blocks 12 and 28 keeps the repeated core together.

At 1,048,576 configured positions a single P4 failed to allocate the prefill workspace. Two cards loaded 2,625 expert slots. Three cards with the explicit split loaded 5,690. A short 4,096-token lookup took 14.43 s and 13.23 s respectively. An independent warm 128-token generation screen measured about 13 and 25 tokens/s. These are short inputs. Long prefill slows down considerably as the prefix grows.

The three-card prefill reached **805,376 tokens in 4,272.116 seconds** (188.5 tokens/s averaged over the prefix). It progressed from 774,400 to 805,376 in 259.512 s. We ended that larger trial at the requested crossing and skipped the duplicate 800K run. The dedicated 800K worker then started as one model process spanning all three cards, with one separate image encoder. A synthetic image request through the authenticated API returned the right color in 18.03 s. The native 4K retrieval control also passed before the long read.

This establishes continued prefill beyond 800K, an 800K serving configuration and short end-to-end generation. **Long-context generation, retrieval and resume remain unverified on the P4s.** The 4090 measurements cannot substitute for that evidence.

## Live comparison at the 800K serving setting

Each route exposed one model slot and passed three synthetic image checks through the authenticated Responses API. The tests asked for the color of one image, the ordered colors of two images and the second color in a follow-up. These exercise image input.

For a short throughput comparison, request a 400-word explanation of a Python priority queue with examples, low reasoning effort, streaming enabled and an intentional 256-token generation limit. Send the identical prompt three times per route in fresh threads. Each request consumed exactly 256 generation tokens. The API reported the expected length stop. This counts reasoning as well as visible text. Input processing, cache effects, transport and server overhead are included. Qwen reported 41 cached input tokens on its second and third calls. No individual output rate here is a guarantee for longer prompts.

| Model and hardware | Wall seconds per request | Median API tokens/s | Native 4K retrieval tokens/s |
|---|---|---:|---:|
| Nano 95B Exact, RTX PRO 6000 Blackwell | 1.678, 2.458, 2.202 | 116.2 | 174.6 |
| Qwen4 35B UD-Q4_K_XL, RTX 4090 | 2.738, 3.312, 2.105 | 93.5 | 162.4 |
| Qwen4 35B UD-Q4_K_XL, three Tesla P4s | 16.332, 12.693, 11.765 | 20.2 | 14.1 |

The last column times generation only on the separate native 4,096-token registry control. Its replies are short, 36 generated tokens on Nano and 21 on Qwen. The P4 control ran in the larger workspace before the switch. Compare within a column. The two tasks and their output lengths differ.

## Reproducing the NemoChonk run

Use the [qualification prerequisites](QUALIFICATION.md#run-the-checks), the original reconstruction checkout, the original reference extension in `BASE` and a newly built candidate extension, the [device-window setup](QUALIFICATION.md#device-windows) and a verified INT8 draft companion in `FILE`. Make the matching structured output and branching modules available to both interpreters. Run from the candidate's `native/nemochonk`. Set `BASE` to a disposable private copy of the reference Nano directory. Overlay the capacity harness and adapter there. Keep the reference arithmetic and its source files intact. Budget extra temporary space for the checkpoints and an empty scratch directory for each attempt. These commands run no listening service.

```bash
set -euo pipefail
umask 077
CAP=800000
OUT="$(mktemp -d)"
export TMPDIR="$OUT"
PYTHON="$(command -v python)" bash build_strata.sh --test
unset PCC_NANO_MATH PCC_NANO_DEVICE_WINDOW PCC_NANO_MIN_TOP1 PCC_NANO_QUALIFICATION
unset PCC_NANO_REFERENCE_ID PCC_NANO_DRAFT_HEAD PCC_NANO_INT8_RECONSTRUCTION
unset PCC_NANO_OUTPUT_LAYOUT PCC_NANO_DRAFT_SCALES PCC_NANO_DRAFT_GRAPH
cp qualify_roofline.py qualify_agreement.py qualify_pcc_math.py pcc_backend.py \
   nano_qualification.py nano_device.py "$BASE/"
python -Bu "$BASE/qualify_roofline.py" "$MODEL" "$OUT/base" --long \
  --capacity "$CAP" >"$OUT/base.log" 2>&1
grep -Fx "capacity and overflow verified $CAP" "$OUT/base.log"
grep '^PASS ' "$OUT/base.log"
python -Bu "$BASE/qualify_agreement.py" "$MODEL" "$OUT/bank" --capacity "$CAP"
python -Bu "$BASE/qualify_pcc_math.py" "$MODEL" "$OUT/base" "$OUT/replay.json" \
  --capacity "$CAP"
export PCC_NANO_REFERENCE_ID="$(awk '/^profile / {print $2}' "$OUT/base.log")"
export PCC_NANO_MATH=exact PCC_NANO_MIN_TOP1=100 PCC_NANO_DRAFT_HEAD=int8-64k
export PCC_NANO_OUTPUT_LAYOUT=lookup12-index PCC_NANO_DRAFT_GRAPH=1
export PCC_NANO_DEVICE_WINDOW=1 PCC_NANO_DRAFT_SCALES="$MODEL"
export PCC_NANO_INT8_RECONSTRUCTION="$FILE"
python -Bu qualify_agreement.py "$MODEL" "$OUT/exact" --capacity "$CAP" \
  --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" \
  --long >"$OUT/exact.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/exact" "$OUT/exact.log"
export PCC_NANO_QUALIFICATION="$OUT/exact/qualification.json"
python -Bu qualify_pcc_resume.py "$MODEL" "$OUT/resume.json" --capacity "$CAP" \
  --replay-reference "$OUT/base" "$OUT/replay.json"
python -Bu qualify_capacity.py "$MODEL" "$OUT/retrieval.json" --capacity "$CAP"
```

The receipt checks the numerical comparison. Keep the original loader beside the original extension in `BASE`. The newer `WorkspaceOps` loader requires a rebuilt extension with `GraphDense`. Require the separate resume and retrieval runs to succeed as well. A 400K receipt cannot admit either larger configuration. Keep the prior executable, its original environment, receipt and store together for rollback.
