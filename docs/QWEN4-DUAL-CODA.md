# Qwen4 dual-coda Loop qualification

The reference gate is fixed at a maximum absolute error of 0.05 and RMS error of 0.005 on every tested frontier, with equal argmax, all 248,320 logits present, and zero nonfinite values. The short fixture is 5, 123, 248069, 400. Its third token closes the thinking span. Compare both checkpoints at two and three passes with both coda banks. An independent Torch implementation applies the released BF16 adapter tensors with full-sequence causal attention and the base FP16 K/V contract. The native worker uses serial decode. A separate durability gate requires byte equality of every restored FP32 logit, identical continuations and zero prefix work.

## PCC qualification decision

On 2026-12-05 the project owner accepted the tested native PCC Loop profiles for continued integration on the strength of fork, restore and continuation reproducibility. All 16 short sibling restores, across BF16 and FP8, produced byte-identical logits and continuations with zero prefix forwards. With two passes and the universal bank, physical forks from a 2,051-token parent on each checkpoint also matched fresh PCC runs at all six tested frontiers. Both pinned serial profiles subsequently passed the BranchWrite restart check described below. [Disk restore receipts](../experimental/branching_context/evidence/runs/qwen4-native-dual-coda-recovery-20261205.json) · [Long physical-fork receipts](../experimental/branching_context/evidence/runs/qwen4-native-dual-coda-pages-20261205.json)

The independent accuracy results remain recorded per fixture. On the two long BF16 prompts with two passes and the universal bank, PCC and Torch selected the same next token at all ten tested frontiers, while their full logit vectors exceeded tolerance. The independent reference uses a full prefill for the prompt and cached processing for each appended token. [Independent logit comparisons](../experimental/branching_context/evidence/runs/qwen4-native-loop-diagnosis-20261205/measurements.json)

## Execution profile

Both target checkpoints are official Qwen4-35B-A3B SafeTensors releases. The FP8 checkpoint retains its block-scaled E4M3 routed experts. The BF16 checkpoint retains its BF16 routed experts. Loop adds the same BF16 adapter artifact to either base and applies its projections in FP32. Attention K/V uses FP16, and the indexer uses FP32.

Strata source revision `f60fcb314f0e6e58f0609fbcd1b1e83eb263e800` contains the 35B model's implementation in `engine/src/q4lite`. The published adapter has 289 BF16 tensors, 147,355,424 bytes and SHA-256 `072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2`. [Upstream implementation](https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/q4lite/q4_loop.cu) · [Adapter at the tested revision](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/blob/e41f3637798568c4e0f7844bf14c217bbbe0f69e/Qwen4-35B-A3B-Loop.safetensors)

The base profile uses one pass. Select the adapter in a separate profile with thinking enabled. The 40 physical layers supply 56 logical layers at two passes and 72 at three. Each repeated GDN or indexed-attention layer has a dedicated logical state slot. The coda starts at physical layer 28. Both the adapter digest and the pass count and bank identify a checkpoint.

On llm-60 set `CHECKPOINT` to either official checkpoint, `PLAN` to its native model plan, `BINARY` to the CUDA `strata-branch` executable, and `ADAPTER` to the downloaded SafeTensors file. Use a new profile and output directory for each test. The normal PCC profile loader, history store and checkpoint codec serve the selected profile.

```sh
python3 tools/qwen4_profile.py "$CHECKPOINT" "$PLAN" "$BINARY" "$PROFILE" \
  --revision "$(git rev-parse HEAD)" --capacity 4096 --reasoning-effort high \
  --loop-adapter "$ADAPTER" --loop-passes 2 --loop-coda universal
"$BINARY" --qwen4-logits "$CHECKPOINT" "$PLAN" "$WORK/logits.f32" \
  --loop-adapter "$ADAPTER" 2 universal 5 123 248069 400
python3 tools/test_qwen4_text_reference.py "$CHECKPOINT" "$WORK/logits.f32" 5 123 248069 400 \
  --loop-adapter "$ADAPTER" --loop-passes 2 --loop-coda universal
python3 tools/test_qwen4_loop_recovery.py "$PROFILE" "$WORK/recovery"
```

The profile pins one bank and pass count for the entire history. A stock effort-off profile omits the adapter. Loop uses serial text prefill. Greedy decode uses the serial target by default. To enable verified proposals, supply a model plan built with `--mtp-device` and add `--mtp-depth 1` or `--mtp-depth 2` to the profile command above. The closing marker applies to its own token and subsequent tokens. A hot or cold restore derives the marker from that branch's consumed history. Normal decode searches only newly appended IDs.

## Accuracy gate for interactive coding

Use an independent Torch full prefill for the prompt and cached Torch for each appended token. Torch keeps a separate cache for every logical Loop layer, feeds one appended token at a time, and computes the vocabulary row after each forward. The independently evaluated standalone prompt must also match the Torch cache's starting row byte for byte. Every native row must satisfy the maximum-error, RMS, finite-value and argmax checks above. Fresh full-history Torch reruns after an append are a separate measurement.

The native PCC worker owns inference and disk checkpoints. After an accuracy pass, a new worker loads the saved prefix, verifies zero prefix forwards and reproduces every uninterrupted row byte for byte with exactly one forward per appended token. The native checkpoint format takes the exact prefix IDs and the saved frontier as companion inputs. The cold worker computes the subsequent frontiers from the restored state.

```sh
python3 tools/test_qwen4_loop_frontiers.py "$CHECKPOINT" "$PLAN" "$WORKER" "$ADAPTER" \
    "$PREFIX_IDS" "$OUTPUT" --append 33 777 9 532 --passes 2 --coda universal
```

`PREFIX_IDS` contains whitespace-separated token IDs and `OUTPUT` names a new directory. The report records full-vocabulary errors and argmax IDs by frontier, the cold worker's prefix work, and continuation equality. A failed accuracy comparison returns a nonzero status and preserves its measurements.

## Short GPU results

On the RTX PRO 6000 Blackwell, all eight combinations matched Torch's argmax and top-five set at all four positions. BF16's largest maximum absolute error was 0.000338 and largest RMS was 0.0000564. FP8's were 0.000240 and 0.0000333. Without the adapter, all four rows on each checkpoint matched the pre-port executable byte for byte. G0 passed 58 tests, and all six CUDA regression tests passed. [Full short-fixture measurements](../experimental/branching_context/evidence/runs/qwen4-native-dual-coda-short-20261205.json)

## Fork and restart results

For each of the eight profiles, PCC forked a 67-token parent. One child consumed the closing marker and the other kept its thinking span open. After killing the native worker, a fresh worker restored both 69-token children in reverse order. All 16 restores reproduced every frontier byte with zero prefix forwards. Each child's three sampled tokens, controller state and final full logits matched uninterrupted execution. Separate native processes computed the same 32 frontiers from full history.

The two-pass payload was 95,721,428 bytes per child and the three-pass payload was 122,702,180 bytes. The first three-pass run lost its unsaved parent to the 1 GiB resident cache's eviction policy. Saving the parent before advancing either child allowed a disk restore with zero prefix work. The rerun retained the original cache budget. [Measured profiles, counters, continuation IDs and row digests](../experimental/branching_context/evidence/runs/qwen4-native-dual-coda-recovery-20261205.json)

## Independent closed-branch comparison

An independent full-sequence Torch evaluation also matched the argmax at the 69-token closed branch for all eight profiles. BF16 reached 0.002594 maximum and 0.000425 RMS error. FP8 reached 0.004202 maximum and 0.000744 RMS error. Each worker also refused a checkpoint from the other bank and one from a different pass count. The active frontier and load counters stayed intact, and neither refusal performed a forward. [Branch frontier measurements and raw codec refusals](../experimental/branching_context/evidence/runs/qwen4-native-dual-coda-branch-checks-20261205.json)

## Long BF16 routing trace

At 2,055 tokens, two passes with the universal bank reached 0.080398 maximum error and 0.015100 RMS across the 248,320 logits. At token 277, physical layer 24 on the first pass, the eighth expert was 234 in PCC and 151 in Torch. Replaying each captured router input through both implementations reproduced the decision associated with that input. The earliest difference in network depth was at physical layer 4, token 380. On those same native activations PCC selected 50 and Torch selected 29. Just one of 115,080 native input rows produced a different set in this matched-input test. The width and order of FP32 projection reductions can change the decision when the eighth and ninth expert scores are this close. [Captured decisions and matched-operand measurements](../experimental/branching_context/evidence/runs/qwen4-native-loop-diagnosis-20261205/README.md)

The standalone Torch prefix and the prefill that seeds its decode cache produced byte-identical rows for both the original fixture and a held-out 2,113-token document. Including the next four tokens in a single Torch prefill changed the original frontier by 0.080801 RMS. The continuation comparator now supports a full-prefix forward followed by individual cached token forwards. The native baseline exceeded the frozen limits on all five frontiers for each long fixture. [Frontier measurements](../experimental/branching_context/evidence/runs/qwen4-native-loop-diagnosis-20261205/measurements.json)

The layer-4 decision at token 380 accounts for 55% of the terminal RMS in a single-site substitution. Replacing it twice in fresh workers yielded identical full logits. Feeding Torch's saved operands to PCC's router for all 115,080 decisions produced zero expert-set differences and 0.0000418 RMS. The counterfactuals establish causality for this prompt. The independent accuracy gate requires a passing original, held-out and continuation comparison. [Controlled substitutions](../experimental/branching_context/evidence/runs/qwen4-native-loop-diagnosis-20261205/interventions.json)

The full 2,055-token matrix passed for stock FP8 at 0.019760 maximum and 0.003245 RMS. All eight Loop configurations exceeded at least one limit across BF16 and FP8. On FP8, two passes with the universal bank reached 0.042946 maximum and 0.008323 RMS. [All ten stock and Loop comparisons](../experimental/branching_context/evidence/runs/qwen4-native-loop-diagnosis-20261205/long-matrix.json)

## BranchWrite restart

An authenticated BranchWrite client exercised the two-pass universal Loop on both official checkpoints. On each, the client forked a greedy coding branch and a grammar-constrained sibling. The greedy branch produced 24 tokens in 24 single-token decode steps. A fresh PCC HTTP process reopened the branch, resumed it from the durable shared pool and committed the new request. The sibling kept its independent head and controller.

Strict restore executed zero prefix forwards. After deliberate checkpoint eviction, strict restore refused the missing state with zero forward work. An explicit rebuild executed 79 trunk forwards and reproduced the saved full logits, token history and controller. These tests used native serial Loop decode with MTP depth zero. [BranchWrite receipts and profile identities](../experimental/branching_context/evidence/runs/qwen4-native-dual-coda-branchwrite-20261205.json)

## Two-pass Loop with greedy MTP

The official draft module proposes up to one or two tokens. PCC runs the two-pass Loop target over the candidates and commits its accepted prefix. If the client stops or a proposal is rejected, the worker restores the accepted target row’s recurrent and indexed-attention state across all 56 logical layers. Each window starts from the thinking state of the committed branch.

On one RTX PRO 6000 Blackwell, each single-client request generated 128 tokens. Rates are median generated tokens per second across four Python coding prompts, measured from the first streamed token to the last. Each arm had a warm-up. These measurements exclude prompt processing.

| Checkpoint | MTP off | Depth 1 | Depth 2 |
|---|---:|---:|---:|
| BF16 | 63.4 | 59.8 | 49.8 |
| FP8 | 71.1 | 68.1 | 57.9 |

All four coding prompts on each checkpoint produced identical token IDs and full final logits at all three depths. In separate interrupt and restart tests on both sides of the thinking marker, each speculative profile restored the saved boundary in a fresh worker with zero target and draft prefix forwards. The next 24 generated tokens and their final full logits matched uninterrupted serial Loop. Feeding the accepted IDs directly also reproduced the complete target-and-draft checkpoint. [Measurements and state digests](../experimental/branching_context/evidence/runs/qwen4-native-two-pass-mtp-20261205.json)
