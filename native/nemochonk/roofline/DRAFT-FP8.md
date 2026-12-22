# Compact draft projections in NemoChonk

The [next experiment](DEVICE.md) keeps these graphs and changes when to request another proposal.

**The fastest tested combination used scaled FP8 projections and CUDA graph replay.** On the six-prompt panel it delivered **187.65 verified tokens/s**, up 0.74% from the previous 186.26. Packing the four matrices without the extra graphs slowed generation to 185.14 tokens/s. The [paired graph test](#separating-storage-from-launch-overhead) confirmed the direction of the improvement in all 40 trials through 131K.

## Selectable graph profile

| Six-prompt panel | Assisted tokens/s | Target-only tokens/s | Tokens per verification window | Minimum sampled free GiB |
|---|---:|---:|---:|---:|
| [Prior BF16 draft](math308.json) | 186.26 | 113.73 | 1.9828 | 21.494 |
| [Scaled FP8](math320.json) | 185.14 | 113.71 | 1.9828 | 21.449 |
| [Scaled FP8 with graphs](math329.json) | 187.65 | 113.77 | 1.9828 | 21.446 |

Each row is a separate qualification. After one warmup, each of five timed trials generated 192 tokens per prompt. Each trial pools tokens and elapsed decode time across the six prompts. The table gives the median of those five rates. The FP8 graph trial rates ranged from 187.64 to 188.01 tokens/s. The rate of draft acceptance was unchanged. The repeated measurements use one device and a fixed prompt set.

The selectable graph profile matched 5,760 of 5,760 reference token positions, all four rollback lengths and the long-context score and state checks. The qualification harness recorded 6,264 replays before the long sweep and 48 more during that sweep. It reached 400,000 occupied positions. This last check measures correctness. We did not time the graph variant against the dense control at 400K. The cancellation and checkpoint replay matched the independent PCC reference with identical input boundaries.

The graph option requires its own qualification and store. The previous profiles remain available. No service defaults changed.

[Graph implementation](../nano_draft_graphs.py) · [Setup, verification and rollback](QUALIFICATION.md#replaying-the-live-draft-projections)

## Weight storage in isolation

**Packing only the two feed-forward matrices was slightly faster at every tested length.** It won 40 of 48 pairs and raised pooled throughput from 176.22 to 176.52 verified tokens/s (+0.17%). Packing only the two attention matrices lost all 48 pairs. Packing all four won twice, with 175.39 tokens/s pooled (−0.47%). The [rotating microbenchmark](LAYOUTS.md) saved 35.8% of the projection time. Those savings did not carry through to end-to-end generation with the same four matrices.

## Paired storage results

![Paired effects of changing the draft weight storage](compare327.svg)

| Prefix | Dense | Attention | FFN | Both | Both vs dense | Wins |
|---:|---:|---:|---:|---:|---:|---:|
| 2,046 | 187.64 | 185.93 | 188.08 | 186.38 | -0.67% | 1/8 |
| 4,096 | 197.81 | 195.91 | 198.14 | 196.35 | -0.75% | 0/8 |
| 32,768 | 172.45 | 170.69 | 172.89 | 171.32 | -0.66% | 0/8 |
| 131,072 | 201.96 | 200.31 | 202.34 | 201.12 | -0.41% | 1/8 |
| 262,144 | 142.12 | 141.50 | 142.31 | 141.70 | -0.28% | 0/8 |
| 399,968 | 170.72 | 169.97 | 171.03 | 170.28 | -0.26% | 0/8 |

[Aggregate timings](compare327.json) · [Offline chart generator](draft_report.py) · [Reproduce the experiment](QUALIFICATION.md#compact-draft-projections)

Rates are medians in verified tokens/s. The change column and chart show the median of the eight **paired** relative changes at each prefix. The win column compares the combined layout to the BF16 control. Pooled throughput divides all 1,536 timed tokens per variant by their combined generation time. The figures cover one device and one synthetic sequence per length. The 0.17% advantage needs replication on other workloads.

All 167 reference proposals and their hidden rows agreed in the three alternative warmups. Every timed run matched the control on outputs, window counts and final state. The lowest sampled free memory was 15.72 GiB with both copies and the comparison snapshots resident. That leaves 7.72 GiB above the 8 GiB reserve in this single-session test.

## How the test works

The [isolated screen](LAYOUTS.md) gave a different answer with warm weights and with rotating allocations. This test puts the real draft back between full target verification passes on one RTX PRO 6000 Blackwell, with MTP, the 65,536-row INT8 draft output head, Exact target verification and the [expanded index](EXPANDED.md). There is one active sequence and 400,000 tokens of capacity.

The draft's query and attention output projections run against the live prefix. Its two shared expert matrices run in the captured feed-forward graph on the accelerated path. [The installer](../nano_draft_fp8.py) uses the original FP32 scale for each group of 32 and refuses any change to the BF16 weight bits on expansion. These four matrices contain 50,331,648 values. Their 96 MiB BF16 representation stays resident. The alternate copy adds 48 MiB of FP8 codes and 6 MiB of FP32 scales. The target and draft output heads remain unchanged.

[The paired test](../qualify_draft_fp8.py) selects the dense path, compact attention, compact feed-forward (FFN) or both inside the same model. It restores the same prefix before every decode. Each configuration gets one untimed warmup and eight timed trials of 32 verified tokens per length. Each appears twice in every timing slot. Restore, prompt processing and state comparisons are outside the timer. The timer includes rebuilding any expanded index keys needed for the first window.

The warmup checks individual draft proposals and hidden states. Every trial checks generated token IDs, window counts, final scores, target hidden states and canonical target and draft state against the dense control. The synthetic prompt at each length continues the same numbered list. These repetitions measure timing variation on that sequence. They cannot establish performance on unrelated conversations.

## PCC restore with compact weights alone

The 50K restore measurements in this section use scaled FP8 without the additional projection graphs.

All 5,760 reference positions matched across 36 prompts. All four rollback boundaries matched. The full qualification reached 400,000 tokens and passed the reference score and state checks. The PCC cancellation, replay and restore digests matched the previously saved reference for each feed schedule. The reference itself can produce different answers when the same input is split across two calls. Keep prompt boundaries fixed for any comparison.

The [PCC request benchmark](resume327.json) used the all-four profile with a 50,000-token total input and a 192-token answer. For the second case, the snapshot covers 49,974 tokens and the question adds another 26. Each cell reports the median across three runs. The model remained loaded and the OS could cache the checkpoint file.

| Added tokens | Start | First token, s | Decode tokens/s | Last token, s | Request complete, s | Effective tokens/s |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Fresh prefix | 6.405 | 156.33 | 7.621 | 7.800 | 24.62 |
| 0 | Resident snapshot | 0.181 | 156.43 | 1.396 | 1.585 | 121.12 |
| 0 | Checkpoint file | 0.763 | 156.43 | 1.978 | 2.167 | 88.61 |
| 26 | Fresh prefix | 6.457 | 153.94 | 7.695 | 7.893 | 24.33 |
| 26 | Resident snapshot | 0.217 | 154.15 | 1.450 | 1.658 | 115.79 |
| 26 | Checkpoint file | 0.795 | 154.17 | 2.029 | 2.219 | 86.51 |

All 18 requests matched their uncached references on tokens, final scores and window counts. None of the 12 restores repeated any prefix tokens. The 50K checkpoint used 352,312,068 bytes. The packed matrices remain part of the loaded model and take no space in that checkpoint. These tests qualify the all-four draft. Selecting only the FFN matrices in the paired benchmark is an experimental control. It does not have an independent serving receipt.

## Why the capture order matters

Two initial paired runs ended in a CUDA illegal memory access while crossing 2,048 tokens. Both tried to build a second FFN graph after the target graphs were already installed. Synchronizing each operation localized the failure to the preceding target graph replay, before sparse attention entered its ranker. It also occurred on a target-only step. All timings from the failed attempts are excluded.

The working harness captures the two draft variants together **before** the target lookup graphs, keeps the graph inputs alive and verifies every acceptance length at each prefix. This is an observed order dependency. The underlying CUDA allocation or driver cause is unresolved. The regular candidate loads just one draft variant at initialization. Avoid adding graph captures to a running model.

## Separating storage from launch overhead

[The follow-up harness](../qualify_draft_graphs.py) uses a second pair of CUDA graphs to replay fixed-shape draft work around live attention. It captures key, value, index key and query projections from the accelerated draft's input buffer, then separately projects the attended output. The graph path requires the matching input buffer and one active row. Cache-only writes and other inputs continue through the existing driver. The live attention selection and KV cache still depend on the actual prefix.

The graph comparison uses the same 32-token timing protocol, on a separate model load. The prompt sequence adds a stop at 50,000 and ends at 131,072. Compare the four columns within each row. The 131K prompt in this run includes the additional question inserted at 50K. The script counts projection replays and checks they match all the draft proposals.

![Paired changes after capturing the draft projections](graphs328.svg)

| Prefix | BF16 | FP8 | BF16 graph | FP8 graph | FP8 graph vs BF16 | Wins |
|---:|---:|---:|---:|---:|---:|---:|
| 2,046 | 187.03 | 185.78 | 188.45 | 189.18 | +1.14% | 8/8 |
| 4,096 | 197.38 | 195.88 | 198.82 | 199.68 | +1.16% | 8/8 |
| 32,768 | 172.24 | 171.02 | 173.02 | 173.73 | +0.88% | 8/8 |
| 50,000 | 116.15 | 115.58 | 116.37 | 116.70 | +0.48% | 8/8 |
| 131,072 | 157.58 | 156.89 | 158.42 | 158.90 | +0.85% | 8/8 |

[Graph samples](graphs328.json). The FP8 graph won all 40 pairs against the original BF16 draft. Across 1,280 tokens in each arm, the baseline achieved 160.31 tokens/s, FP8 alone 159.40, the BF16 graph 161.15 and the FP8 graph **161.72** (+0.88% against the baseline). All 147 reference proposal tokens and hidden rows agreed across variants. The graph effect was larger than the incremental benefit of changing storage within the captured path. We only measured this four-way comparison through 131,072 tokens.
