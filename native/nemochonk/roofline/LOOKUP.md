# Why a four-byte table made smaller weights faster

**Follow-up** — [Long text graphs](LONG.md) extend the same tables to sequences crossing 2,048 tokens. The measurements below preserve the earlier short-only comparison.

**PCC generated 185.01 tokens/s with assistance and 112.78 tokens/s without it.** [Full-model chart and panel](#full-model-comparison) · [Qualification](QUALIFICATION.md#direct-exponent-lookup)

A BF16 weight has a sign, seven fraction bits and eight exponent bits. Keep the sign and fraction in one byte. Many weights use the same small set of exponents. We use four bits to select an exponent and recover all eight of its original bits before multiplication.

## Where the time went

The [first decoder](PLANES.md) assigned 15 codes to consecutive exponents. The last code meant the exponent was stored separately. In a group of 128 weights, the GPU had to count the earlier exceptions to address the right byte. That needed a parallel prefix sum and a dependent load. This cost erased the benefit of reading fewer bytes for recurrent projections.

The [new encoder](lut_planes.py) assigns codes 0 through 11 to consecutive exponents. Each group gets a four-byte table for codes 12 through 15. Many unusual values can share the same table entry. A shift and mask select the byte from the table. The GPU can load that table as soon as it knows the group number.

For example, a strip with base 110 can represent 110 through 121 directly. If a group uses 0, 90, 122 and 125 as well, its four table entries hold those exponents. A code of 13 selects 90 every time it appears. The encoder tries the most frequent range first, then checks other ranges if a group has too many distinct exceptions. It rejects the layout if no range works for every group in that strip. There is no rounding fallback.

Each group now uses 128 bytes of sign and fraction, 64 bytes of selectors and four table bytes. Each strip of 1,024 rows adds one byte for its base. The previous layout used those four bytes for an offset, plus a separate exception list.

| Matrices | Dense bytes | Previous encoding, bytes | Lookup encoding, bytes |
|---|---:|---:|---:|
| 32 recurrent inputs, Q, K, V and output gate concatenated | 3,623,878,656 | 2,774,859,249 | 2,774,532,672 |
| Full output vocabulary | 1,610,612,736 | 1,233,305,912 | 1,233,125,632 |
| Total | 5,234,491,392 | 4,008,165,161 | 4,007,658,304 |

The new encoding saves **1,226,833,088 bytes** against dense and only **506,857 bytes** against the earlier encoding. The smaller change in size came with a much larger change in decoding cost. These are layout sizes for the selected matrices. The candidate retains the dense copies and uses more VRAM. The [weight budget](WEIGHTS.md) accounts separately for the rest of the model.

## Projection measurements

One RTX PRO 6000 Blackwell, four BF16 rows of 3,072 inputs. Each pair uses its own dense reference. Times are median microseconds per projection. The compact runs shown use 32 output columns per tile, four warps and the same three-accumulator order. Other settings and the individual samples are in the linked measurements.

| Projection | Dense µs | Packed µs | Time change vs dense | Output words with different bits |
|---|---:|---:|---:|---:|
| [Recurrent, prefix sum](recur286.json) | 73.091 | 74.928 | +2.5% | 0 / 18,874,368 |
| [Recurrent, lookup](recur291.json) | 73.039 | 64.783 | −11.3% | 0 / 18,874,368 |
| [Vocabulary, prefix sum](plane283.json) | 994.78 | 874.99 | −12.0% | 0 / 8,388,608 |
| [Vocabulary, lookup](lookup291.json) | 994.39 | 810.59 | −18.5% | 0 / 8,388,608 |

The [recurrent test](../qualify_qkvg_planes.py) checks all 32 matrices on eight batches and times eight rounds of eight graph replays. The [vocabulary test](../qualify_bf16_planes.py) checks eight batches and times seven rounds of ten replays. Both check every reconstructed weight and use synthetic activations. The recurrent screen preserved the first prototype's output stride. The integrated kernel writes contiguous rows of the actual output width.

## Reproducing the isolated comparison

Use a dedicated GPU in the matching SM120 environment with the native extension. From `native/nemochonk`, set `MODEL` to the pinned original checkpoint and `OUT` to a fresh absolute directory. This [benchmark patch](experiments/lookup.patch) changes only the exponent decoder and encoder in a temporary module. Run both tests sequentially.

```bash
set -euo pipefail
patch --fuzz=0 -o "$OUT/lookup_planes.py" nano_planes.py <roofline/experiments/lookup.patch
for test in bf16 qkvg; do
    sed 's/from nano_planes import/from lookup_planes import/' \
        "qualify_${test}_planes.py" >"$OUT/lookup_${test}.py"
done
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python -B "$OUT/lookup_bf16.py" "$MODEL" "$OUT/head.json" --fragments
python -B "$OUT/lookup_qkvg.py" "$MODEL" "$OUT/recurrent.json"
```

The timing programs retain failed candidates. Inspect the weight check, `changed`, `changed_logits` and `extra_mismatches`. Only a clean comparison advances to full-model qualification.

## Full-model comparison

**Lookup reached 185.01 tokens/s assisted and 112.78 without proposals.** With the same draft and graph coverage, changing the weight layout raised assisted throughput by 2.47% over the previous packed output and 3.44% over dense BF16 verification. Relative to the reconstruction reference, the combined gain was 29.6%.

![Decode rates from the reference to the lookup version, with Fast95 and Fast90 for comparison](lookup292.svg)

| Profile | Target tokens/s | Assisted tokens/s | Minimum sampled free GiB |
|---|---:|---:|---:|
| [Reconstruction reference](math267.json) | 106.55 | 142.73 | 30.446 |
| [Exact, full INT8 draft](math267.json) | 108.11 | 172.26 | 27.844 |
| [Exact, 65,536-row draft](math277.json) | 108.18 | 178.86 | 27.875 |
| [Same draft, packed output](math284.json) | 109.51 | 180.55 | 26.108 |
| [Same draft, direct lookup in both groups](math292.json) | 112.78 | 185.01 | 23.463 |

The last three profiles used **581 verification windows for 1,152 tokens** on every timed repetition. The improvement came with the same number of windows. The model still proposes with INT8, verifies with the full BF16 vocabulary and runs the original MXFP4 routed experts. The lookup version uses additional memory to retain the original fallback weights. Minimum sampled free VRAM fell by 4.41 GiB relative to the dense verifier with the same draft.

| Prompt | Prefix tokens | Packed output tokens/s | Lookup tokens/s |
|---|---:|---:|---:|
| Sailing | 28 | 168.43 | 173.76 |
| Python | 26 | 161.15 | 166.30 |
| JSON | 33 | 270.60 | 278.68 |
| French | 28 | 154.76 | 159.70 |
| Sequence | 147 | 218.83 | 225.39 |
| Long input | 3,612 | 157.27 | 157.26 |

Each row gives a median over five trials. The overall assisted rate uses the median of five pooled rates, ranging from 184.86 to 185.21 tokens/s. Each repetition generates 192 tokens on each of six prompts. Assisted prefill measured 6,660 tokens/s versus 6,699 for the earlier packed output on this panel. These changes target short decode. The [timing protocol](MATH.md#evidence-and-limits) excludes startup and prefill. Profiles used separate processes. Only the first five prompts fit the short graphs up to 2,048 positions. The long input is useful as a control for the unchanged path.

### Verification and use

All 5,760 top choices and full-score digests agreed with the reconstruction reference on common prefixes across 36 prompts. Six other prompts each checked 48 full score vectors. The checks covered rollback at four boundaries, reference state and routing, restore after interruption, grammar, JSON schema, image input and target versus speculative answers. The separate capacity run filled 400,000 positions and rejected one more. The 185.01 rate describes the six-prompt timing panel at 400K capacity. It does not describe generation at the end of a 400K context.

The candidate passed 208 CPU regression tests and lint. Run `CUDA_VISIBLE_DEVICES="" python -B -m pytest -p no:cacheprovider -q test_*.py` from the isolated candidate directory using a clean shell. An initial launcher exported the lookup settings into the baseline suite, causing 13 conflicting configuration failures. Running the suite before exporting the candidate settings resolved them. The GPU qualification used the explicit lookup settings throughout.

The PCC backend also checked whole and split input schedules separately. On both, cancelling after one token, replaying and restoring a checkpoint after five tokens reproduced the expected continuation. Token and final score digests matched the reference at corresponding boundaries. Keep the input schedule fixed. Feeding the last input token separately affected the original and candidate equally. The two schedules agreed at only two of 16 positions in that example.

[Source](../nano_lookup.py) · [Qualification and rollback](QUALIFICATION.md#direct-exponent-lookup) · [Chart generation](lookup_chart.py) · [INT8 draft on Hugging Face](https://huggingface.co/davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-int8-reconstruction/tree/501c16d85989c65290ac412263384a9a7048ecbc)

The layout is opt-in. PCC builds the extra tables locally from the original checkpoint. The INT8 download is unchanged. Run `python -B roofline/lookup_chart.py >"$OUT/lookup.svg"` from `native/nemochonk` to regenerate the chart. Its inputs are the published aggregate files and the same reference measurements. Fast95 and Fast90 are approximate alternatives shown separately. Agreement on a finite set of fixed prefixes does not establish whole-answer quality on new tasks.
