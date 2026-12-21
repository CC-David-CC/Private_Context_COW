# Proposal precision with an Exact target

One RTX PRO 6000 Blackwell, SM120, 400,000 token capacity, December 21, 2026.

**A separate INT8 draft head raised decode speed from 160.25 to 172.73 tokens/s in a paired test.** Row-scaled FP8 was within 0.17 tokens/s. The difference is small enough to warrant another run before ranking the two. The other formats also beat the original BF16 proposal projection.

| Draft projection | Median tokens/s | Trial range | Tokens per verification | Additional weight MiB |
|---|---:|---:|---:|---:|
| Original BF16 | 160.25 | 160.10–160.31 | 2.043 | 0 |
| Row INT8 | 172.73 | 172.62–172.84 | 2.035 | 769 |
| Row FP8 | 172.56 | 172.42–172.66 | 2.032 | 769 |
| FP8 dot | 171.85 | 171.70–172.14 | 2.025 | 769 |
| Block Q8 | 171.93 | 171.65–172.13 | 2.039 | 816 |
| MXFP8 | 171.31 | 170.91–171.55 | 2.021 | 792 |

All 180 timed 192-token continuations matched the original reference sequences, live cache digests, hidden endpoint and final logits. The faster variants proposed slightly fewer accepted tokens per verification. Their cheaper output projections more than compensated. This test screens drafts only. The separate [math qualification](QUALIFICATION.md) applies to each execution profile.

## Prepacked run

[Download the verified INT8 file and model card](https://huggingface.co/davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-int8-reconstruction/tree/501c16d85989c65290ac412263384a9a7048ecbc) · [Weight traffic and speed limits](WEIGHTS.md)

The [separate qualification](math267.json) with the prepacked INT8 draft reached 172.26 tokens/s assisted and 108.11 without assistance. The reference was 142.73 assisted. All 5,760 common-prefix choices and full logit digests matched. The 400,000 token boundary passed. The isolated PCC backend matched the reference for both whole and split input, including cancellation and save, eviction and resume. This compares each feed schedule with the same schedule on the reference. [Splitting a prompt can change the result on both](MATH.md#where-the-exact-guarantee-stops).

An initial CPU rebuild differed in 12,950 scale values and 35,752 codes. Explicit scalar reciprocal multiplication during scale generation fixed the discrepancy. All 806,355,184 file bytes now match the original CUDA export. See the [setup](QUALIFICATION.md#prepacked-int8-draft).

## What changes

The target always keeps the original BF16 output projection. The draft alone uses the extra 262,144 by 3,072 matrix. The original MXFP4 routed experts stay in place. The [FP8 model](https://huggingface.co/davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-FP8/blob/c2d6326c0a5fc3334d218a25627ceef3fa40bc23/README.md) is a different conversion of routed experts. This screen starts from the original Mistral checkpoint and PCC reconstruction.

* Row INT8 and row FP8 use one FP32 scale per vocabulary row, with BF16 inputs and FP32 accumulation. The INT8 kernel converts signed bytes to BF16 before the dot product. Row FP8 uses E4M3.
* FP8 dot also converts the activation row to E4M3 and uses a native FP8 dot product.
* Block Q8 uses [Q8_0-style](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L254-L276) groups of 32 signed codes with FP16 scales. PCC stores separate code and scale arrays. This is a kernel experiment without GGUF compatibility testing.
* MXFP8 uses groups of 32 E4M3 codes with a power-of-two scale stored in one byte.

The block kernels reconstruct BF16 values before multiplication. Two preliminary tests used dot-product comparisons sensitive to reduction order. For the final run the harness compares decoded block weights bit for bit, then checks each dot against a float64 reference with absolute tolerance of eight FP32 epsilons times the sum of absolute products. The end-to-end token and state comparisons require exact equality throughout.

## Repeat the comparison

Use [the same six prompts and timing rules](MATH.md#evidence-and-limits). One warmup and five timed trials rotate the starting variant by prompt and repetition, reversing direction on odd repetitions. Each trial divides 1,152 tokens by the total synchronized decode seconds. All graphs and weights stay resident together. Extra MiB counts only additional codes and scales. Sampled free memory describes the combined experiment. Loading, prefill, capture and model conversion are excluded.

After [qualifying ordinary Exact](QUALIFICATION.md#run-the-checks), run from the candidate directory with the same environment and an exclusive GPU.

```bash
unset PCC_NANO_DRAFT_HEAD PCC_NANO_INT8_RECONSTRUCTION
export PCC_NANO_MATH=exact PCC_NANO_QUALIFICATION="$OUT/exact/qualification.json"
python -Bu qualify_eight_bit.py "$MODEL" "$OUT/base" "$OUT/screen.json"
python -B roofline/head_report.py "$OUT/screen.json"
python -B roofline/head_report.py roofline/draft266.json
```

[Timed records](draft266.json) · [GPU comparison](../qualify_eight_bit.py) · [Summary and coverage checks](head_report.py)
