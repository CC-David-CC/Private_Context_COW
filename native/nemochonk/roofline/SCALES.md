# Storing just the scale exponent

All **38,535,168** FP32 scales across the 104 scaled projections in the pinned PCC companion were positive finite powers of two. A one-byte exponent restores each FP32 bit pattern by shifting left 23 places. The test rejects zero, negative, nonfinite and fractional-mantissa scales. The 80 short-decode matrices use 37,748,736 scales, saving 113,246,208 bytes (108 MiB) in the compact copies. This is separate from [compressing the BF16 output weights](PLANES.md).

## Same GPU settings

We kept the original matrix tiling, code addresses, number of partial sums and reduction order. All 80 matrices at one, two, three and four input rows produced identical BF16 bits with synthetic activations. Times below are microseconds per projection on an RTX PRO 6000 Blackwell. For each shape we alternated ordering, discarded two warmups and took the median of eight timings with 40 graph replays each. Each replay processes all projections of that shape in sequence.

| Matrix dimensions | Count | FP32 scale, 1 row | Byte scale, 1 row | FP32 scale, 4 rows | Byte scale, 4 rows |
|---|---:|---:|---:|---:|---:|
| 12,288 × 3,072 | 4 | 28.906 | 27.925 | 29.064 | 27.860 |
| 3,072 × 12,288 | 4 | 29.587 | 28.990 | 29.976 | 29.801 |
| 3,072 × 4,096 | 36 | 11.177 | 11.752 | 11.227 | 11.821 |
| 4,096 × 3,072 | 36 | 11.244 | 12.904 | 11.313 | 12.974 |

A count-weighted sum of four-row medians grows from 1,047.62 to 1,123.28 µs if every projection switches. Restricting the change to the eight larger matrices estimates 1,042.10 µs. This estimate ignores interactions between layers and other model work.

[Measurements](scale280.json) · [Harness](../qualify_scale8.py) · [Isolated kernel patch](experiments/scale8.patch)

## Tuning both representations

The [second run](tune287.json) tested eight tile and warp combinations per representation, shape and input length. The harness compared every candidate's output bits against the original on fixed synthetic inputs before timing. The [report](scale_report.py) enforces the full comparison grid. Times are the best median microseconds for each representation. Parentheses give output tile size and warps.

| Output × input | Rows | FP32 | Exponent byte |
|---|---:|---:|---:|
| 12,288 × 3,072 | 1 | 28.816 (32, 2) | 27.643 (32, 2) |
| 12,288 × 3,072 | 4 | 28.961 (32, 2) | 27.709 (32, 2) |
| 3,072 × 12,288 | 1 | 28.933 (128, 4) | 28.243 (32, 4) |
| 3,072 × 12,288 | 4 | 28.966 (64, 4) | 28.293 (32, 4) |
| 3,072 × 4,096 | 1 | 11.175 (128, 4) | 11.161 (32, 4) |
| 3,072 × 4,096 | 4 | 11.236 (128, 4) | 11.261 (32, 4) |
| 4,096 × 3,072 | 1 | 11.146 (128, 4) | 12.157 (32, 4) |
| 4,096 × 3,072 | 4 | 11.205 (128, 4) | 12.324 (32, 4) |

For four rows, the sum of per-shape medians times counts is 1,039.58 µs using tuned FP32 scales, 1,073.08 µs using only exponent bytes and 1,031.88 µs using bytes just for the eight largest matrices. That selective change saves 27 MiB and an estimated 7.70 µs across 80 calls. At one row the estimates are 1,034.55, 1,063.00 and 1,026.61 µs respectively, with the last number also using bytes for 3,072 × 4,096. The small difference for that shape changes sign with row count. The eight largest matrices are the main candidates for a repeat. Selection from the same timings can overstate the gain. These settings remain isolated from the qualified model.

## Reproduce the screen

Use an isolated directory and a dedicated GPU with the same dependencies, extension and verified reconstruction companion. The following commands create a temporary alternate module outside the source directory and leave the worker source unchanged. Start in `native/nemochonk`, with `OUT` an empty absolute directory.

```bash
patch -o "$OUT/scale8.py" reconstruction.py <roofline/experiments/scale8.patch
PYTHONPATH="$OUT:${PYTHONPATH:-}" python -B qualify_scale8.py "$OUT/scales.json"
PYTHONPATH="$OUT:${PYTHONPATH:-}" python -B qualify_scale8.py "$OUT/tuning.json" --tune
python -B roofline/scale_report.py "$OUT/tuning.json"
```
