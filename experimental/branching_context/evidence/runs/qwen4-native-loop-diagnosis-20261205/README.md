# BF16 dual-coda routing trace

The 2,055-token synthetic fixture uses two passes and the universal bank. Positions, physical layers and logical slots in the files are zero-based. Slots 0–27 cover the first pass, slots 28–43 repeat physical layers 12–27, and slots 44–55 cover the coda. The checkpoint contains BF16 parameters. The numerical comparison uses FP32 activations, FP16 attention K/V and the full vocabulary.

`decisions.npz` contains both engines' eight selected expert IDs in selection order, with shape (56, 2055, 8). The arrays are named `native_experts` and `torch_experts`. The corresponding `*_qsa_visible` arrays store selected attention cells for all 14 indexed-attention slots in `qsa_slots` order. Unpack the last axis with little-endian bit order and take the first 2,055 cells. Four consecutive selected cells form a complete block. The final incomplete block retains its individually visible cells. Each archive field uses an integer dtype and loads with `allow_pickle=False`.

`measurements.json` contains the checkpoint and fixture hashes, residual comparisons at the core and coda boundaries, the four selection-mask differences, matched-operand router measurements, and the five independent frontiers for each fixture. Each router comparison tests both the projection and the selection independently. The native projection and selector reproduced the native capture on all 115,080 saved operands. The independent comparator uses the official Torch gate's linear, softmax and top-k operations on those same operands. The eight experts' membership is compared irrespective of order.

To reproduce the diagnostic taps, apply `capture.patch` in a disposable checkout of the native source revision listed in the report and rebuild the usual CUDA `strata-branch` target. The patch also instruments the pinned independent Torch test. Supply the official checkpoint, its prepared n-gram plan, and the released Loop adapter. The exact source fixture consists of the first 2,051 IDs of the repeated sequence below, followed by `924 541 18 248044`.

```text
5 123 123 248044 88 248044 1045 248319 2096 400 493
```

Set `PCC_TRACE_OUT` to an empty directory for the native capture. Run `strata-branch --qwen4-logits MODEL PLAN baseline.f32 --last --loop-adapter ADAPTER 2 universal` followed by the input IDs. For the independent capture, set `PCC_TRACE_OUT` to a new, nonexistent directory and run `python3 tools/test_qwen4_text_reference.py MODEL baseline.f32 --last --loop-adapter ADAPTER` followed by the same input IDs. The comparator writes its trace and returns a failed numerical gate on this fixture.

For a single-site route intervention, write one line of the form `membership SLOT SLOT POSITION POSITION TORCH_TRACE_DIRECTORY` to a file. Set `PCC_INTERVENTION` to its path for a new native run. The probe checks expert-set membership and replaces the eight IDs and their associated weights at the requested site if the sets differ. With a range of slots or positions, the check uses the live trajectory after earlier substitutions. The release worker has no trace reader.

The continuation check uses the released independent test's `--decode-tail 4` option with the four fixture suffix IDs appended to the command. Supply five consecutive native FP32 rows in one file and add `--save-reference NEW_FILE` to retain Torch's rows. The prefix and suffix go through the same logical layer cache. Each subsequent row gets its own attention query and vocabulary projection.

Appending four tokens changed the number of rows routed to expert 203 in layer 0 from one to two. On the common token at position 1, the independent expert's down projection then differed by up to 4.47e-8. Expert 11 exhibited the same change in row count at position 2,052. The attention result, expert input, router scores, weights and selected experts were identical across the entire common prefix in that layer. Later layers amplified these initially small differences.

Two native diagnostic builds split the router dot product into contiguous partial sums of 256 or 416 elements. Torch's matrix multiplication profiler showed eight partitions for the original shape and five for the held-out shape. Each candidate used a single fixed segment width on both fixtures. Both missed the frozen gate. A separate matched-input test changed the rounding of gated-residual pre-mix and injection operations. With the split multiplication and addition and precise CUDA math, both operations exactly reproduced Torch on the captured operands at layers 4 and 24. The end-to-end arithmetic gate is still open.
