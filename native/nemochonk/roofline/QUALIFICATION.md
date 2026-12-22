# Qualifying a Nano math profile

The commands below use 400,000 positions by default. For a separate
800,000 or 1,048,576 position Exact run use the [capacity protocol](CAPACITY.md).

This is an opt-in research build for the SM120 reconstruction path. The installed reference is the [PCC reconstruction beta](../README.md#optional-nano-reconstruction-beta) at `994fb471c8873f59a78231a32f5fbe5557a71994`. Its model, tokenizer, companion, extension and environment must remain fixed for a comparison. Keep the old build and its store together. See the [measured results](MATH.md).

## Contracts

| PCC_NANO_MATH | Arithmetic | Admission test |
|---|---|---|
| Unset | Existing reconstruction path | Existing runtime checks |
| exact | Original numerical reductions with reordered storage and extra graph captures | All 5,760 top choices and every full vocabulary logit digest must match. Also compare reference state, routing and generated sequences. |
| fast95 | Row-scaled INT8 output head for the target and accelerated draft | At least 5,472 of 5,760 common-prefix top choices |
| fast90 | Fast95 plus row-scaled INT8 recurrent attention input projections | At least 5,184 of 5,760 common-prefix top choices |

Both fast modes convert selected weights once at load time. A row's largest absolute weight maps to magnitude 127. A zero row uses scale one. The kernel loads signed bytes, converts them to BF16, accumulates into FP32, then applies the row scale. The normalized attention input, expert weights and KV format retain their existing representations. The fast draft proposes tokens. The matching fast target decides which tokens to commit. The exact reference does **not** run in the background during fast generation.

All three profiles must pass four forced rollback boundaries, same-profile save and restore, cross-profile refusal, abort and replay, schema-constrained tool output, grammar, a synthetic image, ordinary versus assisted greedy token equality, and the 400,000-token boundary including rejection at capacity. There is no switch to a weaker mode on failure. The tested tool exercise generates a structured call without executing a tool.

Agreement measures the most likely next token given the **same preceding tokens**. The harness always feeds the reference choice back, including after disagreement. A single changed token can send a live answer in a different direction. A passing fast profile has no per-request accuracy, KL or checkpoint equality promise relative to the reference. Exact means matching the installed runner with the same input boundaries on the stated checks. This finite panel cannot guarantee behavior on every future input.

## Run the checks

Use an exclusive GPU, the beta dependencies and a fresh private working directory. Ensure the original four shards and verified companion are present. Build the identical native extension for both trees or copy your verified local build into both. Install no artifacts into a running worker. The following Bash commands start in the candidate's `native/nemochonk`. `BASE` is an absolute path to a separate disposable copy of the same directory at the reference revision, with its sibling `native/structured` available. Define `MODEL` and `PCC_NANO_RECONSTRUCTION` as absolute paths.

```bash
set -euo pipefail
umask 077
OUT="$(mktemp -d)"
unset PCC_NANO_DEVICE_WINDOW PCC_NANO_MATH PCC_NANO_MIN_TOP1 PCC_NANO_QUALIFICATION PCC_NANO_REFERENCE_ID PCC_NANO_DRAFT_HEAD PCC_NANO_INT8_RECONSTRUCTION PCC_NANO_OUTPUT_LAYOUT PCC_NANO_DRAFT_SCALES PCC_NANO_DRAFT_GRAPH
cp qualify_roofline.py qualify_agreement.py nano_qualification.py nano_device.py "$BASE/"
python -Bu "$BASE/qualify_roofline.py" "$MODEL" "$OUT/base" --long >"$OUT/base.log" 2>&1
python -Bu "$BASE/qualify_agreement.py" "$MODEL" "$OUT/bank" >"$OUT/bank.log" 2>&1
grep '^PASS 66 ' "$OUT/base.log"
grep '^PASS None$' "$OUT/bank.log"
export PCC_NANO_REFERENCE_ID="$(awk '/^profile / {print $2}' "$OUT/base.log")"
grep -F "loaded $PCC_NANO_REFERENCE_ID " "$OUT/bank.log"

for mode in exact fast95 fast90; do
    PCC_NANO_MATH="$mode" python -Bu qualify_agreement.py "$MODEL" "$OUT/$mode" \
        --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
        >"$OUT/$mode.log" 2>&1
    python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/$mode" "$OUT/$mode.log"
done
python -B roofline/math_report.py "$OUT/base" "$OUT/bank/agreement.json" \
    "$OUT/exact" "$OUT/fast95" "$OUT/fast90" >"$OUT/math.json"
python -B roofline/math_chart.py "$OUT/math.json" >"$OUT/math.svg"
```

The collector recomputes agreement from the raw token choices, compares prompt hashes, checks the run log through the last context boundary and requires a successful exit marker. It creates `qualification.json` once. A short run or an incomplete log cannot qualify. Protect local logs, token traces, images and checkpoints. The report exports only numerical summaries, profiles and test names.

## Optional INT8 proposals under Exact

The D8 experiment allocates a private INT8 output head for the draft. Its target has no access to those weights. The target verifies proposed tokens before commit. Require the usual full Exact panel, a separate receipt, MTP and a fresh store. Run the following additional check after the three comparisons above.

```bash
PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8 python -Bu qualify_agreement.py \
    "$MODEL" "$OUT/draft8" --reference "$OUT/bank/agreement.json" \
    --state-reference "$OUT/base" --long >"$OUT/draft8.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/draft8" "$OUT/draft8.log"
python -B roofline/math_report.py "$OUT/base" "$OUT/bank/agreement.json" \
    "$OUT/exact" "$OUT/fast95" "$OUT/fast90" --draft8 "$OUT/draft8" >"$OUT/combined.json"
python -B roofline/math_chart.py "$OUT/combined.json" >"$OUT/combined.svg"
```

## Prepacked INT8 draft

Use the [PCC INT8 companion](https://huggingface.co/davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-int8-reconstruction/tree/501c16d85989c65290ac412263384a9a7048ecbc) or recreate the file locally. The [exporter](../pack_int8_draft.py) checks shard four of the original checkpoint and converts its BF16 output weight for proposals only. It refuses to overwrite a file or publish a different digest. CPU and CUDA builds gave identical bytes. CPU scale calculation uses multiplication by the FP32 reciprocal of 127 to match CUDA. Building in memory took about 10 ms on this GPU in the [six-way comparison](EIGHT_BIT.md). A download makes the exact proposal bytes portable and can take longer to load.

Use the [reference bank above](#run-the-checks) and a fresh output directory. For a downloaded file, set `FILE` to its absolute path and skip the export command.

```bash
FILE="$OUT/draft-int8.safetensors"
python -B pack_int8_draft.py "$MODEL" "$FILE" --device cpu
echo "a329d137d29fec539f7caba6b2a70c95c70842d6e8beee76c79d2ff688be1738  $FILE" | sha256sum -c -
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8 PCC_NANO_MIN_TOP1=100
export PCC_NANO_INT8_RECONSTRUCTION="$FILE"
python -Bu qualify_agreement.py "$MODEL" "$OUT/bundled" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/bundled.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/bundled" "$OUT/bundled.log"
export PCC_NANO_QUALIFICATION="$OUT/bundled/qualification.json"
python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-bundled.json"
```

Compare the last file with the independently generated reference result below. Use an empty store with MTP and keep the four environment choices and receipt set. Unset `PCC_NANO_INT8_RECONSTRUCTION` for any other profile. The path selects a separate fingerprint with the expected digest and loader source. This version also changes the locally generated D8 fingerprint. Requalify it separately and keep old stores on their original builds.

## Smaller proposal vocabulary

The [paired screen](SHORTLIST.md) led to a separate `int8-64k` choice. Use the same verified INT8 file, full reference bank and trusted reference ID. Keep the receipt and store separate even when the output agrees. This changes the accelerated single-row text proposals. Grammar, visual and other ineligible draft calls retain the existing path. Verification and ordinary decoding always use the full vocabulary.

```bash
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8-64k PCC_NANO_MIN_TOP1=100
export PCC_NANO_INT8_RECONSTRUCTION="$FILE"
unset PCC_NANO_QUALIFICATION
python -Bu qualify_agreement.py "$MODEL" "$OUT/short" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/short.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/short" "$OUT/short.log"
export PCC_NANO_QUALIFICATION="$OUT/short/qualification.json"
python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-short.json"
cmp "$OUT/pcc.json" "$OUT/pcc-short.json"
```

Generate `$OUT/pcc.json` first using the reference command under [backend replay](#replaying-a-split-prompt-and-testing-alternative-proposals). Use the short profile only after the checks pass. Select a new store, retain the prior source tree and revert by restoring its environment and store together. Unset both draft variables when returning to ordinary Exact.

## Optional BF16 output layout

Use the [arithmetic test](PLANES.md) on an isolated SM120 host first. Packed output requires the smaller proposal vocabulary. The worker retains the dense target for larger inputs and other routes. It builds the extra representation from the existing BF16 output layer on CPU and creates private graphs on the GPU. The new layout increases resident memory and startup time. At initialization the worker checks the unpacked weight bits and a four-row projection against the local dense calculation. A failure stops the candidate. Always run full qualification too.

Set `FILE` and create the reference records as described above. Use distinct stores for different numerical profiles.

```bash
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8-64k PCC_NANO_MIN_TOP1=100
export PCC_NANO_INT8_RECONSTRUCTION="$FILE" PCC_NANO_OUTPUT_LAYOUT=planes12
unset PCC_NANO_QUALIFICATION
python -Bu qualify_agreement.py "$MODEL" "$OUT/planes" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/planes.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/planes" "$OUT/planes.log"
export PCC_NANO_QUALIFICATION="$OUT/planes/qualification.json"
python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-planes.json"
cmp "$OUT/pcc.json" "$OUT/pcc-planes.json"
```

Unset `PCC_NANO_OUTPUT_LAYOUT` for every earlier experiment. Return to a previous build only with its original receipt, environment and store.

## Direct exponent lookup

The [lookup layout](LOOKUP.md) applies to both the output vocabulary and the 32 recurrent input projections. It creates a dedicated set of short graphs. The accelerated proposal uses the small INT8 view. Each graph still evaluates all 262,144 target scores. For long prompts, visual input and paths outside the eligible graphs, the original weights remain available. Build the graphs on a fresh workspace. Loading includes CPU packing, device allocation and exact comparisons of every reconstructed weight and sample projection. A failure invalidates the candidate.

Use the same `FILE`, `PCC_NANO_RECONSTRUCTION`, trusted reference ID and baseline outputs as above. Generate `$OUT/pcc.json` using the reference procedure below first. Keep each output directory private and unique.

```bash
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8-64k PCC_NANO_MIN_TOP1=100
export PCC_NANO_INT8_RECONSTRUCTION="$FILE" PCC_NANO_OUTPUT_LAYOUT=lookup12
unset PCC_NANO_QUALIFICATION
python -Bu qualify_agreement.py "$MODEL" "$OUT/lookup" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/lookup.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/lookup" "$OUT/lookup.log"
export PCC_NANO_QUALIFICATION="$OUT/lookup/qualification.json"
python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-lookup.json"
cmp "$OUT/pcc.json" "$OUT/pcc-lookup.json"
python -B roofline/math_report.py "$OUT/base" "$OUT/bank/agreement.json" \
    "$OUT/exact" "$OUT/fast95" "$OUT/fast90" --draft8 "$OUT/lookup" >"$OUT/lookup.json"
```

Use MTP and a new store with the matching receipt. Unset `PCC_NANO_OUTPUT_LAYOUT` and restore the previous code, configuration, receipt and store together to roll back. The `planes12` and `lookup12` receipts have distinct identities. For CPU regression tests use a clean shell without candidate settings.

## Extending lookup to long text

`PCC_NANO_OUTPUT_LAYOUT=lookup12-long` reuses the same projections in the segmented [long text graphs](LONG.md). It requires Exact with the short INT8 draft and MTP. Keep the original short layout available with its own store. The new graph code and option participate in a separate execution fingerprint.

Use the same `FILE`, `PCC_NANO_RECONSTRUCTION`, trusted reference ID and baseline outputs as above. Generate the reference `$OUT/pcc.json` first. Use an isolated GPU, a fresh directory and the same pinned dependencies. Check for a successful exit at each step.

```bash
set -euo pipefail
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8-64k PCC_NANO_MIN_TOP1=100
export PCC_NANO_INT8_RECONSTRUCTION="$FILE" PCC_NANO_OUTPUT_LAYOUT=lookup12-long
unset PCC_NANO_QUALIFICATION
python -Bu qualify_agreement.py "$MODEL" "$OUT/long" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/long.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/long" "$OUT/long.log"
export PCC_NANO_QUALIFICATION="$OUT/long/qualification.json"
python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-long.json"
cmp "$OUT/pcc.json" "$OUT/pcc-long.json"
python -B roofline/math_report.py "$OUT/base" "$OUT/bank/agreement.json" \
    "$OUT/exact" "$OUT/fast95" "$OUT/fast90" --draft8 "$OUT/long" >"$OUT/math-long.json"
python -Bu qualify_long_lookup.py "$MODEL" "$OUT/paired.json"
python -B roofline/long_report.py "$OUT/paired.json"
python -B roofline/long_report.py "$OUT/paired.json" --svg >"$OUT/paired.svg"
```

The paired experiment temporarily selects between two sets of CUDA graphs on an exclusive scratch model. Never attach this test to a serving process. Use a new store for the extended layout. For rollback, restore the previous source, environment, qualification record and store together.

## Expanded index keys

`PCC_NANO_OUTPUT_LAYOUT=lookup12-index` requires Exact, MTP, the INT8 64K draft, highest FP32 matmul precision and capacity at least 131,072. It adds derived FP32 index buffers for long text. The dense visual path and wide prefill stay available. This is an opt-in research profile. [Measured results and limits](EXPANDED.md) include small regressions on shorter inputs.

Follow the long text prerequisites above, including the original reference bank and PCC reference. Use a private new store, separate receipt, exclusive GPU and fresh output paths. Keep at least 10 GB of free disk for scratch and prepare the same runtime, original model and verified companions.

```bash
set -euo pipefail
umask 077
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8-64k PCC_NANO_MIN_TOP1=100
export PCC_NANO_INT8_RECONSTRUCTION="$FILE" PCC_NANO_OUTPUT_LAYOUT=lookup12-index
unset PCC_NANO_QUALIFICATION
python -Bu qualify_agreement.py "$MODEL" "$OUT/index" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/index.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/index" "$OUT/index.log"
export PCC_NANO_QUALIFICATION="$OUT/index/qualification.json"
python -B roofline/math_report.py "$OUT/base" "$OUT/bank/agreement.json" \
    "$OUT/exact" "$OUT/fast95" "$OUT/fast90" --draft8 "$OUT/index" >"$OUT/math-index.json"
python -Bu qualify_expanded.py "$MODEL" "$OUT/compare.json"
python -B roofline/long_report.py "$OUT/compare.json" --expanded
python -B roofline/long_report.py "$OUT/compare.json" --expanded --svg >"$OUT/compare.svg"
python -Bu qualify_pcc_resume.py "$MODEL" "$OUT/resume-index.json" \
    --positions 131072 --replay-reference "$OUT/base" "$OUT/pcc.json"
python -B roofline/resume_report.py "$OUT/resume-index.json"
```

The comparison temporarily swaps the long graph sparse blocks on its own model. Never run this harness on a serving instance. Selecting the original profile again requires its original receipt and store. Prior profile fingerprints remain separate. Expanded scratch is omitted from checkpoints.

## Compact draft projections

The optional `PCC_NANO_DRAFT_SCALES` setting points to the same absolute directory as `MODEL`. Use a read-only, pinned release. The four draft matrices reuse their original FP32 scales. The installer checks that the decoded BF16 values match the live draft bit for bit, tiles the codes and scales, then captures the draft graph. No extra checkpoint download is required. The target, INT8 proposal head, KV representation and wire format are unchanged. The new execution identity requires a new receipt and store.

Run the [expanded index prerequisites](#expanded-index-keys) first and retain the independent reference from [the PCC replay](#replaying-a-split-prompt-and-testing-alternative-proposals). The following commands run in a disposable workspace with one exclusive GPU. Use fresh file names. The final paired benchmark intentionally switches implementation paths within a private model. It takes no live traffic.

```bash
set -euo pipefail
umask 077
export PCC_NANO_MATH=exact PCC_NANO_DRAFT_HEAD=int8-64k PCC_NANO_MIN_TOP1=100
export PCC_NANO_OUTPUT_LAYOUT=lookup12-index PCC_NANO_INT8_RECONSTRUCTION="$FILE"
export PCC_NANO_DRAFT_SCALES="$MODEL"
unset PCC_NANO_QUALIFICATION PCC_NANO_DRAFT_GRAPH
python -Bu qualify_agreement.py "$MODEL" "$OUT/draft-fp8" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/draft-fp8.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/draft-fp8" "$OUT/draft-fp8.log"
export PCC_NANO_QUALIFICATION="$OUT/draft-fp8/qualification.json"
python -B roofline/math_report.py "$OUT/base" "$OUT/bank/agreement.json" \
    "$OUT/exact" "$OUT/fast95" "$OUT/fast90" --draft8 "$OUT/draft-fp8" >"$OUT/math-draft-fp8.json"
python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-draft-fp8.json"
cmp "$OUT/pcc.json" "$OUT/pcc-draft-fp8.json"
python -Bu qualify_draft_fp8.py "$MODEL" "$OUT/pairs.json" --resume "$OUT/resume-draft-fp8.json"
python -B roofline/draft_report.py "$OUT/pairs.json"
python -B roofline/draft_report.py "$OUT/pairs.json" --svg >"$OUT/pairs.svg"
python -B roofline/resume_report.py "$OUT/resume-draft-fp8.json"

# Separate private process. Test capture overhead against both weight layouts.
python -Bu qualify_draft_graphs.py "$MODEL" "$OUT/draft-graphs.json"
python -B roofline/draft_report.py "$OUT/draft-graphs.json" --graphs
python -B roofline/draft_report.py "$OUT/draft-graphs.json" --graphs --svg >"$OUT/draft-graphs.svg"
```

Capture both controls during draft construction, before the target lookup graphs. Adding a control after model initialization caused a failed replay in two trials. [Measurements, limits and capture order](DRAFT-FP8.md).

For rollback, unset `PCC_NANO_DRAFT_SCALES` and select the previous executable, matching qualification and original store. Existing expanded-index checkpoints retain their own identity. Keep token traces and the original PCC replay private.

### Replaying the live draft projections

Run the compact prerequisite checks first. Select `PCC_NANO_DRAFT_GRAPH=1` for the FP8 graph variant. It binds the additional source file and mode into a distinct execution identity. It uses the same model and scales, keeps rank selection live, and skips projection replay for cache-only writes and nonaccelerated inputs. Draft graph preparation must complete before the target graph bank is built. The benchmark scripts above build their own controls and require this option to be unset.

```bash
set -euo pipefail
umask 077
export PCC_NANO_DRAFT_GRAPH=1
unset PCC_NANO_QUALIFICATION
python -Bu qualify_agreement.py "$MODEL" "$OUT/draft-graph" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/draft-graph.log" 2>&1
grep -E 'draft graph calls|additional long draft calls|^PASS' "$OUT/draft-graph.log"
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/draft-graph" "$OUT/draft-graph.log"
export PCC_NANO_QUALIFICATION="$OUT/draft-graph/qualification.json"
python -B roofline/math_report.py "$OUT/base" "$OUT/bank/agreement.json" \
    "$OUT/exact" "$OUT/fast95" "$OUT/fast90" --draft8 "$OUT/draft-graph" >"$OUT/math-draft-graph.json"
python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-draft-graph.json"
cmp "$OUT/pcc.json" "$OUT/pcc-draft-graph.json"
```

Use a fresh store for this profile. For rollback, unset `PCC_NANO_DRAFT_GRAPH` and restore the matching source, settings, qualification and store. Unset `PCC_NANO_DRAFT_SCALES` as well to return to the original BF16 draft. Leave both variables unset for other comparisons.

## Selecting a profile

Keep the trusted reference ID in operator configuration, independent of the candidate receipt. Select the receipt for the exact mode being launched. The existing PCC backend checks this pair against its computed execution fingerprint before constructing the model. The fingerprint covers the mode, weights, capacity, GPU model, driver, numerics and runtime files. A changed execution requires a new qualification. A receipt is locally trusted test evidence with a corruption check. Protect it like the executable. The low-level model constructor and isolated benchmark entry points are for development.

For an isolated local instance with a configured PCC service key, use a new empty store and the same environment as the benchmark.

```bash
export PCC_NANO_MATH=exact
export PCC_NANO_QUALIFICATION="$OUT/$PCC_NANO_MATH/qualification.json"
python server.py "$MODEL" strata-humming "$OUT/store-$PCC_NANO_MATH" \
    --conversation --mtp --capacity 400000 --port 8765
```

Set `PCC_NANO_MIN_TOP1` to 90, 95 or 100 to tighten admission independently of the kernel choice. For example, `fast90` with `PCC_NANO_MIN_TOP1=95` must clear 95% on the same bank. A lower policy cannot weaken a mode's own contract. The 100 setting always requires Exact. The report lists the fastest qualified speculative mode per threshold. Selection remains explicit.

For Exact with D8, use `PCC_NANO_MATH=exact`, `PCC_NANO_DRAFT_HEAD=int8`, `PCC_NANO_MIN_TOP1=100`, `PCC_NANO_QUALIFICATION="$OUT/draft8/qualification.json"` and a distinct directory such as `"$OUT/store-draft8"`. Omit the draft-head setting for ordinary Exact and for both fast profiles.

The selection applies to a worker for its lifetime. Keep each store with its own executable and execution profile. Rebuild prefixes from authoritative inputs if changing profiles. Roll back by selecting the retained reference build and matching store with math settings unset. Merely unsetting the flag in a new source tree does not recover an old source fingerprint. No wire, API, price or billing changes are required.

## Replaying a split prompt and testing alternative proposals

Run from the candidate directory with the paths used above. The replay uses the PCC backend inside a disposable directory. It opens no network listener. The script exercises a one-part feed and a two-part feed independently before recording private digests for the candidate. Retain the reference and candidate files in separate directories.

```bash
cp qualify_pcc_math.py "$BASE/"
unset PCC_NANO_DEVICE_WINDOW PCC_NANO_MATH PCC_NANO_MIN_TOP1 PCC_NANO_QUALIFICATION PCC_NANO_DRAFT_HEAD PCC_NANO_INT8_RECONSTRUCTION PCC_NANO_OUTPUT_LAYOUT PCC_NANO_DRAFT_SCALES PCC_NANO_DRAFT_GRAPH
python -Bu "$BASE/qualify_pcc_math.py" "$MODEL" "$OUT/base" "$OUT/pcc.json"
export PCC_NANO_MATH=exact PCC_NANO_MIN_TOP1=100
export PCC_NANO_QUALIFICATION="$OUT/exact/qualification.json"
python -Bu qualify_proposals.py "$MODEL" "$OUT/base" "$OUT/pcc.json" "$OUT/proposals.json"
python -B roofline/prop_report.py "$OUT/proposals.json"

# After qualifying the optional D8 run, compare its backend against the same schedules.
PCC_NANO_DRAFT_HEAD=int8 PCC_NANO_QUALIFICATION="$OUT/draft8/qualification.json" \
    python -Bu qualify_pcc_math.py "$MODEL" "$OUT/base" "$OUT/pcc-draft8.json"
cmp "$OUT/pcc.json" "$OUT/pcc-draft8.json"
```

This extra comparison requires identical input tokens **and identical feed boundaries** between builds. The reference itself was sensitive to feeding 28 tokens in one call versus 27 followed by one. Keep the input schedule with the prefix when reproducing a request. Preserve a committed numerical checkpoint when resuming a conversation.

## Device windows

[Device-window measurements](DEVICE.md) use the same reconstruction, model, reference bank and INT8 file as the preceding graph profile. Start with an empty output directory for each new run. Keep the existing reference evidence and independently configured reference ID. Use a clean environment for the CPU suite. Keep at least 8 GiB of free GPU memory at the sampled checkpoints. Run isolated comparisons with the worker stopped and no other compute processes on the GPU.

The four timing screens use the development constructor. They never certify a serving build. The first holds the scheduling policy fixed. The others compare confidence cutoffs. The split screen varies the decisions to try a second and a third proposal separately.

```bash
export PCC_NANO_MATH=exact PCC_NANO_MIN_TOP1=100 PCC_NANO_DRAFT_HEAD=int8-64k
export PCC_NANO_INT8_RECONSTRUCTION="$FILE" PCC_NANO_OUTPUT_LAYOUT=lookup12-index
export PCC_NANO_DRAFT_SCALES="$MODEL" PCC_NANO_DRAFT_GRAPH=1
unset PCC_NANO_QUALIFICATION PCC_NANO_DEVICE_WINDOW
python -Bu qualify_device.py "$MODEL" "$OUT/windows.json"
export PCC_NANO_DEVICE_WINDOW=1
python -Bu qualify_device.py "$MODEL" "$OUT/depth.json" --depth
python -Bu qualify_device.py "$MODEL" "$OUT/strict.json" --depth --strict
python -Bu qualify_device.py "$MODEL" "$OUT/split.json" --depth --split
python -B roofline/device_report.py "$OUT/windows.json" "$OUT/depth.json" "$OUT/strict.json" "$OUT/split.json"
```

For qualification, keep the same settings and use the trusted reference ID. The long test requires streamed answers on all 36 prompts, device rollback checks, additional transfer prompts, the 400K boundary and the original score and state checks. The second process exercises a fresh model load, cancellation, file and resident restores. Use the original PCC replay result as the independent comparison.

```bash
python -Bu qualify_agreement.py "$MODEL" "$OUT/window" \
    --reference "$OUT/bank/agreement.json" --state-reference "$OUT/base" --long \
    >"$OUT/window.log" 2>&1
python -B nano_qualification.py "$OUT/bank/agreement.json" "$OUT/window" "$OUT/window.log"
export PCC_NANO_QUALIFICATION="$OUT/window/qualification.json"
python -Bu qualify_pcc_resume.py "$MODEL" "$OUT/window-resume.json" \
    --replay-reference "$OUT/base" "$OUT/pcc.json"
python -B roofline/resume_report.py "$OUT/window-resume.json"
```

This is an opt-in worker configuration. Select MTP and a new empty store. The numerical identity binds the device-window source when enabled. PCC also hashes the backend adapter for its checkpoint execution ID. Keep pre-update stores on their original executable even when the new option is disabled. To roll back, restore the previous executable, environment, receipt and matching store together. Never overwrite or relabel a checkpoint.

### Isolated attention comparison

After the device-window qualification, keep its environment, including `PCC_NANO_DEVICE_WINDOW=1`. Run the four-way [attention experiment](../qualify_attention_replay.py) in another fresh process on the idle GPU. The harness captures both additional graph sets during initialization and alternates which ones it replays. It checks the actual path used on each prompt and the verification count, compares output tokens every time and compares final state on the warmup. Only the experimental driver loads these extensions.

```bash
python -Bu qualify_device.py "$MODEL" "$OUT/attention.json" --attention
python -B roofline/device_report.py --attention "$OUT/attention.json"
```

The control profile field identifies the installed numerical configuration. This timing comparison cannot generate a qualification receipt or enable the experimental graphs for serving.
