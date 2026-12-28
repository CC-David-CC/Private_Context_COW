# Experimental Nano runner

This opt-in component runs one greedy text sequence from the four original consolidated Nano shards. It uses PyTorch and Triton with a choice of native CUDA or Triton Gated DeltaProduct kernels. It does not start a server or change the existing Strata or Qwen launch paths. Only compute capability 12.0 has been exercised.

## Continue an assistant reply

The JSON input to the direct text path in chat.py can supply the original
question and a partial assistant response. Use the
[Chat Completions example](../../examples/continue-reply/README.md) with
only the messages and the two continuation flags. Select the model and new
token limit on the command line as usual. Leave tools off. The response
contains only the generated suffix. This does not require a previously
saved branch or change the native revision protocol.

The text encoder uses the tokenizer's assistant prefix framing. It checks
that the template leaves the reply open, inserts the draft's plain text
tokens and verifies every byte. This protects trailing spaces from
normalization. A tokenizer that cannot preserve the prefix rejects the
request.

From the repository root, run the CPU test with mistral-common 1.13.1.

    python3 -IB tools/check_nano_assistant_prefix.py

The test uses the library's bundled Tekken v3 fixture. It checks prompt
framing and text preservation without loading model weights. Qualifying a
particular model still requires its own tokenizer.

## Measured math profiles

[Native 800K and 1M qualification and limits](roofline/CAPACITY.md) covers opt-in
capacity, prefix reuse and retrieval with a separate profile and store.

See the [decode and agreement comparison](roofline/MATH.md) and
[qualification instructions](roofline/QUALIFICATION.md) for optional
`exact`, `fast95` and `fast90` reconstruction modes. Each mode has its
own execution fingerprint. The [deployment record](roofline/DEVICE.md#worker-verification) identifies the profile selected on the test host.

For high-fidelity assisted decoding see [confidence-guided draft windows](roofline/DEVICE.md), [compact draft projection measurements](roofline/DRAFT-FP8.md), [expanded index keys near 400K](roofline/EXPANDED.md), [lookup for longer text](roofline/LONG.md), [direct exponent lookup and the comparison chart](roofline/LOOKUP.md), the [packed BF16 output](roofline/PLANES.md), the [smaller INT8 draft](roofline/SHORTLIST.md), the [optional INT8 proposal head](roofline/QUALIFICATION.md#prepacked-int8-draft) and [paired measurements](roofline/EIGHT_BIT.md). The target keeps the full vocabulary and original output projection.

## Choosing an execution profile

Pass the literal `triton` instead of the shared library path in any runner or server command below to select the tiled profile. This option requires no separately compiled library. A shared library path still selects the original CUDA arithmetic. The profiles share the checkpoint weights, use separate execution identities and may produce different tokens. Keep separate stores. Previous images remain bound to the build that created them.

The tiled profile keeps ordered convolution and recurrent updates inside GPU loops and saves rollback tensors at each candidate position. It follows the gated grouped RMS normalization and three-stream residual operations in the Mistral implementation. Routed projections use SM120 packed FP4 conversion, form four-product subtotals in FP32 within one scale group, then accumulate in FP64 before rounding to BF16 through FP32. Inactive rows skip expert work. Forced input writes the single draft block's KV and indexer cache and skips unused draft predictions. Only the last target window of a feed needs output logits. The FP64 accumulation is a local choice for reproducible reference comparisons. It does not imply the official runtime uses FP64.

## Optional Nano reconstruction beta

The [PCC reconstruction companion](https://huggingface.co/davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-reconstruction/tree/0d39c4e811c79c884d4cb48c410aa2a4b0aeeb7d)
is for the [Mistral base checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07).
Retain the four original shards, index, tokenizer and parameters. Use the
`strata-humming` dependencies below and an SM120 GPU. Review the
[model license](https://huggingface.co/davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-reconstruction/blob/0d39c4e811c79c884d4cb48c410aa2a4b0aeeb7d/LICENSE.md)
including the terms for model service providers. No model weights ship with PCC.

From `native/nemochonk`, with `MODEL`, `OUT` and the private service key
`PCC_API_KEY` configured, run the following commands.

```bash
set -e
mkdir -p "$OUT/companion"
hf download davidflanagancomm/NemoChonk-Nano-95B-A7B-Preview-reconstruction reconstruction.safetensors \
  --revision 0d39c4e811c79c884d4cb48c410aa2a4b0aeeb7d --local-dir "$OUT/companion"
export PCC_NANO_RECONSTRUCTION="$(realpath "$OUT/companion/reconstruction.safetensors")"
echo "c0d4205907d4d5dce54b6ba254dd322b7d682ef8d841d9a5da69b985cd431f11  $PCC_NANO_RECONSTRUCTION" | sha256sum -c -
python server.py "$MODEL" strata-humming "$OUT/compact-store" --conversation --mtp --port 8765
```

To rebuild from the pinned base instead, run
`python pack_reconstruction.py "$MODEL" "$OUT/companion/reconstruction.safetensors"`
on a new path. The CPU packer checks the source hashes and refuses to overwrite an existing file.
The companion file has 1,387,288,872 bytes, including its header.

The 104 scaled target projections take 1,387,266,048 bytes in the compact
format and 2,466,250,752 bytes expanded to BF16. Each group of 32 values
uses 32 E4M3 bytes and one FP32 scale, saving **43.75% on these projections**.
The reconstructed matrices matched PCC’s original GPU conversion byte for
byte. The raw BF16 values stored by Mistral precede that conversion.

Strata skips the original target weight and scale ranges when loading
those projections. PCC keeps expanded weights for prefill. For up to four
rows it reads compact values directly on the 80 projections that benefited
in testing. The 24 narrow projections stay on the existing path. The draft,
vision encoder and routed expert formats are unchanged. This reduces the
persistent weight payload by 1,261,436,928 bytes before allocator overhead.
Disk use increases by the size of the companion.

PCC checks the base and companion hashes at startup. Allow extra time for
those reads. The environment variable selects a distinct execution identity.
Use a new private store. To roll back, stop the server, unset the variable
and start the previous build with its original store. This revision changes
source hashes even when the feature is disabled. Retain older builds for
their existing snapshots.

### Reproduce the comparison

Use the same GPU and Python environment in both runs. The test directory
must be private and empty. It will contain synthetic logits and a checkpoint.

```bash
umask 077
mkdir "$OUT/compare"
env -u PCC_NANO_RECONSTRUCTION python qualify_reconstruction.py "$MODEL" "$OUT/compare" reference
python qualify_reconstruction.py "$MODEL" "$OUT/compare" candidate
```

The release comparison used PCC `068b07b6` as the baseline and the
[ordered kernel revision](https://github.com/CC-David-CC/Private_Context_COW/commit/d271d9b217c7bad70b17d40a0a2c5830993ee8a7) as
the candidate. The commands above compare the ordinary and opt-in paths of
one checkout. Both use Humming 0.1.20. Hardware was one RTX PRO 6000
Blackwell Workstation GPU with 96 GB, PyTorch 2.14.0+cu132 and Triton 3.8.0.
The workload used six synthetic prompts of 27 to 1,228 tokens and a capacity
of 400,000. A trial generated 64 tokens per prompt on fresh sessions.
The table reports median tokens per second over five warm trials after one
warmup. Loading, checkpoint publication, networking and billing are outside the timers.

| Mode | Original prefill | Compact prefill | Original decode | Compact decode |
|---|---:|---:|---:|---:|
| Three-token MTP | 5,558 | 5,547 | 139.43 | 143.68 |
| Target only | 5,579 | 5,590 | 101.64 | 107.94 |

With MTP, both paths generated 384 tokens in 160 verification calls per
trial. Without MTP, both used 384 calls. The full generated token sequences
matched in all six cases in both modes. The measured mean and maximum KL
divergence were zero on 288 forced prefixes, with 288 matching top tokens.
Within each build, saving and restoring a checkpoint reproduced the next 16
tokens and final logits. The candidate rejected the previous execution
profile’s snapshot. The candidate also passed image, strict JSON Schema and
GBNF checks. This small test measures agreement with the previous Humming
path. It does not establish agreement with Mistral’s reference runtime or
performance at a full 400,000-token prefix.

**Why the sum order matters.** A first kernel accumulated every inner tile
in one pass. It achieved 142.71 tokens/s with MTP but changed three of 288
top predictions and three of six replies. Mean KL was 0.002992 nats and
the largest was 0.113344. The selected kernel uses 3, 6 or 8 interleaved
partial reductions with ordered FP32 accumulation. On this stack it matched
3,194,880 projection outputs across batches of one to four rows. CUDA
libraries may choose different arithmetic on another stack. Rerun the
comparison after changing drivers, libraries, shapes or hardware.

### Updating the draft after acceptance

[Follow-up measurements of adaptive depth and CUDA graphs](roofline/README.md)

The [follow-up change](https://github.com/CC-David-CC/Private_Context_COW/commit/07babd95d860b5ab4aeae045a1c0b69d0dfd590a)
keeps the same three-token proposal depth. On the compact profile it calls
the existing draft cache update for tokens the target already accepted.
The old path also ran the output projection and threw away the prediction.
The change applies to accepted prefixes and the last single-token step.
Proposed tokens still require normal target verification.

On the same six prompts, assisted decode reached **153.26 tokens/s**, up
9.92% from the original 139.43 and 6.66% from the first compact kernel.
The five trials ranged from 152.97 to 153.31 tokens/s. Assisted prefill
was 5,551 tokens/s. Target-only decode and prefill were 107.94 and 5,611
tokens/s. All three builds matched on the generated token sequences and on
288 forced top predictions. The last comparison again measured zero mean
and maximum KL. The new path also matched target-only generation on two
additional prompts. Repeat the comparison after a runtime change.

To isolate the cost, a draft-only probe used the real embedding, vocabulary
projection and draft block with synthetic hidden states. It tested updates
of one to three known tokens after 64 and 3,072 prior tokens. The original
took 1.64 to 1.80 ms per update. The cache update took 0.25 to 0.26 ms.
Both produced matching cache rows, next hidden state and next token on
these six fixtures.

**Why keep the current depth.** Of 160 measured windows, 45 accepted one
token, 35 accepted two, 36 accepted three and 39 accepted all four. These
counts include the first target token. An isolated lookahead probe made
extra proposals in 146 windows with enough room. A fourth draft guess
extended the correct prefix 21 times. The first extra proposal cost a mean
1.66 ms when computed serially. The diagnostic never committed extra guesses.
It measured neither wider verification nor a tree of alternatives. Adaptive
lookahead on predictable spans is worth testing before widening every window.

The follow-up changes the execution fingerprint. Keep the previous build
with any snapshots made by that build.

## Experimental indexed expert profile on SM120

Use `strata-humming` for an optional faster arithmetic schedule. Build the
same Strata extension described below and use Humming 0.1.20 in the worker
environment. The profile needs a fresh PCC store. Keep previous source,
binary, environment and stores together to replay older checkpoints. This
revision also changes the source fingerprint for ordinary Strata.

```bash
# Use a private store and a configured PCC_API_KEY.
python server.py "$MODEL" strata-humming "$OUT/fast" --conversation --mtp --port 8765
```

Omit `--conversation` for the token API. Omit `--mtp` for ordinary decode.
The fixed local prompt and standalone upload modes still require `strata`.
Use the conversation mode for multi-turn image input.

During initial loading the target's expert weights and E8M0 scales are
repacked once into the existing Strata GPU allocation. The checkpoint on
disk stays unchanged. A Triton kernel builds a list of assignments per
expert without copying the routing decisions to the CPU. Humming uses
indexed MXFP4 weights with MXFP8 activations, batch-invariant execution
and one launch plan per projection shape across prefill and decode.
The target retains the Strata router, activation and combination kernels.
The draft uses its original Strata operators.

Rounding can change logits, later expert choices and generated tokens.
Use the original `strata` profile for comparisons requiring its accumulation
order. Evaluate both accuracy and repeatability before adopting the faster
path. The reference harness reads the selected original expert rows from
the shards when testing the repacked profile. In the SM120 operator
comparison with four-row padding, the indexed profile matched the top
token at 95 of 101 teacher-forced positions. Mean absolute logit error
was 0.115 and the maximum was 6.54. This misses the original profile's
strict reference gate. The reference uses selected pinned Mistral
operators and independent calculations, with shared dense weights.

```bash
python qualify_humming.py "$MODEL"
python bench_prompt.py "$MODEL" "$OUT/prompts.json" --length 6421 --profile strata
python bench_prompt.py "$MODEL" "$OUT/prompts.json" --length 6421 --profile strata-humming
python qualify_mixed_long.py "$MODEL" "$OUT/fixtures" "$OUT/fast-plain" --cells 6421 --profile strata-humming
python qualify_mixed_long.py "$MODEL" "$OUT/fixtures" "$OUT/fast-mtp" --cells 6421 --profile strata-humming --mtp
python compare_mixed.py "$OUT/fast-plain" "$OUT/fast-mtp"
```

Generate the prompt and image fixtures as described below. The benchmark
resets the session for every sample and uses repeated input tokens. It
reports median throughput after one warm-up. Prefill ends at the first
greedy prediction. Decode includes consuming up to 32 generated tokens.
Loading, tokenization, HTTP and publishing the final checkpoint are outside
both timers. Repeats must match the full checkpoint digest within a mode.
The two modes must match generated tokens and both sets of frontier logits.

## Decode and MTP verification with CUDA Graphs

Use the literal `graph` in place of the library argument to keep packed experts on the GPU and replay captured kernels. The default omits all draft weights. Add `--mtp` to the server for three-token speculation. This loads the draft and captures a second set of sections for verification. Use separate stores for the two configurations.

Nine captured sections run the recurrent blocks and feed-forward computations for a single active row with four physical projection rows. A full verification window uses four active rows and stores each candidate boundary in fixed rollback buffers. Shorter verification windows run eagerly. Each sparse attention operation uses the current absolute position and the valid prefix outside capture. Restoring keeps the graph's cache addresses stable. The final hidden row and logits are cloned before reuse. Multi-token feed runs outside capture. Both paths fuse per-group activation quantization and preserve the power-of-two scale rule, including the lower scale clamp. Allocate a fresh store for this profile.

Run the three actions in separate processes. The baseline records a digest for every full logit vector, token IDs and the final live state. The writer checks the captured path against these records and saves a checkpoint per prefix. The reader verifies the same records and the writer's final image digest after a divergent branch. Decode throughput includes consuming generated tokens. The timer stops after GPU synchronization and before final state capture, which is reported separately in milliseconds. Setup, prefix processing, restore and per-step validation are excluded.

```bash
mkdir -m 700 "$OUT/graph-test"
for action in baseline write read
do
    python -u qualify_graph.py "$action" "$MODEL" "$OUT/prompts.json" "$OUT/graph-test" || exit 1
done
python -u qualify_http.py "$MODEL" graph "$OUT/prompts.json" --chat
python -u server.py "$MODEL" graph "$OUT/graph-store" --port 8765
```

## Wide graph prefill

Pass `wide` as the library argument to process up to 256 forced tokens at a time with graph decode. The `graph` profile retains four-token prefill. Recurrent updates stay ordered. Dense projections batch across the active window. Only the last group needs the vocabulary projection. Sparse selection masks future keys and uses stable sorting in smaller groups at long contexts. The draft advances its cache with the shifted target hidden rows. Ordinary decode and speculative verification keep their own widths.

The following check compares hidden rows, expert IDs, routing weights and complete checkpoint digests with the four-row session. Cross-width comparisons are diagnostic. Changing matrix shapes can change rounding, expert choices and output tokens. Each width must reproduce its own checkpoint exactly on an untraced pass and after a serialized mid-prefill restart at a matching chunk boundary when available. Keep request boundaries and the sequence of token operations fixed. The width override is local to the checker. Use a fresh store for the new execution identity.

```bash
python -u qualify_prefill.py "$MODEL" "$OUT/prompts.json" --widths 128 256
python -u qualify_prefill.py "$MODEL" "$OUT/prompts.json" --widths 128 256 --mtp
python -u server.py "$MODEL" wide "$OUT/wide-store" --mtp --port 8765
```

### Check PCC restart across processes

Use a private output directory and a JSON token array such as the long writer's `history.json`. The test uses a temporary authenticated loopback listener, the long checkpoint pools and the wide MTP profile. The writer creates two forks before advancing the parent. The reader advances one fork with changed input, checks the other against the parent's streamed tokens and serialized state digest, then checks the backend counter for prefix replay. The record and store contain prompt data. Keep both private.

```bash
for action in write read
do
    python -u qualify_restart.py "$action" "$MODEL" "$OUT/long/400000/history.json" "$OUT/restart-store" "$OUT/restart.json" || exit 1
done
```

## Opt-in Strata GPU loading and CUDA forward operators

On Linux with SM120, build the extension in this directory with the Python interpreter used for inference. Set `CUDA_HOME` to the toolkit directory. The build uses the Python development headers, torch C++ and CUDA libraries, and the pybind11 and DLPack headers shipped with torch. The packed FP4 conversion instruction requires the architecture-specific `compute_120a` target. Build and run with the same torch installation. The optional test runs on CUDA with a tiny generated fixture. It checks both checkpoint range formats, including rejection of missing or misaligned scales, overlapping ranges and mismatched format versions.

```sh
PYTHON=$(command -v python) ./build_strata.sh --test
python -u qualify_ops.py "$MODEL"
python -u qualify_window.py
python -u qualify_residual.py
python -u qualify_native_sparse.py
python -u qualify_selection.py
python -u qualify_scores.py
python -u qualify_dense.py
python -u qualify_strata.py readback "$MODEL"
python -u qualify_strata.py wide "$MODEL" "$HISTORY" "$OUT/comparison.json"
python -u qualify_strata.py strata "$MODEL" "$HISTORY" "$OUT/comparison.json"
python -u qualify_restart.py write "$MODEL" "$HISTORY" "$OUT/strata-store" "$OUT/strata.json" --profile strata
python -u qualify_restart.py read "$MODEL" "$HISTORY" "$OUT/strata-store" "$OUT/strata.json" --profile strata
```

Use an existing private output directory with unused record and store paths. `HISTORY` is a JSON token array of length 257 through 32,736 for this comparison. The readback test checks every source tensor, including vision weights. The next two processes compare all named state tensors, full logits and 32 greedy tokens for ordinary and MTP decoding. Each profile also replays its own continuation from a resident checkpoint. The PCC restart pair checks durable state, streaming, sibling isolation and prefix reuse.

Pass `strata` as the library argument to `server.py` or `bench.py`. For `qualify_long.py`, combine `--strata --wide` with `--graph` or `--graph-mtp`. The Python adapter validates the pinned release layout and absolute ranges. Strata's C++ checkpoint loader reads each shard in source order and places the packed experts and their scales in numeric expert order. DLPack views retain the device arena after the loader context exits. The target skips vision and MTP weights. Constructing a draft loads a separate arena. The runner retains the original trunk matrices alongside derived projection buffers, so budget for both. The long benchmark adds Strata arena bytes to the torch allocation and reservation counters. These counters exclude other CUDA overhead.

The `strata` profile uses a 256-token prefill window. Its C++ extension launches the MXFP8 activation rounding, feed-forward activation, biased top-10 selection, packed routed projections, weighted expert reduction, Gated DeltaProduct window, cache packing, index key expansion, sparse MQA and three-stream residual reads and writes on the current CUDA stream. The recurrent kernel writes per-token rollback slots only during verification. The Python runner schedules blocks and speculative decisions. The extension dispatches the target and draft text projections directly through cuBLAS. The extension rounds index queries to E4M3, runs FP32 cuBLAS scoring, reduces the four heads and selects the ordered positions on CUDA. The draft retains its original input projection rounding. Image input uses the optional Pixtral encoder described below. Standalone C++ model execution remains open.

`qualify_dense.py` compares BF16 text projections, FP32 routing and FP32 output logits against torch on a separate CUDA stream. It checks exact bytes across short and long prefill windows and prints CUDA Graph replay timings. The Strata binding disables reduced-precision BF16 reductions for the call and restores the previous math mode. Target projections keep at least four physical rows. The draft readout retains its one-row schedule. Rebuild the extension before testing or serving. The image encoder uses PyTorch separately at worker initialization.

`qualify_ops.py` compares the native operators with the PyTorch and Triton arithmetic used by `wide`. It checks every finite BF16 pattern in grouped inputs, routing ties, all expert IDs on a target layer and the draft, both projections and combined routed outputs. Invalid expert IDs produce NaN rows and malformed tensor layouts raise errors. `qualify_window.py` compares the live recurrence, history, readout and every verifier slot against the Triton window. `qualify_residual.py` checks the three-stream reader, normalization and writer against the tiled implementation. It covers broadcast embeddings, independent streams, both BF16 and FP32 updates, and malformed inputs. These scripts report CUDA Graph replay times in microseconds. These operator tests complement the complete state comparison and process restart.

At 64 or more active rows the native expert projections group up to four assignments per expert. The GPU builds a fresh queue for each projection and writes each result to its original token and routing slot. Only live slots participate. The grouped and single-assignment kernels use the same per-lane products and reduction order. `qualify_ops.py` replays captured graphs across concentrated, distributed and invalid assignments and compares the output bytes against calls below the grouping threshold.

The compiled extension is part of the execution fingerprint. Keep the exact binary with the build for restore, and use a fresh store if the identity changes. Stop the worker before rebuilding.

## Inspect the release

For mistralai/NemoChonk-Nano-95B-A7B-Preview at 9cd610c3f4de49ebdaed5ca745acee74757713d6, run the following from this directory with mistral-common 2.0.0rc1 and NumPy in the tokenizer environment. Use an unused output directory outside the repository.

```bash
"$TOKENIZER_PYTHON" inventory.py "$MODEL" "$OUT/inventory"
```

The inventory checks contiguous byte offsets, tensor types and dimensions against the shard index and computes the loader's layout digest. It records every scale tensor with its paired projection, exponent range and content digest, reconstructs the block order and runs tokenizer round trips. The release has 60,861 tensors and 29,808 scale tensors across 40 blocks and the draft. The checks do not authenticate weight values. Verify the downloaded files against the release separately.

## Paired benchmark

Run from this directory. Set MODEL to the directory containing params.json, tekken.json, the index and the four shards. TOKENIZER_PYTHON selects a Python environment with mistral-common 2.0.0rc1. The inference environment used Python 3.12, torch 2.14.0+cu132, Triton 3.8.0, safetensors and CUDA Toolkit 13.5. Use a separate writable results directory.

```bash
set -eu
OUT="$(mktemp -d)"
nvcc -std=c++17 -O3 -arch=sm_120 --shared -Xcompiler=-fPIC gdp.cu -o "$OUT/libnano_gdp.so"
"$TOKENIZER_PYTHON" prompts.py "$MODEL" > "$OUT/prompts.json"
python -u bench.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json" > "$OUT/bench.log"
cat "$OUT/bench.log"
```

The default capacity is 32,768 tokens. Inputs in this suite are short. Both modes retain the draft weights and use the same fixed four-row arithmetic schedule for target decode. Ordinary decoding consumes one token per call. Verification consumes the confirmed token and up to three proposals. Inactive rows cannot append to convolution, recurrent or sparse histories. A rejection restores the appropriate convolution and recurrent states and truncates the valid attention and indexer prefix. Subsequent speculative rounds replace tentative draft rows with inputs from verified hidden states.

Check that each pair prints identical True and that all four forced rollback cases pass. Pool speeds by dividing total tokens after the first by total decode seconds per mode. Include verification, draft work and rejected tokens in elapsed time. Generation is a terminal benchmark helper. The final emitted token may remain unconsumed and the helper does not expose a publishable PCC snapshot.

## Boundaries

This runner is under development. Its inference engine uses exact packed expert codes and their original scales. The scaled MXFP8 trunk values are expanded into BF16 for linear operations. Restart comparisons exercise sparse selection beyond 2,048 positions. Independent long-context numerical comparison, vision, stochastic speculation and full-model parity with the official runtime remain open.

## Checkpointable transitions

Use `Session` from `continuation.py` with exclusive ownership of the model and optional draft. Pass the execution digest from `profile_nano.execution_id` with the same immutable release, library and capacity used to construct the model. The digest reads the complete release. Keep the runtime settings and model files fixed throughout the session.

```python
profile = execution_id(root, library, 32768)
model = Nano(root, library)
session = Session(model, Draft(model, root), profile)
prefix = session.feed(prompt_ids)
left = session.generate(12)
session.restore(prefix.fork(), prompt_ids)
right = session.feed(other_ids)
right.save(new_path)
restored = Image.load(new_path, session, prompt_ids + other_ids)
session.restore(restored, prompt_ids + other_ids)
next_logits = session.logits
```

At each published boundary the target has consumed every recorded token, including EOS. The draft cache trails by one position because it pairs hidden state at position i with input i+1. The saved final hidden row closes that gap on the next call. A speculative window cannot be published. Only committed rows are serialized. Sparse top-k positions are derived from the query and cached indexer keys on each call. No speculative suffix rows are visible.

Forking shares the immutable image. An append allocates new recurrent tensors and private partial tails, while full 64-row pages stay shared. Each execution leases a separate mutable workspace. Restoring copies the materialized tensors into that workspace without executing a model token. The image includes the frontier, excludes weights and binds to a caller-supplied input history. The file format validates the layout, prefix, execution identity, length and checksum. The calling PCC controller remains responsible for authoritative history, branch revisions, permissions and sampler state. Only single-sequence greedy text transitions are implemented here.

Run `python -m pytest -q` from this folder for the CPU tests with torch, numpy and pytest. The test double and synthetic 32K layout exercise storage semantics only. For the separate GPU test use the same variables and artifacts as the paired benchmark.

```bash
python -u qualify.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json"
```

## Reproduce a process restart

Run each action in a distinct process with the same environment and immutable files. The output directory must be new. The read step requires the input fixture and both state files. It verifies the continuation tokens and a digest of the complete final image against the uninterrupted process.

```bash
mkdir "$OUT/resume"
for action in write read
do
    python -u restart.py "$action" "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json" "$OUT/resume" --length 32736 --tokens 32
done
```

## Capture policy

The PCC worker retains a live workspace for the entire request. Token events are provisional. The final export publishes one immutable image. An explicit fork shares the image, and an explicit checkpoint can serialize it. Cancellation discards provisional work. There are no periodic captures. Standalone `Session.feed` and `Session.generate` treat each call as a request by default. Pass `defer=True` when composing a request, then call `publish()` once to capture its boundary or `abort()` to discard it. The `current` image stays at the last published boundary until then.

Version 2 binds the dimensions and valid lengths of whole cache components and the 64-row page size in the header. It preserves component order, shares immutable full pages and copies only the appended rows and partial page tail. Reopen version 1 images with their original build and store.

For bulk transfers, the image groups consecutive complete pages from each append into a contiguous tensor. The partial final page has its own allocation. Reloading can group pages differently without changing the bytes or sharing a partial tail. Resident checks always re-read live state. At 16 MiB and above, the resident identity is SHA-256 over a domain tag, bound header and ordered per-component SHA-256 digests. Hash workers see host buffers only. Smaller resident images use the ordinary image checksum. The disk checksum still covers the entire header and tensor payload in canonical order. A new execution identity requires a fresh store.

## Long-context experiment

Add `--wide` to either graph mode on both actions to select 256-token prefill. Use the tiled runner to test a single sequence through 409,600 positions. The writer extends the same history across all boundaries, using repeated content from the tokenized fixtures and appending each generated continuation. It saves the prefix before each generation. The reader starts with fresh weights and an empty workspace, validates the saved history and image, then checks MTP tokens and the complete final image digest. It advances and discards a divergent branch before comparing ordinary single-token decode from the saved target prefix with MTP. Decode timers omit capture and persistence. Use `--graph-mtp` on both actions for speculative graph verification. Use `--graph` on both actions for a target-only run. This mode replays ordinary decode from the same restored prefix without loading a draft model.

This exercises state integrity and computation at length. It does not assess retrieval quality or equivalence to Mistral's full runtime. Serialized MTP checkpoints grow by 6,436 bytes per token after the first position. Reserve at least 9 GiB for this set of files plus workspace for weights and serialization. A 400,000-token prefix alone exceeds 2 GiB. Use a private, empty output directory.

```bash
mkdir -m 700 "$OUT/long"
for action in write read
do
    python -u qualify_long.py "$action" "$MODEL" "$OUT/prompts.json" "$OUT/long" 65536 131072 262144 400000 409568 || exit 1
done
```

Use `python -u qualify_experts.py "$MODEL"` to compare the optimized routed projection with the original pairwise FP64 kernel on target and draft weights.

## PCC integration

The sibling experimental branching_context source tree supplies the existing BranchingModel, Store and coordinator. Run from this directory. The model is registered only on the requested instance. The branch store and all checkpoint files must be private. Keep the same launch settings on restart. Changing the execution profile invalidates retained numerical checkpoints.

```bash
python -u qualify_pcc.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json"
python -u qualify_http.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json"
python -u qualify_http.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json" --mtp
export TOKENIZER_PYTHON
python -u qualify_http.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json" --mtp --chat
```

The ordinary Python API uses `pcc_backend.open_model(root, library, directory, draft=False)`. Put the repository's experimental/branching_context/src on PYTHONPATH, set torch float32 matmul precision to highest and disable reduced-precision BF16 reductions before opening it. Its controller generates one token at a time. Passing draft=True retains aligned draft state. For the HTTP worker, serving=True also binds the direct execution schedule, which requires retained checkpoints. The HTTP worker records committed chunk boundaries, counts rejected target rows as work and streams only verified tokens.

### Loopback token service

Set PCC_API_KEY in the server and client environments. Select the first visible GPU. Run the server in a separate terminal, optionally with --mtp for three-token drafting. Use a separate store for each mode.

```bash
python server.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/store" --port 8765 --mtp
```

This launches the repository's existing authenticated PCC token transport. It accepts greedy requests at /cow/create and /cow/generate. Only a complete event confirms durable publication. The optional client renders a single request on a new branch using mistral-common. It accepts text messages, reasoning_effort and optional function tools. The client suppresses tagged reasoning, streams provisional content and returns tool calls as data only after EOS and durable completion. Callers must validate arguments against their tool schema before use. The underlying token history includes reasoning tokens.

```bash
echo '{"messages":[{"role":"user","content":"What is 2 + 2?"}],"reasoning_effort":"low"}' |
    "$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 example --limit 256
```

The service uses one worker. The factory accepts a keyword argument `capacity`. The launcher and chat client accept `--capacity` and default to 32,768. For longer experimental sequences pass the same value to both, use `triton`, `graph`, `wide` or `strata` and a fresh store. The PCC service maximum is 409,600 tokens including generation. Capacity is part of the execution identity. The HTTP service and standalone long-context tests have separate qualification scopes. The default pool budgets are 512 MiB of RAM and 4 GiB of disk. For 400K checkpoints pass `--long-pool` to the server for budgets of 26 GiB of host RAM and 14 GiB of disk. Allow additional free space for the PCC disk reserve. The model workspace and GPU images consume separate device memory. This launcher does not enable the text HTTP routes, OpenAI compatibility, grammar constraints, training, cache transfer or BranchWrite.

### Image input with text output

Use **conversation mode** to add an image at any turn, including after a
text-only exchange. It supports image input with text output. The fixed
bundle and per-prompt workers below remain available for older stores.

#### Text and images in the same branch

Set the same PCC_API_KEY in both terminals. The server environment needs
mistral-common with Tekken v15 image support, Pillow, NumPy and OpenCV.
Use a new private store. Keep the checkpoint, code, settings and store
unchanged across restarts. The server selects reasoning effort at startup
with `--effort` (low by default). Choose ordinary decode or add `--mtp`.

```bash
python server.py "$MODEL" strata "$OUT/conversations" --port 8765 --conversation --mtp
# Client terminal
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 inspection --conversation \
    --question "We will compare two figures. Say ready."
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 inspection --conversation --revision 2 \
    --image "$OUT/first.png" --question "What does the chart measure?"
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 inspection --conversation --revision 3 \
    --image "$OUT/second.jpg" --question "How does this compare with the first chart?"
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 inspection --conversation --revision 4 \
    --question "Summarize the differences."
```

Omit `--revision` on creation. Use the revision from each committed
branch receipt on the next turn. The example assumes completed answers
and no intervening writes. A fork has its own revision. If the answer
ends at the token limit, use `--conversation --resume --revision N`
without a question or images to continue it before adding new input.
Repeat `--image` to send still PNG or JPEG images within the shared
[request budgets](../../docs/PCC-INTERFACE-CHANGELOG.md#image-admission-policy-v1).
Each image can use up to 16 MiB and 16 million decoded pixels. The original image
budget is 512 MiB per conversation store. Keep the entire store private.

The client creates one canonical BOS root, then submits only new input on
each turn. It uploads original bytes to `/cow/images` and sends ordered
image IDs and text to `/cow/text/ask`. The dedicated single-owner worker
uses a shared upload namespace and supports greedy generation. It retains
PCC image artifacts, image and text spans, decoder state, a numerical
checkpoint and operator receipts. Each projected grid row occupies a
separate SVE1 span. Tekken row breaks and end markers consume their own
positions. The language model uses absolute cell positions. Both target
and draft consume only the new rows after restoring the parent checkpoint.
The full branch and image identities bind the stored numerical state.

Test with the fixtures generated below. Each invocation requires a new
directory. It checks a text opening, a red image, independent blue and
green continuations, text-only recall, a server restart and a partial
visual answer resumed across a generation boundary.

```bash
python qualify_conversation.py "$MODEL" "$OUT/fixtures" "$OUT/turns"
python qualify_conversation.py "$MODEL" "$OUT/fixtures" "$OUT/turns-mtp" --mtp
```

To test a second upload near the context limit, use a fresh store and a
Python environment with both the worker and tokenizer dependencies. Try
`--cells 4096` for a shorter run. Omit `--mtp` for ordinary decoding.

```bash
python qualify_mixed_long.py "$MODEL" "$OUT/fixtures" "$OUT/verify-mixed-long" --cells 400000 --mtp
```

The requested length includes image positions, framing and the last 32
generated tokens. The test pads a red image prompt with repeated text,
forks the completed turn and adds a blue image. A new server opens the
store, processes a green image on a sibling and repeats the blue upload
on the other fork. The blue runs must match on output tokens, input
identity, position, execution schedule and the SHA-256 of the complete
checkpoint payload. The green sibling must have a distinct input identity
and payload. This tests replay and isolation. It does not score recall
of the first image. Allow space for multiple checkpoints plus the PCC
pool reserve.

After both runs finish, compare their closed stores at the same length.
Pass the ordinary store first. This check reads all three final branches
from each store. It verifies the image and PCC payload checksums, compares
token histories and original and projected image hashes, and checks the
FP32 frontier against the saved logits. It compares all serialized target
tensor bytes across modes. The execution header differs by mode and the
draft cache exists only with MTP. The separate replay test above checks
the complete payload within each mode, including the draft.

```bash
python compare_mixed.py "$OUT/verify-mixed-ordinary" "$OUT/verify-mixed-long"
```

#### One fixed local prompt

Use a trusted local bundle for one fixed visual prompt per Strata worker.
Prepare it once using the pinned Tekken tokenizer, mistral-common 2.0.0rc1
with image support, Pillow, NumPy and headless OpenCV. The question and
reasoning effort are encoded at preparation time. Pass images in prompt order.

```bash
umask 077
"$TOKENIZER_PYTHON" vision_prompt.py "$MODEL" "$OUT/input.npz" \
    "What color is the object?" "$OUT/object.png" --effort low
python server.py "$MODEL" strata "$OUT/image-store" --port 8765 --mtp \
    --visual-prompt "$OUT/input.npz"
# In the client terminal with the same PCC_API_KEY
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 visual \
    --visual-prompt "$OUT/input.npz" --limit 384
```

Both commands derive the loopback bearer key from PCC_API_KEY and the
exact bundle bytes using HMAC-SHA256. Use the same file for both. This
prevents a same-size image with identical placeholder IDs from silently
selecting the wrong input. The token transport carries no pixel uploads.
Keep the bundle private with the store and supply it again on restart.
Use a new store when changing the input, runtime, capacity or MTP mode.

The worker loads 276 BF16 tensors, runs each image through 30 Pixtral
blocks and the projector, then retains the projected rows and releases
the encoder. Only image placeholders receive projected embeddings.
The draft uses the shifted positions. Execution identity includes the
normalized images, prompt IDs, encoder source and projected bytes.
Checkpoints require the same visual profile. Capture occurs at request
completion or an explicit fork or checkpoint boundary.

For layer comparisons set MISTRAL_SRC to the pinned Mistral checkout.
The harness extracts reference operations and uses local PyTorch attention
and linear primitives. The second command compares ordinary and speculative
tokens and logits and checks replay after a divergent continuation.

```bash
python qualify_vision.py "$MODEL" "$MISTRAL_SRC" "$OUT/input.npz"
python qualify_visual_text.py "$MODEL" "$OUT/input.npz" --limit 384
```

To reproduce the synthetic controls, generate three same-size color fields
with identical token IDs, a counted set of circles spanning a prefill
boundary and a pair of images in a specified order. The answer checker
requires EOS and verifies the decoded answers after removing reasoning.

```bash
"$TOKENIZER_PYTHON" vision_fixtures.py "$MODEL" "$OUT/fixtures"
python qualify_visual_text.py "$MODEL" "$OUT/fixtures/"*.npz --limit 384 > "$OUT/answers.jsonl"
"$TOKENIZER_PYTHON" vision_fixtures.py "$MODEL" "$OUT/answers.jsonl" --check
for action in write read; do
    python qualify_restart.py "$action" "$MODEL" "$OUT/fixtures/circles.json" \
        "$OUT/vision-store" "$OUT/vision-record" --profile strata \
        --visual-prompt "$OUT/fixtures/circles.npz"
done
```

#### Multiple prompts on a resident GPU worker

Use a new private store and set the same PCC_API_KEY in the server and
client terminals. The count limits distinct prompts retained on disk.
The server loads the target, optional MTP draft and 276 vision tensors
once. Switching prompts closes the previous PCC coordinator, encodes the
selected images and reopens their branch store. Only one prompt runs at
a time. A switch can require a checkpoint reload from disk.

```bash
python server.py "$MODEL" strata "$OUT/uploads" --visual-uploads 8 --port 8765 --mtp
# In the client terminal
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 first --image "$OUT/object.png" \
    --question "What color is the object?" --effort low
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 second --image "$OUT/left.png" \
    --image "$OUT/right.png" --question "How do the two images differ?"
# Or upload a prepared bundle
"$TOKENIZER_PYTHON" chat.py "$MODEL" 8765 third --visual-prompt "$OUT/input.npz" --upload
```

The client decodes local images and uploads normalized pixels and IDs.
The server accepts at most 32 images and 64 MiB per prompt. Repeating an
identical upload returns its existing SHA-256 identifier. Every PCC
request to this worker requires the identifier in `X-Nano-Visual`.
The client includes it as `visual` in the completion event. Keep it
with the branch name. Identical branch names under different prompts
refer to independent histories. A new question creates a distinct
prompt. Store the entire directory privately, including the normalized
pixels. The configured disk budget applies separately to each store.
The prompt count persists across restarts. This single-user loopback
service serializes requests. All clients with the API key share access.

To test with the fixtures above, export TOKENIZER_PYTHON and choose an
unused directory. The test launches two successive server processes,
switches between red and blue inputs with identical token IDs, checks
the circles client and compares the fork's tokens and checkpoint
payload digest after restart. Omit --mtp for ordinary decode.
The client creates the parent with all but the last prompt token and
consumes that token on generation. Use `--split-last` in the standalone
comparison to reproduce these two calls. Different prefill boundaries
can change intermediate values and token choices.

```bash
python qualify_uploads.py "$MODEL" "$OUT/fixtures" "$OUT/verify-uploads" --mtp --chat
python qualify_visual_text.py "$MODEL" "$OUT/fixtures/"*.npz --split-last
```

## Standalone full-length check

The standalone wide profile accepts the original checkpoint limit of 1,048,576 positions. Keep the same capacity on both actions. Allow at least 16 GiB for the following checkpoint set and additional host memory for serialization. The final prefix leaves 32 slots for generation. The reader checks the uninterrupted MTP state digest, disturbs a sibling and compares target-only generation from the same saved prefix.

```bash
mkdir -m 700 "$OUT/million"
for action in write read
do
    python -u qualify_long.py "$action" "$MODEL" "$OUT/prompts.json" "$OUT/million" 4096 32768 131072 262144 400000 524288 1048544 --capacity 1048576 --graph-mtp --wide || exit 1
done
```

For Strata use a fresh directory and add `--strata` to both actions. To split the run, first write and read through 400000. Then run the writer with only 524288 and 1048544 as lengths and add `--resume-from 400000`. Read the last two lengths without the resume option. The writer verifies the saved continuation before extending it.

Prefill time covers each input segment through its first greedy prediction. It excludes weight loading, capture and saving. The resident fork timer covers sharing the immutable image in the same process. The HTTP fork also performs authorization and durable bookkeeping. The resident restore timer includes copying the prefix back into the live workspace after advancing a different branch. GPU allocation and reservation peaks are cumulative PyTorch counters.

## Sparse attention and reference checks

The tiled path uses Triton for target FP8 and draft BF16 sparse MQA. The Strata extension implements both paths in CUDA. Each packed target row contains 512 E4M3 values and four FP32 scales. Each index row contains 128 E4M3 values and one FP32 scale. The draft retains BF16 KV rows. A partition covers 128 selected positions in two tiles. The kernel rounds unnormalized probabilities to BF16 before the value product and combines partition outputs using log-sum-exp weights. This changes floating-point results relative to the earlier FP32 softmax implementation. The execution digest includes nano_sparse.py. Keep a separate store for this build and recreate any required prefixes from authoritative inputs.

Run `qualify_native_sparse.py` to check raw cache bytes, expanded keys, partition outputs, log-sum-exp values and merged outputs against the tiled implementation. It tests one through sixteen partitions and reports separate timings for one, four and 256 query rows.

Build against the cuBLAS development library and the CUDA-enabled torch installation used for inference. The execution identity includes the runtime cuBLAS version. The scorer rounds allocation capacities up to powers of two but passes only the live dimensions to cuBLAS. One score buffer is reused across tiles. Query windows under four rows keep the padded GEMM dimensions and select only the active rows. Each head product rounds separately before the sequential FP32 sum.

Run `qualify_scores.py` to compare rounded queries, all FP32 scores and ordered IDs with the prior PyTorch calculation. The diagnostic covers the causal transition, tile boundaries, partially active four-row windows and the full capacity. Timings include key expansion, scoring and selection, with projected and rounded queries already on the GPU.

The native selector takes a contiguous FP32 score matrix. Its final query sees the entire prefix. Each preceding query sees one fewer position. A four-pass histogram finds the score at rank 2,048 for each row. Tile counts and an exclusive scan break ties at the cutoff by absolute position. Only the selected items enter the final sort, with a unique key formed from the score and the inverted 20-bit position. The 20-bit field covers positions 0 through 1,048,575. Rows at or below 2,048 visible positions retain causal order and use -1 padding.

Run `qualify_selection.py` to compare graph replays against a stable descending sort. Cases include a window crossing 2,048, signed zeros, repeated values at the cutoff, infinities, NaNs and full-length positions. The timing loop measures selection from scores already on the GPU. It excludes projections, scoring and attention.

Set MISTRAL to a trusted checkout of mistral/Mistral5-NemoChonk-Preview at 16916ca8d880553d3fa46e40715654c1b6d2f2c3. The comparison scripts check the source hashes before loading the reference functions. They supply standalone imports to run those functions without starting the vLLM server.

```bash
KERNELS="$MISTRAL/vllm/models/mistral/mistral_large5/nvidia"
FLA="$MISTRAL/vllm/third_party/flash_linear_attention/ops"
python -u qualify_sparse.py "$KERNELS"
python -u qualify_sparse.py "$KERNELS" --profile strata
# Use --profile strata for a store created with --strata.
python -u qualify_index.py "$MODEL" "$MISTRAL" "$OUT/million/1048544" --capacity 1048576
python -u qualify_index.py "$MODEL" "$MISTRAL" "$OUT/restart-store" --record "$OUT/restart.json"
python -u qualify_draft.py "$MODEL" "$OUT/prompts.json" "$KERNELS" "$FLA"
python -u qualify_chunks.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json"
python -u qualify_reference.py "$MODEL" "$OUT/libnano_gdp.so" "$OUT/prompts.json" "$KERNELS" "$FLA" "$OUT/reference"
```

The sparse comparison supplies the same indices to both kernels and requires identical outputs on the test cases. It does not test the ranking algorithm. The chunk test compares full state digests after feeding the same suffix in groups of 1, 2, 3, 4, 7 and 13 tokens, including a crossing of the 2,048-position selection threshold. It also checks divergent siblings and greedy decoding in both modes.

The two index checks use the standalone and PCC stores from the corresponding examples. Run each against the build that wrote its store. They reuse saved prefix keys and live model projections. Mistral's pinned query and key kernels, PyTorch scoring reference and Triton attention fallback independently check the new cache bytes, 2,048 selected positions per query, causality and attention outputs. The comparison uses Nano's stable tie order and 16 reduction groups. The default Mistral group count is measured separately and can change the attention results. This diagnostic does not exercise DeepGEMM or validate retrieval quality.

The draft check extracts the pinned MTP model and decoder layer forward methods. It supplies the target hidden rows and loaded weights, substitutes standalone projection and normalization operations, applies the official BF16 sparse attention fallback and router, and evaluates experts with separately decoded weights. It compares all three sequential proposals at short prefixes, including KV and index rows, hidden rows, expert choices and routing weights. The local gate requires matching token IDs and maximum absolute logit error at most 0.001. This check excludes long-prefix index selection, the official loader and the complete vLLM runtime.

The full-depth diagnostic uses Mistral's causal convolution, FLA recurrent operator, gated RMS normalization, wide residual kernels, routing, FP8 KV writer and sparse Triton fallback. It independently unpacks routed weights and computes expert projections with FP64 accumulation. The two paths share loaded trunk weights, layer layout, PyTorch RMS normalization for the routed output and short-prefix causal ordering. Each layer is compared with the same inputs and again with errors propagated through the stack. The diagnostic checks its native logits against Nano.forward, reports reference differences, and saves local measurements including the first window's residuals, recurrent or KV state and available routing decisions for layers 0, 5, 7 and 70. By default it reports errors. The fixed-width comparison matches the physical projection batch size to the native four-row schedule. A separate unpadded control uses natural projection sizes, including GEMV for single rows. The control is reported separately because changing the reduction order can affect routing. Its incremental fixture uses one four-token prefix and four single-token teacher-forced calls. Keep all output fixtures private.


For the tiled profile, the following command compares all three prompts and enforces a local regression bound on matched schedules. The bound requires identical block streams, recurrence, convolution history, sparse KV, routing IDs and weights, final hidden rows and top tokens, with a maximum absolute logit difference of 0.0001. The reference output projection uses FP32 inputs while the native projection uses BF16 inputs with FP32 output. These checks cover the named fixtures and omit long-context ranking, draft logits and independent weight loading.

```bash
python -u qualify_reference.py "$MODEL" triton "$OUT/prompts.json" "$KERNELS" "$FLA" "$OUT/tiled-reference" --suite --check
python -u qualify_reference.py "$MODEL" strata "$OUT/prompts.json" "$KERNELS" "$FLA" "$OUT/strata-reference" --suite --check
python -u qualify_draft.py "$MODEL" "$OUT/prompts.json" "$KERNELS" "$FLA" --profile strata
```
