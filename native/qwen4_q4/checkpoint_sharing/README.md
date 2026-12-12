# Qwen4 checkpoint sharing experiment

A GPU can read a long text prefix once and save its two-pass model state. A CPU can then answer a new question from that state and write an extension that a matching GPU can resume. This opt-in Linux experiment does not change the server, routing or billing defaults.

[Measurements and compatibility](RESULTS.md) · [Machine-readable observations](observations.jsonl) · [Worker build and model layout](../../../docs/QWEN4-Q4-ADA.md)

## What crosses the boundary

The file contains token IDs, recurrent state, embedding history, indexer state, attention pages and a speculative draft layer. The CPU keeps the frozen attention prefix in INT8 and expands selected rows on demand. It uses GGML CPU matrix products and NumPy for the Qwen4 forward pass. On export it updates draft keys and values, appends the new attention cells and writes through Strata’s session library.

The reader requires a known model, an independently chosen producer configuration and the correct Loop key. The writer preserves the original identity. Choosing a profile does not convert a file between GPU configurations. Text-only CPU continuation is bounded to 321,024 saved tokens and 1,024 added tokens. Tests use short greedy responses and one request at a time. Numerical equality of internal states, general reasoning quality, image-state transfer and throughput gains remain unproven.

## Build

Use trusted synthetic inputs in a private working directory. Checkpoints contain conversation data. Protect them like transcripts. The native parser and the model loader are for trusted local files. Do not expose this harness as an upload service.

1. Use the Strata checkout pinned by [the worker builder](../../../tools/build_qwen4_q4.sh) at revision `209be8e612f987e3f1ccb76f74e2dd16368106eb`. Point `PCC_STRATA_CHECKOUT` at that checkout. The build uses its Loop-aware session code.
2. Build shared GGML CPU and base libraries with OpenMP from llama.cpp revision `bac522662109109bd2a267b77832c1e6043f4e17`. Point `GGML_INCLUDE` at its `ggml/include` and `GGML_LIB` at the directory containing both libraries. No llama-server process is involved.
3. Use a C++20 compiler and Python 3.12 or later with NumPy. The GPU fixture and resume drivers also need the matching Strata terminal and its tokenizer dependencies on `PYTHONPATH`. Set `PCC_MODEL_ROOT` to the Q4 bundle directory and `PCC_DRAFT` to the matching Q8_0 draft directory with `dense.txt` and `dense.bin`. Use one matching Loop adapter under `adapter/`.
4. From this directory run

```bash
./build.sh
python3 -m unittest -v test_transfer
export OMP_NUM_THREADS=12 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
```

## Reproduce a synthetic handoff

Use an isolated Q4 worker with enough free GPU memory, RAM and disk. Choose paths without whitespace. Keep the private test directory outside the source tree. In Bash, set `worker` to the executable and `lab` to a private scratch directory, then build the command array.

```bash
args=("$worker" --serve --pack "$PCC_MODEL_ROOT/model/pack"
  --native "$PCC_MODEL_ROOT/model/trunk40.gguf"
  --native-dense-gguf "$PCC_MODEL_ROOT/model/trunk40.gguf"
  --ple-gguf "$PCC_MODEL_ROOT/engram/BF16.gguf" --ple-io mmap
  --expert-profile "$PCC_MODEL_ROOT/model/profile.bin" --expert-cache auto
  --prefill auto --kv int8 --kv-resident 20480 --max-context 400000
  --suffix-draft 0 --lookup-max-t 0 --pool-workers 4 --vram-reserve-mib 512
  --conversation-cache-mib 0 --loop-passes 2 --loop-coda universal
  --loop-adapter "$PCC_MODEL_ROOT/adapter/Qwen4-35B-A3B-Loop.safetensors"
  --mtp-max-t 6 --mtp "$PCC_DRAFT" --spec 6 --spec-min-p 0.5
  --loop-cd-think-ids 248068 248069)
export STRATA_OFFLINE=1 STRATA_DATA_DIR="$lab" STRATA_REPORT_REUSE_SOURCE=1
export PCC_TEST_PROFILE=cuda
python3 make_fixture.py "$lab/parent" "${args[@]}" --vision
python3 bench.py "$lab/parent" A --save "$lab/reply.slot"
python3 resume.py "$lab/parent/long.slot" "$lab/reply.slot" "${args[@]}" --vision
```

The fixture creates a new directory, generates a 131,072-token ledger, saves a single common prefix, and restores it separately for four GPU controls. Copy the fixture directory once over a trusted channel to run cases A through D on other CPUs. The benchmark compares every output token, including the stop token. The optional save computes draft state for a subsequent GPU restore. The resume test compares the new GPU answer against a second run starting at the earlier GPU checkpoint.

For the 320,000-token text-only CUDA profile, set `PCC_BENCH_TOKENS=320000` and `PCC_TEST_PROFILE=p4`, omit `--vision` in both commands and use a new directory. The name `p4` denotes the tested text-only configuration, which also worked on the Blackwell producer. The measured HIP profile uses `PCC_TEST_PROFILE=hip`. Never change a fingerprint in an existing file. Use the same model, adapter, draft, context geometry and arithmetic settings on the target. The measured near-limit configuration exceeds the 262,144-token trained context reported by this engine. Test correctness separately on the intended workload.

## Stream an extension

When both ends already have exactly the same parent, transmit only the changed regions. The following local pipe also works over an authenticated SSH channel if the receiver runs at the destination with its own paths.

```bash
set -o pipefail
python3 transfer.py send "$lab/parent/long.slot" "$lab/reply.slot" |
  python3 transfer.py receive "$lab/parent/long.slot" "$lab/rebuilt.slot"
cmp "$lab/reply.slot" "$lab/rebuilt.slot"
```

This reuses complete four-token pages and unchanged ancestor state, and sends the running state and tail uncompressed. A different ancestor chain can invalidate the plan. The receiver checks the base and reconstructed file hashes and refuses to overwrite an existing destination. Use a fresh full copy if the shared base is absent. Digests detect accidental damage. Authentication, ownership and permission to move the data must come from the enclosing application.

## Authenticated side preparations

For a trusted text-only producer, `ranges.save(parent, prepared, delta)`
stores only the regions needed to reconstruct the prepared file. It checks
the token prefix and layout, carries changed ancestor data and compares
every reused span. The older pipe demo is for fixtures with identical
ancestor state. Use the new range path for GPU-prefilled branches.

The optional `side_prefix` module takes a separate dispatch secret and
an independent authorization decision at each endpoint. Use a private
directory, immutable files with mode 0600 and a pinned parent. The source
and receiver must each derive `Scope.for_request` from their trusted job.
The scope binds the owner, exact turn, producer profile, destination,
current permissions, original SHA-256, shared or individual preparation,
and the exact token IDs being added. For a shared prefix stop before any
question. For individual prefill leave the final input token to the decoder.
Never take the receiver's expected scope from the incoming file.

1. On the source, sign the chosen output with `describe(base, child, delta, scope, key)`. Deliver the returned descriptor over the authenticated control channel. Check the quote with `authenticate(offer, scope, key)`.
2. On the destination, instantiate `PrefixPool(directory, key, verify, budget=bytes, floor=bytes)`. The required native verifier accepts a file path, producer profile and expected token count. It must raise on failure. Check the digest, model profile, Loop configuration and text-only decoding bounds.
3. Invoke `pool.install(base, delta, scope, offer, max_cc=limit, cancelled=callback)` with a private staged delta. The receiver verifies the files and native state before atomic publication. The returned transfer estimate uses one CC per started MiB. Reinstalling the same verified object returns zero bytes and zero transfer cost. This is an estimate for an external ledger. The library never debits an account.
4. Use `with pool.pin(base, scope, offer) as path` while loading the verified state. Keep the independent parent pin as well. Shared reader locks exclude eviction and `pool.clear()`. Budgeting covers materialized children. Reserve space for incoming bytes and the original separately.

This opt-in store is isolated from the live WebOS worker pool. Dispatch,
persistent payment reconciliation, parent retention and authorization
remain caller responsibilities. Run `python3 -m unittest -v test_transfer test_side_prefix`
for the offline checks.

## Metered instruction preparation

The optional `gpu_side.py` endpoint uses the existing serial GPU, the native
RESTORE, prefill-only GEN and SAVE commands, and the same `ranges.py` codec.
It uses the gateway's job and transfer records separately from the offline
`PrefixPool` example. The deployed CPU reader supplies the terminal renderer.
The checkpoint contains the exact shared instructions and stops before the
first question. A lookahead token from a fixed preparation prompt is excluded
from the saved IDs. The worker verifies the native reuse count, zero generated
tokens and the complete token sequence in the export before signing.

Stage in a fresh copy of a metered Q4 release with chat-cache support.
Run `python3 install_prefix.py /path/to/staged/serve /path/to/reader` from
this directory. The second directory contains `managed.py` and `pcc_service.py`
from the [compatible reader](https://github.com/CC-David-CC/app-server-play/tree/main/research/cpu).
The same meter module is required on all participating readers. Install
`ranges.py` and `stream_state.py` as the reader's `checkpoint_sharing` package.
No model weights or credentials belong in a release bundle.

Keep the worker private. The signed dispatch binds the order and rendered
body to a specific slot. Only the authenticated gateway can request the
changed bytes. The receiver independently verifies both the parent and
the reconstructed file. A temporary export is removed after sending or
after a 30-minute expiry timer. If the process restarts, a subsequent
preparation reclaims expired exports. The normal generation path is unchanged.
Run `python3 -m unittest -q test_transfer test_side_prefix test_gpu_side`
here for CPU-only protocol tests. See [live results](RESULTS.md).
