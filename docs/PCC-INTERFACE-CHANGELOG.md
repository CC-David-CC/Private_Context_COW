# PCC interface change record

## Optional Q4 worker usage receipts

A metered request requires a request-bound spending authorization before model execution. The worker reports the prefix actually reused from the processor, host memory or disk, newly evaluated input, and accepted output. A local SQLite outbox retains each receipt until the authenticated gateway acknowledges it. Repeated receipt delivery uses the same execution ID. An interrupted process reports its last durable counters. A request with ambiguous counters goes to accounting review.

The worker directory, slot identity and control URL are set with `PCC_METER_DIRECTORY`, `PCC_METER_SLOT`, `PCC_METER_TIER` and `PCC_METER_CONTROL_URL`. Supply private worker and dispatch credentials outside the source tree. Keep the directory private and persistent across service restarts. Run `python3 tools/test_qwen4_meter_outbox.py` to check recovery when other receipts are delayed.

The optional native worker companion runs on Linux. Start `native/qwen4_q4/native_usage_service.py --socket PATH --journal DIRECTORY` under the worker's service account. Give the instrumented llama.cpp worker the same socket and journal directory through `WEBOS_USAGE_SOCKET` and `WEBOS_USAGE_DIRECTORY`. Use a private persistent journal and a per-worker credential directory. The companion identifies the native process by its boot ID, PID and start time. Restarting just the companion leaves a running model request active.

If a native process dies before writing its terminal record, the signed receipt preserves its last measured counters and sets `final_counts` to `false`. A gateway receiving that flag keeps the reservation open for review. A terminal record that was already written can settle after either service restarts. The tests in `tools/test_qwen4_native_usage.py` cover both paths and the ordinary request with an empty inner cache key.

The GPU worker also marks a receipt incomplete if the engine started but never reported its prompt-read boundary. An explicit cold boundary of zero reused tokens permits the worker to report fresh input normally.

A disconnect while waiting for the local generation slot produces a completed accounting record with zero tokens. Run `python tools/test_qwen4_queued_receipt.py /path/to/patched/terminal` with the terminal's Python environment to exercise this queue with an occupied slot.

### Output grants with a shared context window

Use the worker and the terminal patch from the same revision. The requested output and input together must fit 400,000 tokens. The gateway can return a smaller `granted_outputs` allowance to fit available credit. The server enforces it before generating. A gateway without this field can authorize up to 32,768 output tokens under the original contract. A missing grant above that threshold, or an invalid value, stops the request.

The grant covers the whole generation, including additional calls to the engine. A second pass can resume an intact prompt after a forced tool opening. The server checks the final count against the reduced grant and records which tokens came from the engine. A missing or inconsistent count stays unresolved for review. The three outbox allowance tests use a local payment fixture and require no GPU or account.

### Append-only continuations on the paid Q4 worker

A request can span several calls to the engine. The parser can open a required tool or close a reasoning section at its budget. In either case the next prompt extends the previous prompt with the entire retained segment and a server-written prefix. Only the first prompt counts as input. Generated tokens kept across those calls count once. The inserted prefix and any discarded stop use generation space and cost the user zero.

The signed v2 receipt keeps `single_leg` false and can add `append_only` version 1. Each step records its kind, retained engine tokens, inserted tokens and any discarded stop. The tail records engine output in the final segment. The reported total includes every inserted token and discarded stop. The accepted counter excludes both. No text or token IDs appear in this evidence.

The worker issues this evidence only after verifying segment lengths, the extended prompt and the output budget at native termination. A rewrite, a missing prompt measurement or a counter mismatch leaves the receipt for review. An interrupted process continues to use the existing checkpoint and retirement protocol. Install a gateway that understands the additional evidence before deploying the worker. For rollback, restore the worker first and let it finish sending receipts before restoring the gateway.

Apply `native/qwen4_q4/terminal-tip.patch` to the supported terminal frontend and install the matching `worker_meter.py` beside `serve/server.py`. Run `python3 tools/test_qwen4_continuation.py /path/to/patched/terminal`. The local byte-tokenizer and mock engine generated 37 of the 69 tokens in the forced tool case and 12 of 87 in the budget case. Those counts are fixture-specific. The tests also run a single-pass control.

### Let an active reply finish during maintenance

A restart can disconnect QCodex after it has already received tokens. With the default group shutdown, systemd can stop the model engine at the same time as the front end. Configure the server's own drain interval and let the parent process shut down the engine.

Before changing a systemd user unit, test its exact terminal and Python environment in a disposable service. Run the following from the repository root, with the worker environment activated.

```sh
python tools/test_qwen4_user_drain.py /path/to/terminal
```

The test uses the local mock model, stops a temporary unit in the middle of a streamed answer and checks the first answer, its single completion and the final stream marker. A second request must receive HTTP 503 with `server_draining`. It uses no account, GPU or live inference endpoint.

Copy the worker's complete existing `ExecStart` line into a private drop-in, appending `--shutdown-timeout 300` exactly once. Keep all existing arguments, the engine path, profile, meter, host and port. Use the following example as a template. Replace the example command and paths before use.

```ini
[Service]
ExecStart=
ExecStart=/path/to/python /path/to/terminal/serve/server.py --engine strata --config /path/to/profile.json --host 127.0.0.1 --port 18101 --offline --max-queue 0 --shutdown-timeout 300
KillMode=mixed
TimeoutStopSec=345
```

1. Save a private copy of the effective unit and all existing drop-ins. Check that the engine, source files and profile match the intended running process. Rehearse removing just the added drop-in and reloading the old settings.
2. Coordinate with the gateway and viewer operators. Acquire the shared deployment locks. Verify that the target has no live requests, new arrivals, pending meter deliveries or open inference connections. Repeat the check immediately before restarting. Defer the change if work arrives.
3. Activate one worker at a time. Run `systemctl --user daemon-reload` and check the resolved command before restarting that unit. Compare the running command, model, context length, slot, queue limit and profile with the recorded originals. Check the saved receipt for a synthetic call and verify that the other workers stayed available.
4. For rollback, wait for the same quiet conditions and locks, remove only the new drop-in, reload the user manager and restart that single unit. Confirm the original command and profile again.

The five-minute drain is a fallback for a late arrival. A longer active job still needs to finish before maintenance. Keep the public gateway and Responses service up throughout the stream. Once a client has seen output, automatic replay could duplicate a tool or a charge.

## Native Qwen4 Q4 generation on Ada

The opt-in `pcc-qwen4-q4` process accepts packed Qwen4 GGUF weights and streams
token IDs over the resident `READY / GEN / T / DONE` protocol. The Python
launcher accepts a bundle, a worker executable, a context capacity, zero to two
Loop repeats, and MTP depth zero to two. File restore and branch-handle
qualification for this profile are deferred. [Build and profile](QWEN4-Q4-ADA.md)

## Policy for the model-platform refactor

BW and SSS may be rewritten later. Keeping their current interfaces working is
not a release requirement. PCC may change HTTP, Python, CLI, capabilities and
native adapter interfaces deliberately. Document each delta so a future client
author does not need to reconstruct it from implementation commits.

Changing an API does not relax immutable history/controller/identity guarantees.
Persistent formats require their own versioned migration and rollback decision.
Detectable incompatible versions and unsupported request shapes must get clear
errors. Some old clients provide no version and cannot be distinguished; record
those limits and the deployment/version selection that prevents silent semantic
reinterpretation.

## Current status, 2026-11-07

**No runtime interface changes shipped by this planning revision.** Existing
interfaces remain as implemented. The registry, operation contract, errors and
state API in the plan are proposed designs, not callable endpoints.

Planned decision areas, finalized in P01:
- One checked backend registration/factory route across CLI and service.
- Constrained independent operation descriptors instead of inferred support.
- Explicit restore versus reconstruction and complete-state compatibility.
- Versioned errors, cancellation and committed-result recovery semantics.
- Native/Python adapter ownership, leases and complete state manifests.

Do not assign real wire names/version numbers solely from these examples.
Inspect existing negotiation and choose the smallest coherent change.

## Required entry for every implemented change

Copy this template, replace every placeholder, and keep the status truthful:

```text
Change ID / title:
Status: proposed | implemented-unreleased | released | reverted
Source commits / contract version:
Affected surfaces: HTTP / Python import / CLI / capability / native ABI / storage
Problem and reason for change:
Old interface and exact semantics:
New interface and exact semantics:
Old request/example -> response/error:
New request/example -> response/error:
Version negotiation, unsupported-version behavior and unversioned detection limits:
Identity implications (model/profile/controller/codec):
Persisted-data migration: none, or exact loader/converter/rollback requirements
Cancellation, retry, ambiguous commit and resource-lifetime changes:
Current BW impact (HTTP plus imports, if any):
Current SSS impact (HTTP plus imports, if any):
Migration instructions for future clients:
Tests and source/evidence references:
Known limitations and untested consumers:
Removal/deprecation decision, if applicable:
```

Examples use synthetic public fixture data. Do not publish authentication tokens,
private prompts, real machine addresses or filesystem access handoffs. Commit the
reproducible interface tests and reviewed contract changes. Raw operational logs
remain outside source Git.

## Acceptance

The controller checks this record before accepting a slice with interface changes.
The PCC-owned conformance client tests actual version/error/continuation behavior.
“No BW changes” is not evidence of compatibility; compatibility stays untested
unless someone later runs the relevant client. A future rewrite is allowed, and
its author should be able to derive required behavior from this record and tests.

## PCC-CONSTRUCT-001: checked shared backend construction

Status: implemented-unreleased on the model-platform feature branch.
Affected surfaces: internal Python construction and invalid HTTP worker profiles.
See [BACKEND-REGISTRY.md](BACKEND-REGISTRY.md) for source entry points and tests.

Before: BranchingModel selected four known backends and rejected unknown names;
the HTTP worker repeated three constructors and otherwise attempted Strata.
After: both use one lazy checked registry. Known supported constructors receive
the same profile object and arguments. Unknown/malformed names reject with
IntegrityError; native constructor errors propagate without engine fallback.
Legacy native-Llama local loading preserves its default. It has no selected-worker
interface, and HTTP worker construction now explicitly refuses that unsupported
combination rather than attempting Strata with the wrong profile.

No successful wire request/response, capability schema, model/profile identity,
checkpoint format, controller boundary or training operation changes. No persisted
migration or rollback conversion is required. No new inference or training
qualification is granted by registration. Auth, publication and cancellation
semantics remain in their existing owners.

Migration: Python callers may use backend_registry.load_backend(profile,gpu_id)
or continue BranchingModel.load_backend(profile). A custom local registry uses
BackendDefinition and an immutable tuple of definitions. Invalid-profile callers
must select a supported backend and retain its native/profile validation; they
cannot rely on the old fallback. BW/SSS consumer compatibility is not tested or
required for this slice. Unversioned external callers still use the existing API;
no semantic reinterpretation of valid requests is introduced here.

Tests: constructor selection/arguments, unknown-before-import, malformed profiles,
legacy worker refusal, duplicate/custom registration, constructor-error identity,
existing protocol/HTTP capability fixtures, G0 and Python training controls.
Mocked constructors do not prove actual GPU behavior or native math. Native
Qwen3.6 state/API and constrained operation admission remain subsequent work.

## Qwen4 two-frame video input

The Qwen4 integration branch implements `two-frame-cfr-mp4-qwen4-v1` for
opt-in mixed profiles. A text/image profile has its own renderer and execution
identity. The video profile also identifies the selected FFmpeg and FFprobe
executables, projector and media renderer.

Authenticated `GET /cow/info` advertises `two_frame_video` when a compatible
producer is configured. `POST /cow/videos?namespace=NAMESPACE_ID` accepts a
bounded `video/mp4` body with its `X-COW-Content-SHA256` header. It returns a
`video_id` scoped by the upload namespace. Mixed messages accept a part shaped
as `{"type":"video","video_id":"UPLOAD_SHA256"}`. The rendered history stores
the video pad and canonical leased embedding. An image-only profile refuses
video parts and returns 404 at the video upload route.

Strict restoration imports the complete saved frontier under its original
profile. Explicit reconstruction uses the retained embedding and can re-encode
the retained clip through the pinned producer. The native rectangular
embedding state format is shared with images. Existing histories continue to
use their original profile and require no persisted-data converter.

The checked HTTP fixture runs on FP8 source weights and uses a single-stream
MP4 with two frames at 2 fps. Clients should discover the capability before
uploading. The tested BranchWrite version provides still-image attachments.
See the native video test and the Qwen4 loading guide for exact exercised
operations. [Qwen4 loading and video evidence](QWEN4-35B-A3B-LOADING.md)

## Qwen4 native checkpoint identity

Status is implemented on the Qwen4 integration branch. The Python profile and
private worker handshake pin `qwen4-gdn-qsa-ple-v1`. The existing public
checkpoint manifest schema and endpoints continue to carry `model_contract_id`
and `execution_profile_id`.

Earlier Qwen4 direct workers used a generic native file identity tied to the
layout. The new worker includes stored source precision, checkpoint directory,
load plan, and prefill chunk in its file identity. A worker started with a
profile declaring the new codec must report that exact codec. `load` of a raw
file with a different model or execution binding returns a header mismatch
before the stream can write GPU state.

Issue a new pinned profile for the new binary. Images written by earlier direct
workers require their original build and profile. Canonical histories and
controllers still use the existing store schema. A compatible explicit
reconstruction can produce a new materialization from a retained history.
There is no in-place conversion of earlier derived images. Strict restore
continues to require a validated durable manifest and zero native forward work.
Explicit reconstruction for the checked Qwen4 direct profile uses the existing
reconstruction path and reports its forward work. It creates a derived cache
entry. Durable publication remains a separate call.

BranchWrite and SSS callers retain their existing public checkpoint identities
and request shapes. Previous Qwen4 profiles remain pinned to their original
binary and Python runtime. Actual client workflow coverage is tracked
separately from the local codec tests.

See the [recovery probe](../tools/test_qwen4_recovery.py) and
[measured coverage](QWEN4-35B-A3B-LOADING.md#persistent-recovery).

## Qwen4 BranchWrite text operation

Status is implemented for the bounded text workflow on the Qwen4 integration
branch. The existing `/cow/text` and `/cow/grammars` routes and capability
schema serve BranchWrite `0.1.0.dev75` with a pinned native Qwen4 profile.
The profile builder accepts `--reasoning-effort off|low|high|xhigh`. The
owner's choice and preserve-thinking renderer are part of the execution
identity. The existing client checks both model and execution identities.

On earlier Qwen4 profiles the continuation inherited a Flash-specific
assistant-frame format and the grammar adapter expected a GGUF token list.
The new continuation derives the user's suffix from the pinned Qwen4
segment renderer. Inline grammar compilation consumes Qwen4's exact byte
vocabulary and control IDs through the same grammar owner as existing
profiles. The grammar identity stays pinned to a saved controller.

Ordinary direct-worker continuation with a missing source checkpoint returns
an error requesting explicit reconstruction, with the committed branch tip
preserved. Operators can run `BranchingModel.rebuild_materialization` on
compatible retained history using the saved grammar where required, then
publish the derived checkpoint and retry the continuation. Rebuilding reports
its forward work. The new profile pins the changed Python serving sources.
Use the original profile and runtime for existing runs or explicitly rebuild
compatible retained history for a new profile.

The workflow used the [codec probe](../tools/test_qwen4_branchwrite_codec.py)
and the [live BranchWrite fixture](QWEN4-35B-A3B-LOADING.md#branchwrite-text-workflow).
See the separate still-image profile below. Video operations and SSS
integration are pending.

## Qwen4 still-image profile

The existing authenticated `/cow/images` upload and canonical mixed-input
routes now support the native Qwen4 worker with an opt-in profile built with
`--images`. Start the service with `--vision-config` referring to a pinned
`strata-vision` executable, projector, and vocabulary artifact. Discovery
advertises image input when the service has both the mixed profile and encoder.
The grammar and branch routes use their existing shapes.

The mixed profile pins `explicit-image-rows-mrope-v3`, the image-grid
position policy, and the `qwen4-gdn-qsa-ple-mrope-v1` native state format.
Existing text-only runs still require their original profile. A mixed
checkpoint binds the explicit position and image-embedding identities.
Retain the image embedding artifact with the canonical history to enable
explicit reconstruction after checkpoint eviction.

See the [BranchWrite image procedure](QWEN4-35B-A3B-LOADING.md#branchwrite-still-image-workflow)
and the [live client probe](../tools/test_qwen4_branchwrite_image.py).

## Qwen4 greedy MTP profile

Generate an optional device-resident draft plan with `--mtp-device` and a
pinned text profile with `--mtp-depth 1` through `--mtp-depth 4`. Discovery
reports `greedy_mtp` and the worker's checked speculative depth. Unmasked
greedy requests use `mtp-verified-decode`. Constrained and sampled requests
keep the existing consumed-token route. The client uses the same generation
endpoints, progress messages, and cancellation acknowledgment.

The new `qwen4-gdn-qsa-ple-mtp-v1` checkpoint includes the indexed draft cache
and the trunk's last residual. Its execution receipts identify completed
verified windows and count all actual target forwards during the request.
Start a new branch under the pinned mode or explicitly reconstruct compatible
retained input and controller state. Other profiles require their original
checkpoint codec. Native RAM parking of the draft remains unavailable.

## Qwen4 experimental NVFP4 cache

The text profile builder accepts `--nvfp4-kv` on RTX Blackwell. The selected
worker reports `kv_dtype=nvfp4` with `qwen4-gdn-qsa-ple-nvfp4-v1` or
`qwen4-gdn-qsa-ple-mtp-nvfp4-v1`. The profile pins the cache format and the
worker command. Cross-format file imports fail before continuation. The
profile uses the existing fork, checkpoint, generation and recovery routes.
See the measured numerical failures and scope in the
[NVFP4 cache evidence](QWEN4-35B-A3B-LOADING.md#nvfp4-attention-kv-on-blackwell).

## Qwen4 FP8 indexer

The direct worker and profile builder accept `--fp8-indexer` to select an
E4M3 indexer cache. The worker reports `indexer_dtype=fp8` and appends
`-fp8-indexer` before the version suffix in the state codec. Checkpoint
imports bind that codec along with the selected attention KV format.
See the [Blackwell indexer evidence](QWEN4-35B-A3B-LOADING.md#packed-fp8-indexer-on-blackwell).

## Qwen4 BF16 output-head adapter

The Qwen4 integration branch provides `tools/qwen4_head_lora.py capture`
and `train` for the bounded `qwen4-bf16-head-lora-v1` profile. Capture binds
one selected hidden row and its full logits to each frozen base prefix.
Training registers a candidate GGUF and an existing `PCCOPT1` completed-step
file. Continuation requires the exact ordered features, parent candidate,
optimizer settings and cursor. An incomplete request has no approved
candidate. Attachment requires the owner's explicit selection through
`tools/qwen4_profile.py --head-lora ADAPTER` on the BF16 text profile.

A serving contract for that adapter records its digest and has its own
model and execution IDs. Raw native file import also checks the actual
factors associated with the given base. A base request refuses a checkpoint
from the attached profile. Keep the original profile to reopen a base
history with its saved state. The release candidate covers owner CLI training
and the native COW inference routes. See the measured checks and bounds
in the loading guide. [Qwen4 output-head evidence](QWEN4-35B-A3B-LOADING.md#frozen-bf16-output-head-lora)

## Qwen4 durable Python token streams

Build the profile with `tools/qwen4_profile.py --durable-token-stream` to
make `BranchingModel.stream` publish the consumed snapshot's numerical
checkpoint before yielding each token. The operation requires checkpoint
permission on the source history. A save error reaches the caller before
the token is yielded, and an explicit retry can publish the same boundary.
The profile field is part of the execution identity. Use the original
profile for older numerical checkpoints or reconstruct retained history
explicitly for the new profile.

The direct Python stream writes one checkpoint per yielded token. Use the
HTTP request workflow for request-level durable publication.
[Recovery checks](QWEN4-35B-A3B-LOADING.md#durable-python-token-streams)

## Qwen4 recurrent CUDA Graphs

Build the direct text profile with `tools/qwen4_profile.py --recurrent-graphs`
to replay recurrent layer segments as CUDA Graphs. The worker reports
`recurrent_graphs=true` at startup and PCC checks that value against the
profile. The option has its own execution identity and uses the existing
checkpoint codec. The measured profile uses text without MTP. Use the pinned
execution profile for strict PCC checkpoint restoration.
[Decode measurements](QWEN4-35B-A3B-LOADING.md#recurrent-cuda-graphs)

### Optional Q4 chat disk control, version 1

On an opted-in metered worker, the authorization grant may carry a private
per-thread cache scope. Completed ordinary turns replace a rolling disk copy
under the native eviction budget. A saved tip retains its own content key.
The internal signed control action reports existing copies and only removes a
matching generation of the rolling copy. It never flushes shared engine RAM.
A restart permits a disk restore on first use. The native token prefix check
still determines how many tokens the worker actually reuses.
