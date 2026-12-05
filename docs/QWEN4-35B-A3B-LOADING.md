# Qwen4-35B-A3B checkpoint staging

This records native loading, text inference, hot forks, and persistent recovery
for both official checkpoints on CUDA Blackwell. The PCC text service runs the
native branch worker. The Flash Q4 comparison covered one 18-token prefill,
one snapshot capture, and one forced decode frontier.

The packed Qwen4 UD-Q4_K_XL worker has a separate [RTX 4090 build and generation profile](QWEN4-Q4-ADA.md).

## Source and placement

The upstream Strata Q4 work helped verify the 40-block trunk, the separate
MTP layer and eight query heads per KV head. PCC binds the official BF16
and FP8 SafeTensors ranges directly and runs its own branch worker.
[Strata PR #7774, head ac85058](https://github.com/Niko1221/Strata/tree/ac85058cad203cbd5aa2ea726fe2156a162eb0ef)

The importer resolves both source layouts to the same trunk, MTP, vision, and
n-gram tensor roles. It checks SafeTensors index membership, payload coverage,
shape, dtype, block scale shape and values, and padded n-gram extents. It emits
byte ranges into the original read-only shards. The loader uses the existing
device arena and an 8 MiB staging buffer. GPU readback compares the head and tail
of each uploaded range with the corresponding bytes in the source shard.

BF16 trunk weights use BF16 bytes, including the slices of fused routed experts.
The BF16 n-gram table defaults to file-backed ranges. FP8 trunk weights keep
E4M3 bytes and F32 128×128 block scales for routed experts. The FP8 n-gram table
defaults to GPU memory and keeps E4M3 bytes and the separate scalar BF16 scale
in either placement. The loader indexes MTP and vision weights as file-backed
ranges for both profiles. The model loader permutes the GDN value heads to
the engine's modulo pairing order and prepares F32 norms and decay coefficients,
plus the FP16 PLE convolution. The same staging path uploads those transformed
tensors directly, while keeping expert payloads and FP8 scales in source format.

## Native model initialization

Both variants resolved 901 dense tensors and 10,240 routed experts across 40
trunk layers. The descriptor keeps the single MTP layer separate. Each run
read back the head and tail of every uploaded array.

| Native load measurement | BF16 | FP8 |
| --- | ---: | ---: |
| Elapsed seconds with readback | 13.49 | 9.95 |
| GPU arena bytes | 70,078,590,976 | 58,354,660,352 |
| Peak GPU use observed, MiB | 67,417 | 56,235 |
| Peak process RSS observed, KiB | 504,684 | 528,496 |
| Source payload kept file-backed, bytes | 43,571,309,816 | 1,805,282,272 |

The separate Torch comparison read back 14
complete transformed tensors per format. Thirteen were byte-exact and the
largest absolute error in the remaining GDN decay tensor was zero on both
runs. A zero model dimension was refused before GPU allocation. Flash Q4
again matched the baseline byte for byte after the loader was linked into
`strata-branch`.

### N-gram placement and row reads

The trunk, routed experts, token embeddings, and output head stayed in VRAM in
all three profiles. File-backed n-grams use 16 indexed row reads per token
from the original SafeTensors shards through the OS page cache, with 8 KiB of
decoded rows staged in system RAM. Device-resident rows are gathered and
dequantized on the GPU. Placement is selected when generating the load plan.

| Source | Table placement | GPU arena, GiB | Exact n-gram values |
| --- | --- | ---: | ---: |
| BF16 | File-backed | 65.27 | 20,480 / 20,480 |
| FP8 | GPU | 54.35 | 20,480 / 20,480 |
| FP8 | File-backed | 35.27 | 20,480 / 20,480 |

The independent Torch comparison used 10 tokens per profile, including repeats,
an EOS boundary, and a high vocabulary ID. The FP8 file-backed plan freed
19.07 GiB of the GPU arena. Using the same sequence in the full forward, FP8
produced byte-identical logits in either placement. Placement is chosen when
creating the model plan. Buffered row reads can use the operating system's
file cache in host RAM.

On the optimized CUDA build, five matched 512-token decode trials per arm
measured 106.88 tok/s with GPU n-grams and 97.18 tok/s with file-backed
n-grams. The generation IDs and the 248,320 forced frontier logits matched
exactly. This raw native measurement used ordinary greedy decoding with FP16
attention K/V and an F32 indexer. Each worker warmed up before timing.

### Routed experts in system RAM

On CUDA devices with concurrent managed access, `--host-expert-layers N`
keeps routed weights and their FP8 scales from the last N trunk layers in
system RAM. The existing GPU expert kernels read the same checkpoint bytes
over PCIe. Dense weights and the optional MTP draft retain device placement.
The plan digest pins the choice in the PCC execution profile.

For a 24 GiB RTX 4090, generate an FP8 plan with file-backed n-grams and
room for attention and worker state.

```sh
python3 tools/qwen4_checkpoint.py "$CHECKPOINT" --model-plan "$WORK/qwen4-24g.model" \
  --ngram-placement file --host-expert-layers 24
"$BUILD/strata-branch" --qwen4-load-only "$CHECKPOINT" "$WORK/qwen4-24g.model"
```

Build for the RTX 4090 with `-DCMAKE_CUDA_ARCHITECTURES=89`. Load-only
reports `arena_bytes` for VRAM and `host_arena_bytes` for the expert allocation
in RAM. Use the same plan when creating the PCC profile.

With CUDA 13.4 on an RTX 4090, the official FP8 plan with file-backed
n-grams needed a 35.27 GiB GPU weight arena before offload. Moving 24 expert
layers to RAM reduced the GPU weight arena to 17.27 GiB and used 18.00 GiB
for the host arena. Moving 20 or 24 layers produced identical full logits
at all ten stock frontiers and all four two-pass universal Loop frontiers.
The independent Torch Loop reference matched the top five at each of the
four positions, with 0.000215 maximum absolute error and 0.0000311 maximum
RMS error.

With a 512-token profile and a 67-token parent, a fresh PCC worker restored
both Loop siblings with zero prefix forwards. Their full logits, sampled
continuations and controller states matched the uninterrupted worker.
The authenticated BranchWrite test resumed from the durable shared pool
after HTTP restart, preserved the grammar sibling, and rebuilt an evicted
checkpoint with 79 trunk forwards. The rebuilt logits matched byte for byte.

With the draft layer on the GPU, Loop MTP depths one and two reproduced
serial Loop's generated IDs and full logits on both sides of the thinking
marker. Each cold continuation reproduced the saved state and took zero
target or draft prefix forwards. G0 passed 58 tests, the checkpoint importer
passed four, and 11 CUDA tests passed. The Blackwell FP8-indexer test skipped
on the RTX 4090.

### Short token-frontier probe

The direct session path runs the PLE, QSA, GDN, resident routed experts,
shared experts and output head. It uses F32 activations, FP16 attention KV,
and the original BF16 or block-scaled E4M3 routed weights. The FP8 probe
dequantizes selected expert weights during projection and accumulates in
F32. The Torch comparison streams one layer at a time from the original
shards, uses the Transformers Qwen4-Exp text layers, and rounds its
attention K and V to the same FP16 precision. Its FP8 reference expands
each checkpoint scale to the corresponding 128×128 block before projection.
The reference used Transformers 5.24.1, Torch 2.14.0+cu132 and SafeTensors
0.8.0. The Qwen4-Exp modeling file had SHA-256
`5da1c973d2db618d22d58097ca6b76d29c16db6b1f93a1ff914e52fcb9ce3e22`.

| Torch comparison across 10 forced tokens | BF16 | FP8 |
| --- | ---: | ---: |
| Full-vocabulary logits compared | 2,483,200 | 2,483,200 |
| Next-token argmax agreement | 10 / 10 | 10 / 10 |
| Top-five set agreement | 10 / 10 | 10 / 10 |
| Largest per-frontier mean absolute logit error | 0.000211 | 0.000212 |
| Largest per-frontier RMS logit error | 0.000259 | 0.000268 |
| Largest absolute logit error | 0.001511 | 0.001375 |
| Largest absolute PLE residual error | 0.00000036 | 0.00000042 |
| Largest absolute PLE history error | 0.00000287 | 0.00000192 |

The fixture IDs are `5 123 123 248044 88 248044 248044 88 1045 248319`.
The CUDA selector also matched a CPU whole-block sort across 16 positions
spanning the 2,048-cell budget, including ties and each incomplete-tail size.
The existing conversation snapshot test
reports `growth never reallocates the retained payload` on both the base
revision and this build. The Flash Q4 live case still compares byte-for-byte
after its prefill, capture and decode.

### Native branch worker and HTTP text

The Qwen4 worker uses PCC's existing request protocol and controller. It
receipts default prompt requests as `serial-prefill` and generated or forced
tokens as `direct-decode`. An opt-in chunked schedule receipts prefill as
`layer-prefill`. It runs all rows in a chunk through each layer before moving
to the next layer, using the same per-token CUDA operators. Serving uses the
pinned Qwen4 segment renderer and stop IDs 248046 and 248044.

On the same RTX PRO 6000, a 58-token chat prompt asked for an explanation of
virtual memory and copy-on-write. Each variant generated 512 tokens twice,
with identical token IDs on repeat. The counts below come from the consumed
token stream including acknowledgement overhead, after checkpoint startup.
The 512-token timing run disabled early stopping. Separate checks cancelled
after three tokens and stopped on a supplied single-token stop ID.

| Native branch worker | BF16 | FP8 |
| --- | ---: | ---: |
| Serial prefill wall seconds | 0.589 | 0.517 |
| Generated tokens/s, first run | 92.18 | 97.23 |
| First generated token after prefill, ms | 12.05 | 10.52 |
| 4,096-token split feed and forced decode, seconds | 35.78 | 36.69 |

Each 4,096-token frontier was byte-identical for a single feed and for
multiple feeds split across the 2,048-token sparse-attention boundary.
The cutoff accepted exactly 4,096 tokens and refused one extra decode.
For each checkpoint, a loopback PCC HTTP client created a text context
and consumed a 32-token streamed answer through its terminal completion.
The FP8 HTTP test also passed with layer-major prefill enabled.
G0 passed 58 tests, the existing HTTP suite passed 15 tests, and the live
Flash Q4 regression reproduced all 248,320 logits byte for byte.
In a second 4,096-token fixture, the 32-token layer-major schedule also
matched the entire serial frontier byte for byte for both source formats.
Layer-major prefill took 27.56 seconds for FP8 and 29.98 seconds for BF16,
compared with 36.71 and 35.81 seconds in separate serial worker processes.
The requests were split around the sparse selection boundary. Both profiles
also matched all 248,320 logits byte for byte at 16,384 consumed tokens.
FP8 took 114.20 seconds layer-major and 149.29 seconds serial. BF16 took
123.32 seconds layer-major and 145.16 seconds serial. The context limit
refused the next token at both tested lengths. An independent Torch
comparison at 2,055 tokens matched the top-five set and next-token
argmax for both formats. RMS and maximum absolute errors were 0.01499
and 0.07446 for BF16 and 0.13114 and 0.76255 for FP8. Both exceed the
predeclared 0.005 RMS and 0.05 absolute bounds. In the FP8 trace, the
sparse key selections matched at all 11 inspected positions across
10 attention layers. At layer 22, position 2,047, the reference separated
its eighth and ninth expert scores by 0.000178 and the workers chose
different eighth experts. Medium cross-engine numerical qualification
remains open.

### FP32 rotary table

The Qwen4 branch worker now rounds inverse frequencies and angles in FP32
and evaluates cosine and sine in separate device kernels. The first 2,055
positions at 32 rotary pairs matched all 131,520 pinned Torch values exactly
on Blackwell. A host FP32 table differed by up to one ULP and did not pass
the FP8 medium comparison.

| Revised text implementation | BF16 | FP8 |
| --- | ---: | ---: |
| Max absolute error across the original ten short frontiers | 0.001563 | 0.001790 |
| Largest per-frontier RMS error in the short fixture | 0.000275 | 0.000316 |
| Max absolute error at the original 2,055-token frontier | 0.768453 | 0.019760 |
| RMS error at the original 2,055-token frontier | 0.136949 | 0.003245 |
| Frozen 2,055-token numeric check | Fail | Pass |

Top-one and top-five set agreement held across all the reported comparisons.
The BF16 medium fixture diverged first at token position 76, layer 36. Its
eighth and ninth reference expert scores differed by `1.81e-5` and native
rounded scores reversed their order. At position 277, layer 24, another
route changed across a `4.29e-6` score margin. The BF16 result remains outside
the frozen bounds and its deviation increased with the revised table. The
revision pins the new rotary arithmetic in the execution profile and raw
state identity. Earlier derived states need their original profile or explicit
reconstruction. The Flash Q4 SHA-256 was reproduced, and both CUDA RoPE and
eight-head QSA parity tests passed.

Recomputing the two contested router dot products in FP64 on the measured
inputs preserved each worker's expert choice. The position-76 margin was
`+1.77e-5` with the reference input and `-2.08e-5` with the native input.
The position-277 margins were `+5.71e-6` and `-9.20e-7`. The first route
disagreements were already present in the router inputs.

A separate BF16 trace retained native and Torch Q, K, V and pre-gate
attention outputs at positions 76 and 277 across the first six QSA layers.
For FP16 KV at layer 3, position 76, the pre-cache V inputs differed by
`5.10e-7` RMS and the expanded FP16 values differed by `1.00e-5` RMS.
FP64 attention with each engine's own inputs reproduced their output
difference of `2.61e-6` RMS. Native attention differed from the same-input
FP64 computation by at most `9.35e-8` RMS across the 12 sampled FP16 cases.
The 2,055-token BF16 frontier still exceeded the frozen logit bounds.

An isolated comparison tried the existing CUDA QSA norm and gate, the
unfused CUDA GDN path, and the fused CUDA GDN path against the same Torch
frontier. With FP16 KV the best result came from fused GDN, with `0.04719`
maximum absolute error and `0.00927` RMS. The RMS limit remains `0.005`.
All three alternatives increased the RMS with NVFP4 KV. These runs were
arithmetic diagnostics. The released text profile retains its measured
arithmetic and frozen gate results.

### Hot fork evidence

The native worker uses the existing CUDA VMM page tables for attention K/V
and the pooled indexer keys. Each retained image carries its own GDN
recurrent and convolution state, PLE convolution history, indexer tail,
spare key and block cursor, consumed IDs and frontier logits. PLE token
predecessors come from consumed IDs on restore. Each next token begins
from its own embedding. The Qwen4 model instance owns the read-only trunk,
routed weights and lexical table bindings for the lifetime of the worker.

For each checkpoint on the RTX PRO 6000, the test drove a 2,051-token root
through divergent siblings, a nested continuation, reordering, and a root
continuation. It compared six full logit frontiers with four separately
launched fresh-history processes. Every comparison was byte-exact. Page
audits confirmed that both retained root handles preserved identical
bytes and that both siblings held the same unchanged physical pages.

| Per checkpoint | Result |
| --- | ---: |
| Root physical cache pages | 50 |
| Physical page size | 2 MiB |
| Unchanged pages shared with both siblings | 20 |
| Private tail bytes copied per initial sibling append | 60 MiB |
| Prefix tokens recomputed on hot restores | 0 |
| Live cache page bytes after release and reset | 0 |

The independent CUDA page allocation test passed. The conversation snapshot
fixture now checks that growth retains an unchanged host page and that a
rewind into that page creates a separate allocation. The original fixture
had expected the retained pointer even when a rewind dirtied the first
page. With both assertions in place the fixture passed on llm-60.
The hot fork exercise covers the native page and running-state boundary.
Full PCC G1–G5 certification and broader interleaving remain open.

### Persistent recovery

The same native codec saves the GDN, QSA, indexer and PLE state. PCC's durable
manifest also binds the complete model and execution identities, immutable
history, canonical controller through its snapshot ID, and next logits. The
native file header checks its own model and layout fingerprints before import.
The Qwen4 fingerprint includes source precision, canonical checkpoint path,
model plan and prefill chunk. Recovery was exercised with the same files,
build, and GPU on a local POSIX filesystem after `SIGKILL` of the native worker.

Separate runs saved a 2,051-token root and two divergent frontiers at 2,055
and 2,056 tokens. Each save used 111,833,404 to 111,925,584 bytes including the
248,320 FP32 logits. Save time was 0.308–0.359 s and strict restore time was
0.330–0.356 s across both formats with serial prefill. Each strict restore
recorded zero prefix forwards. The resumed sampled branch matched the
uninterrupted tokens, controller, snapshot identity, and every next logit.
Four fresh native processes per format independently recomputed the saved
frontiers and the sampled continuation from complete token histories. All
eight comparisons were byte-exact. Host parking stored 110,840,124 state
bytes for the root, and reactivation preserved its logits at zero forward cost.

Both profiles refused changed and truncated payloads, stale model, execution
and schedule metadata, a read-only principal's restore and save requests, and
an interrupted save before manifest publication. Repeating a save preserved
the manifest bytes. Both raw workers refused state written by the other
precision profile with zero forwards and zero imported bytes. Removing a
branch's numerical manifest left its canonical history and controller
available. Strict restore and ordinary access refused the missing
materialization at zero forward cost. Explicit reconstruction of the idle
branch replayed 2,056 tokens in 17.83–18.34 s and reproduced its full logit
frontier. The replay reports its forward work and retains the new
materialization in the derived cache. A new durable save is a separate operation.

On restart the coordinator rediscovered exactly the three published disk
checkpoints for each profile. The fault-injected save had no inventory entry.
The 109 focused CPU checks and 58 G0 reference tests passed. The live Flash Q4
prefill, capture, and decode matched the original 248,320-logit SHA-256.

The recovery measurements cover local process death. The native codec binding
changes at this check-in. Earlier experimental Qwen4 images require the build
and profile that wrote them. Reuse the canonical history on an explicitly
compatible reconstruction or migration path. Peer transfer, power-loss
durability, and cross-GPU portability remain unqualified.

### BranchWrite text workflow

BranchWrite `0.1.0.dev75` at `1aaa28e968bdad83a364f055c46ea5f3e0d32874`
connected to an authenticated native FP8 PCC worker. Discovery checked the
model and execution profile IDs. The client tried two fixes for a synthetic
calculator that subtracted its arguments. Its first candidate used `a + b`.
Its second used `sum((a, b))`. Both used the file and shell tools in separate
owned workspaces and passed both `unittest` cases. The original project kept
its original source. BranchWrite reopened the interrupted workflow after PCC
restarted and selected the first verified candidate.

A separate live continuation used the selected candidate as its source. Its
first model turn after restart loaded the source through the disk-backed
checkpoint pool. After eviction, a normal continuation refused the request
before moving the branch. The operator explicitly reconstructed all 3,375
source tokens and published a new materialization. The rebuild matched the
full source logits and controller. The following BranchWrite request produced
the same answer token IDs and preserved its source branch head. The client
refused a mismatched model identity and unauthenticated discovery returned
HTTP 401.

The official segment and grammar probe passed for both source checkpoints.
It checked the four pinned reasoning-effort choices, preservation of earlier
reasoning in the template, literal control-looking text, a completed answer,
and a constrained thinking boundary. The live coding workflow used the FP8
profile with reasoning effort off. A second live FP8 profile used high effort
for two constrained thinking turns. Both closed their four-token reasoning
budget and returned the requested final text. The second preserved all 42
previous tokens. A cancelled stream kept its original branch head. Image
admission requires a separate image-enabled profile and encoder config.

The vLLM reference worker also passed authenticated greedy text on both
checkpoints. PCC reused the resident vLLM snapshot for an eight-token fork,
so only the final logit row crossed to the driver. A fresh server reopening
the saved source transferred two rows, reproduced the fork's eight IDs and
full final logits, and ran zero prefix forwards. Through the HTTP create
path, all four 67- and 2,055-token rows matched independent Torch.
[Resident text and recovery receipt](../experimental/branching_context/evidence/runs/qwen4-vllm-resident-text-20261204.json)

Both vLLM reference profiles also passed an authenticated constrained-text
fork. BranchWrite saved the parser after two generated tokens. A fresh
server matched the uninterrupted answer and its complete final logits with
five new forwards and zero prefix replay. A missing numerical checkpoint
required explicit reconstruction, which reproduced its entire payload in
30 forwards on each profile.
[Grammar and reconstruction receipt](../experimental/branching_context/evidence/runs/qwen4-vllm-grammar-text-20261204.json)

On the vLLM FP8 worker, the BranchWrite CLI also completed the two-candidate
calculator repair across a server restart. Both private workspaces passed
their two tests and BranchWrite selected the first. All eight model calls
forwarded exactly the newly appended and generated positions. Both FP8
and BF16 passed the explicit greedy grammar-controller restart.
[CLI and controller results](../experimental/branching_context/evidence/runs/qwen4-vllm-grammar-text-20261204.json)

### BranchWrite still-image workflow

Both official source checkpoints produced the same 333 vision tensors. The
pinned native CPU projector converted a synthetic 256 × 256 RGB image to
64 rows in an 8 × 8 merged grid. Compared with the Torch vision encoder, the
131,072 FP32 embedding values had a maximum absolute error of 0.004680 and an
RMS error of 0.000443. The fixture uses a small grid to exercise the input
path. Image grounding accuracy was outside this test.

At a 103-cell mixed prompt, the native three-axis position IDs and rotary
cursor matched the official processor. The independent Torch text oracle
used the same qualified image embeddings. All 248,320 next-token logits
were finite and the argmax and top-five sets matched for both checkpoints.
The maximum absolute error and RMS were 0.000612 and 0.0000990 for FP8,
and 0.000524 and 0.0000959 for BF16. Both had byte-exact forced continuation
after hot and cold restore. A wrong embedding digest was refused before
forward work. The live legacy Flash Q4 text regression matched its original
full-logit SHA-256.

The authenticated BranchWrite client uploaded the image and produced two
constrained answers from separate forks. The source stayed fixed and both
forks kept the same canonical image span. After a PCC restart, the next
text turn loaded its source from the disk-backed shared pool. Strict restore
did zero prefix forwards. A deliberate eviction made strict restore fail
without forwards. Explicit reconstruction consumed 123 retained cells and
recovered identical full logits, history, and controller for both source
profiles. Invalid image bytes were rejected at the upload route. The 49
focused vision, grammar, and HTTP checks and all 58 G0 checks passed.

In this configuration the text weights and routed experts stay on the GPU
and the CPU projector loads its own derived F32 vision weights. The native
text worker reads retained embeddings through the existing image artifacts
store.

The vLLM reference worker also consumed those 64 retained embeddings. On
the 103-position image prompt, each official checkpoint matched every one
of the 248,320 independent Torch logits. At 2,055 positions BF16 again
matched exactly. FP8's original prefill differed by 0.765625 maximum and
0.147672 RMS. At layer 3, position 2,054 the sparse indexer excluded a
different four-token group. Matching the reference's BF16 rotary rounding
for indexer queries and pooled keys corrected the long FP8 result. All
four image frontiers then matched independent Torch exactly. On all four
runs, a fresh vLLM worker read the disk checkpoint without requesting
the embedding and reproduced eight more tokens and their full logits
with zero prefix forwards. At 2,055 positions each precision refused an
older image arithmetic profile before running a forward.
[vLLM retained-image receipt](../experimental/branching_context/evidence/runs/qwen4-vllm-image-restore-20261204.json)

On both vLLM reference profiles an authenticated BranchWrite client
uploaded two distinct still images. A new server opened the 105-position
branch from disk and appended the second image and its answer in 84 new
forwards. The warm and restarted branches matched across all 248,320
terminal logits. A control with a different second image changed the
terminal row at the same generated token IDs. After removing numerical
checkpoints, explicit reconstruction recovered the exact original
payloads at 103 and 189 positions.
[Authenticated image receipt](../experimental/branching_context/evidence/runs/qwen4-vllm-branchwrite-image-20261205.json)

The tested source revisions were [`849378c8db0d4537b7c6731738147378729d8920`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)
and [`4d35041fcd017a5608bd83bb65388757919d029c`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/4d35041fcd017a5608bd83bb65388757919d029c).
The local shard checksum lists are retained with the run outputs.

### Bounded two-frame video

The FP8 video profile accepts a single-stream MP4 clip with exactly two
frames at 2 fps. Width and height must be multiples of 32 between 64 and 512.
The pinned CPU projector decodes both frames and uses the temporal patch
weights to produce one grid. A 256 × 256 clip produced 64 rows and 131,072
FP32 values. Against the pinned Torch video encoder the maximum absolute
embedding error was 0.004742 and the RMS was 0.000455. The native embeddings
differed measurably from encoding either frame as a still image. The official
processor yielded the same `<0.2 seconds>` marker and the same three-axis
positions as the mixed renderer. Literal `<|video_pad|>` in user text stayed
ordinary text.

The authenticated PCC conformance client uploaded the clip, forked two
distinct text follow-ups and rejected a forged upload digest. Both forks
retained the original video span. A new worker strictly restored a fork
with zero prefix forwards. After the materialization was removed, explicit
reconstruction consumed 134 cells and recovered identical full logits,
history and controller. A separate cold projector call reproduced the
embedding file byte for byte. The pinned BranchWrite client at
`1aaa28e968bdad83a364f055c46ea5f3e0d32874` exposes image attachment. The video
fixture used the PCC HTTP route directly.

An independent Torch replay of those 134 cells reproduced the native
position digest, argmax and top-five token set. All 248,320 logits were
finite. The maximum absolute logit error was 0.002069 and RMS was 0.000406.

The vLLM integration also accepts this clip through PCC's authenticated
upload route. The pinned BranchWrite client passes its video ID through
the typed context API and performs the streaming, cancellation and branch
operations. Both official reference workers matched all 248,320 independent
Torch logits at their 108-position roots. Each fresh server consumed 20 new
positions with zero prefix forwards and reproduced its warm 128-position
frontier. After numerical eviction, explicit reconstruction recovered
both original payloads. The corruption control flipped a single byte in
each numerical file while preserving its length.
[vLLM video receipt](../experimental/branching_context/evidence/runs/qwen4-vllm-branchwrite-video-20261205.json)

### vLLM reference MTP

The public vLLM engine used the official draft model at depths one
through three. Both weight formats matched their depth-zero greedy IDs
and all nine full rows at 67 and 2,055 prompt tokens. Each prompt
frontier also matched independent Torch. The reference target verifies
each draft with the same one-token arithmetic and attention length as
depth zero. With synchronous scheduling, the accepted length selects the
recurrent state for the next native verification window.

The depth-three worker can restore the target and draft after a rejected
proposal in a new process. The saved state includes the accepted length
and pending proposals. The fix to restore the original prompt length
separately from sampled IDs was necessary for the long FP8 fixture.
The authenticated PCC API at vLLM `8296a264d` and PCC `4706829` also
passed streaming, cancellation and a durable fork at depths one through
three. In all six cases a fresh server reproduced eight depth-zero token
IDs and the terminal row with zero prefix forwards. At depth one both
formats accepted all four proposed drafts, and at depth two both
accepted six of six. At depth three BF16 accepted six of six and FP8
accepted five of six. In separate direct PCC turns, both formats reopened
at positions 69 and 2,057 for all three depths. Every cut matched the
depth-zero full row, and all 12 resumed turns reproduced the warm
controller, verification schedule, six token IDs and terminal logits.
Depth-three grammar replay selected five legal tokens in five forwards
after a two-token cut. Both missing-checkpoint reconstructions reproduced
the original payload after 30 forwards. Divergent branches at positions
2,176 and 2,177 then reopened in reverse order with zero prefix forwards
and matched the full depth-zero terminal rows at 2,181. Both precisions
also passed the final MTP-off HTTP regression.
[PCC service results](../experimental/branching_context/evidence/runs/qwen4-vllm-mtp-service-20261205.json)
[GPU measurements and window hashes](../experimental/branching_context/evidence/runs/qwen4-vllm-reference-mtp-20261205.json)
[vLLM check-in 06](https://github.com/CC-David-CC/vllm/blob/pcc-qwen4-durable-restore/checkins/06-vllm-mtp.md)

### Native MTP draft and greedy verification

The opt-in `--mtp-device` model plan uploads the trained one-layer draft
from the same official snapshot. The added source payload is approximately
1.60 GiB for BF16 and 0.85 GiB for FP8 including scales. The draft uses the
resident trunk embedding and language head, and owns its QSA projections,
experts, residual projections, and output mixer. The ordinary plan keeps
the draft tensors file-backed.

The draft oracle used the independent Torch trunk residuals, official draft
weights, shifted input tokens, and the shared language head. For each source
precision, all 2,234,880 logits from nine frontiers agreed on argmax and all
five top candidates in both the teacher-forced and four-step recurrent runs.
The largest absolute error and RMS across both depth fixtures were 0.009511
and 0.001131 for FP8, and 0.004949 and 0.000965 for BF16. These draft fixtures
use short prefixes. The 2,055-token BF16 trunk gate retains its status above.

The standalone greedy verifier compares a native draft window with the
ordinary target. Only the verified prefix enters the consumed boundary. On
rejection, the verifier clears tentative K/V rows and restores the accepted
row's running state and indexer spare from GPU scratch. A CUDA test exercised
complete and partial rejection across a physical page boundary while a
frozen source was live. The source, history, and frontier stayed intact.

Each decode run below generated 192 tokens on the RTX PRO 6000 Blackwell.
All depths matched the serial token IDs and all 248,320 final logits byte
for byte. Times exclude model loading and prefill. The short fixture has a
ten-token prompt and repeats a simple pattern, giving high draft acceptance.
The coding fixture is a 74-token official chat prompt for a Python tool
dispatcher and tests. Each number in the first table is from one run with
the earlier verifier that recomputed accepted cells after rejection.

| Source and fixture | Serial tok/s | Depth 1 | Depth 2 | Depth 3 | Depth 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP8 short | 100.80 | 107.05 | 109.27 | 110.16 | 110.49 |
| BF16 short | 102.89 | 105.02 | 103.54 | 69.54 | 65.68 |
| FP8 coding | 100.52 | 97.04 | 70.99 | 53.10 | 42.35 |
| BF16 coding | 95.99 | 87.85 | 65.09 | 50.12 | 39.89 |

At depth 4, FP8 accepted 38 of 40 offers at each depth on the short
fixture. The coding prompt accepted 61, 40, 14, and 3 of 73 offers at
depths 1 through 4. It rejected 70 windows and replayed 176 previously
verified target cells inside those windows. This replay is counted as
verification work. The prompt prefix stayed resident.

A forced stop at the second generated token produced identical EOS behavior
and logits at depths 0 and 4 for both checkpoints. One FP8 case started from
2,047 prompt cells and crossed the sparse-attention boundary with 40 generated
cells. The depth-4 run rolled back 13 windows and matched every generated ID
and the full final logits from the freshly loaded serial worker.

With the accepted state kept on-device, both checkpoints again matched every
generated ID and final logit on both fixtures. FP8 depth 4 reduced coding
verification work from 542 to 366 target forwards for 192 delivered tokens.
The sparse-boundary fixture kept the same 13 rollbacks, reduced work from
105 to 67 target forwards for 40 delivered tokens, and matched serial again.
Both measured runs recorded zero target-cell replay on the new verifier.

Five interleaved FP8 coding runs at depths zero and one gave median decode
rates of 100.50 and 102.73 tok/s. All five depth-one trials were faster than
their serial pair, with byte-identical committed output. One short depth-four
run reached 111.13 tok/s versus 100.82 serial. In the single BF16 coding run,
depth one reached 94.64 tok/s versus 95.71 serial. Depth four still slowed
the coding fixture in both formats, at 60.75 tok/s FP8 and 57.01 tok/s BF16.

An opt-in `--mtp-depth` PCC profile now uses the same verified window in the
native greedy streaming route. Each emitted token is within the target's
verified prefix. Cancellation restricts the active window to the last
emitted cell before the worker completes the request. The work receipt
counts discarded target rows separately from committed output. The native
probe cancelled at five boundaries for each checkpoint at both 10- and
2,047-cell prefixes. It recovered serial token IDs and full final logits at
each boundary and continued from fresh-process disk restores with zero
prefix forwards.

The draft cache shares the trunk's branch handle and keeps one fewer
committed cell. Native disk state includes indexed draft K/V, the draft's
running indexer state, and the final trunk residual needed for the next
proposal. For both checkpoints, a 2,051-cell test wrote 115,340,200 bytes
of native state. Hot and cold restoration followed by a four-cell suffix
reproduced the checkpoint bytes and full logits. The ordinary text codec
refused the draft-bearing checkpoint before forward work.

With this profile, the authenticated BranchWrite client generated 24 greedy
tokens in eight verified windows per checkpoint and completed a separate
grammar-controlled sibling. The source remained fixed. After a server
restart, the same client continued the greedy branch from the durable shared
pool. Deliberate numerical eviction required explicit reconstruction of 80
cells in both runs. The full logits, history, and controller matched the
saved boundary. The legacy Flash Q4 regression reproduced its original
248,320 logits byte for byte. The CPU session-file golden bytes and focused
CUDA page, session, and snapshot tests passed.

The profile speculates on unmasked greedy requests. Grammar selection and
sampling use the consumed-token controller route with draft state maintained
for subsequent requests. Speculative grammar and stochastic selection remain
unqualified.

## Results

One staged load per checkpoint with GPU readback enabled on an RTX PRO 6000
Blackwell, CUDA 13.5.37, NVIDIA driver 620.70.06, and GCC 15.2.0. Base PCC
revision `509603d79520e5b3e585ed3777242fc341978830` used the pinned ggml revision
`3cf03257f219afbe7334045ff7c6a06ac68c627d`.

| Measurement | BF16 | FP8 |
| --- | ---: | ---: |
| SafeTensors shards | 33 | 33 |
| Source tensors | 1,466 | 64,361 |
| Source tensor bytes | 113,646,523,896 | 60,156,564,986 |
| Mapped ranges | 32,883 | 64,372 |
| FP8 scale tensors checked | 0 | 31,489 |
| Ranges uploaded | 31,621 | 62,473 |
| Uploaded bytes | 70,075,214,080 | 58,351,282,714 |
| GPU arena bytes | 70,075,225,600 | 58,351,294,976 |
| GPU readback bytes compared exactly | 4,043,648 | 7,992,474 |
| Peak GPU memory observed, MiB | 67,413 | 56,233 |
| Peak process RSS observed, KiB | 248,076 | 277,408 |
| Staging wall time with readback, seconds | 10.71 | 9.68 |

Independent SafeTensors and Torch checks passed 11 BF16 comparisons and 47
FP8 comparisons across routed expert slices, FP8 block boundaries, and the fused
QSA index projection. The official Transformers tokenizer agreed with all 16
fixtures and all 370 token IDs in each snapshot. The corpus includes Unicode,
empty content, tool calls and results, text resembling control tokens, and
reasoning controls. The prescribed tokenizer and segment-renderer files are
checked by SHA-256.

G0 passed 58 reference tests. The three source-range unit tests, four GGUF and
native weight layout tests, and 11 Flash tokenizer tests passed. The native loader rejected a
duplicate range and a missing FP8 scale before allocation. The Flash Q4
candidate produced 248,320 finite logits and matched the baseline frontier byte
for byte, SHA-256 `6d50f928790d4b1bc55b33996fc89c112a05773272f4addcc3f3880f7b41c2e7`.
A separate initial IQ3 startup attempt rejected its `token_embd.weight` through
the baseline loader. The Q4 regression used the existing Q4 profile. HIP
configuration stopped at discovery of the ROCm toolchain. SYCL uses a separate
build path. Qwen4 G1–G5 validation remains pending.

SHA-256 of the private staging run output is
`81f461aabcdf42d75abf7ed9a4dba8942e43506186a1ee70b8b3c01c7210142d`.
The official tokenizer fixture digest for each checkpoint is
`5bffc29d3489e537f0f4e4319bac9ab8270ef8fd84a0fc241e872d432acc908d`.

An independent vLLM V1 rerun at `f247de72b` used the FP8 snapshot, three-token
MTP, NVFP4 KV, FP8 indexer KV, and GPU-resident n-gram weights. Across five
512-token requests the medians were 206.55 generated tokens/s during decode,
204.85 tokens/s end to end, and 25.35 ms time to first token. One four-client
trial, with 512 generated tokens per client, delivered 534.93 tokens/s
aggregate end to end. This is a reference result for later PCC comparisons.

### Blackwell bandwidth estimate

The FP8 source layout accounts for 4,633,585,920 bytes of dense trunk and
output-head weights per ordinary forward, plus 1,006,878,720 bytes for eight
routed experts per layer and their scales. Streaming those weights once per
generated token at the card's rated 1,792 GB/s gives about 318 tokens/s. The
estimate excludes KV, indexer, n-gram and activation traffic, and assumes the
full rated bandwidth is usable. Batching and speculative verification change
weight reuse and delivered tokens per forward. Check-in 07 should measure DRAM
bytes per delivered token and bandwidth utilization for each verified schedule.
[NVIDIA RTX PRO 6000 specifications](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/)

### Blackwell E4M3 expert conversion

Set `STRATA_QWEN4_FP8_NATIVE=1` when building the execution profile to
select paired E4M3 conversion in the gate/up and down expert projections
on SM 12.0 or later. The kernels read E4M3 and F32 block scales directly
from the source weights in VRAM. They convert pairs with
`cvt.rn.f16x2.e4m3x2`, apply the scale in F32, and keep the established F32
FMA and reduction order. Dense projections still use BF16 weights. This
optimization accelerates conversion ahead of the F32 MACs.

On the RTX PRO 6000, CUPTI recorded 522.33 ms of summed GPU kernel time for
one coding run of 58 prompt and generated cells. Dense BF16 projections
accounted for 222.25 ms, GDN steps for 83.83 ms, and the two routed expert
projections for 98.81 ms. With the conversion enabled, the trace recorded
4,640 launches of the paired-conversion expert kernels. Their combined time
fell to 46.58 ms and summed GPU kernel time fell to 469.98 ms. The trace
measured kernel time. It supplied no hardware DRAM counters.

Five interleaved 192-generation-token coding runs per arm measured a median
101.01 tok/s with scalar conversion and 111.11 tok/s with paired conversion.
The runs used GPU-resident n-grams and FP16 attention KV. The generated IDs
and final 248,320 logits agreed byte for byte. So did the 10 forced short
frontiers and the complete 2,055-token frontier. A depth-four MTP checkpoint
at 2,051 tokens restored in a new process with zero prefix forwards and
produced the same checkpoint bytes and logits after a four-token suffix.
At a 2,047-token prefix all five cancellation boundaries produced exact
retained tokens and logits and reopened with zero prefix forwards.

The 192-token comparison measures the effect of the conversion on PCC.
See the separate served comparison below for 512-token trials.

### NVFP4 attention KV on Blackwell

The optional `--nvfp4-kv` text profile stores post-rotary K and V as E2M1
codes, with one E4M3 scale per 16 values and a tensor scale of one. The
page stores each head row as 128 code bytes followed by 16 scale bytes.
That uses 144 bytes per row per K or V, down from 512 in FP16. Split-K
attention reads codes and scales directly from the branch pages. This
profile retains PCC's F32 indexer. It uses distinct checkpoint identity
and rejects an NVFP4 image opened under the FP16 execution profile.

On Blackwell, 18,432 packed bytes from a standalone 128-row probe matched
vLLM's Qwen4 Triton packer exactly. The probe included signed zero,
rounding ties, a broad finite range and nonfinite inputs. Finite expanded
values also matched byte for byte. Single and batched split-K attention
at 1,500 and 4,096 cells matched the exact FP16 expansion of the same rows
byte for byte, including a shuffled page table and a masked page.

The independent Torch reference applied the same E2M1/E4M3 rounding to the
model's K and V. Both variants kept the next-token argmax on every compared
frontier. The 2,055-token gate keeps 0.05 maximum absolute error and 0.005
RMS limits. Both NVFP4 profiles are experimental.

| NVFP4 Torch comparison | FP8 weights | BF16 weights |
| --- | ---: | ---: |
| Short, maximum error over 2,483,200 logits | 0.00003624 | 3.000417 |
| Short, largest frontier RMS | 0.00000677 | 0.288013 |
| Short, exact top-five sets | 10 / 10 | 9 / 10 |
| 2,055 tokens, maximum error over 248,320 logits | 1.590214 | 2.171093 |
| 2,055 tokens, RMS error | 0.315682 | 0.359474 |
| 2,055 tokens, exact top-five set | Pass | Pass |
| 2,055 tokens, frozen numerical gate | Fail | Fail |

The BF16 trace located the first short-fixture discrepancy at layer 7,
position 9. A key differed by less than `3.22e-6` before rounding. One
coordinate landed in adjacent NVFP4 codes and differed by `0.40625`
after expansion. The first expert-set change followed at layer 38, where
the reference's eighth and ninth scores differed by `2.86e-5`.

In the 2,055-token BF16 trace, the first QSA layer's V coordinate at position
219 was `0.0390625447` in PCC and `0.0390623063` in Torch. NVFP4 rounding
expanded those values to `0.078125` and `0`, respectively. At query position
277 the two attention outputs differed by `9.25e-6` RMS. Using the same
quantized inputs as each worker, a separate FP64 computation reproduced
that difference. The native same-input error was `5.65e-8` RMS.

With FP8 weights, the NVFP4 MTP checkpoint at 2,051 tokens was 82,114,216
bytes versus 115,340,200 with FP16 K/V. Restores in the original worker and
a new process did zero target or draft prefix forwards. Their compatible
continuations produced identical checkpoint bytes and full logits. The
FP16 worker rejected the NVFP4 file before consuming tokens. At a
2,047-token prefix, five cancellation boundaries retained the same tokens
and full logits as ordinary native decoding. The verifier discarded 38
actual target forwards across the fixture. A BF16 run at 31 tokens also
restored and continued byte for byte with zero prefix forwards.

The FP8 hot-fork check used an 8,197-token root with fifty physical
2 MiB pages. Each branch retained twenty immutable pages in common and
copied thirty pages on its first append. Six full frontiers matched fresh
oracle processes byte for byte. Restores did zero prefix forwards, the
root stayed byte-identical, and all pages were released after the test.

An authenticated BranchWrite run against the FP8 NVFP4 MTP profile
produced 24 greedy tokens across eight windows and a grammar-checked
sibling result. The restarted service restored the retained branch.
After deliberately evicting its numerical checkpoint, explicit recovery
replayed 80 trunk tokens and reproduced the previous logits, history and
controller. Six capability tests, the 58-case G0 suite, and the three
CUDA branch-page, branch-session and conversation-snapshot tests passed.
The Flash Q4 live regression reproduced all 248,320 baseline logits.

### Packed FP8 indexer on Blackwell

Use `--fp8-indexer` to select unscaled E4M3 compressed index keys and
queries on the direct text worker. This setting is independent of the
attention K/V format. Each four-cell group averages the BF16-rounded raw
keys, rounds the pooled mean to BF16, normalizes and rotates it, then saves
128 E4M3 bytes. The F32 pool uses 512 bytes per row. The separate open
raw group is retained for checkpoint continuation. The direct scorer uses
`mma.sync.aligned.m16n8k32` with E4M3 inputs and F32 accumulation. Device
code disassembly confirmed `QMMA.16832.F32.E4M3.E4M3`. The standalone
Blackwell probe matched all 513 FP64 scores exactly.

With the official FP8 checkpoint and FP16 attention KV, all ten short
frontiers matched the uncompressed indexer byte for byte. The independent
Torch E4M3-indexer reference at 2,055 tokens matched the top-five set and
next-token argmax. Maximum absolute error was `0.019783` and RMS error
was `0.003247`, within the frozen limits. The combined NVFP4 attention KV
and E4M3 indexer experiment still exceeded those limits at `1.590304`
maximum absolute error and `0.316036` RMS. Its top-five set matched.

With both cache formats enabled, an FP8 MTP file at 2,051 tokens was
79,947,304 bytes. It restored in the original and a new process with zero
prefix forwards and identical continuation bytes and logits. A worker
using an F32 indexer rejected the file. Cancellation at five consumed-token
boundaries across the sparse-attention transition also matched ordinary
native generation and reopened with zero prefix forwards. With FP16 attention
KV and the FP8 indexer, the 2,051-token MTP file was 113,173,288 bytes. The
same hot and cold recovery checks passed. An authenticated BranchWrite run
with this profile and depth-one MTP delivered 24 tokens across thirteen
windows, retained its constrained sibling, and rebuilt an evicted state
with exactly 80 trunk forwards after a service restart. The CUDA FP8
index-score test, seven capability tests and G0 passed. The Flash Q4 live
regression matched all baseline logits byte for byte.

### Short served throughput

Five synthetic greedy continuation prompts used identical Qwen4 token IDs
across the native PCC HTTP worker and vLLM V1 at `f247de72b`. Both used
GPU-resident n-grams and a 512-token output limit with model EOS enabled.
PCC held one common ready input token. The vLLM server had prefix reuse
disabled. Each single- and four-client arm had five measured trials after
a separate warmup. Four-client starts shared a barrier. Decode rates use
output tokens after the first delivered chunk. End-to-end rates include
queueing, and in PCC include acknowledgement and durable publication.

| FP8 checkpoint profile | Complete 512-token single trials | Median decode tok/s | Median end-to-end tok/s | Median TTFT, ms | Complete four-client trials | Median aggregate tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PCC FP16 KV, F32 indexer, no MTP | 5 / 5 | 105.98 | 95.22 | 160.67 | 5 / 5 | 95.93 |
| Experimental PCC NVFP4 KV, F32 indexer, MTP 1 | 4 / 5 | 105.19 | 94.27 | 171.48 | 1 / 5 | 95.38 |
| vLLM NVFP4 KV, FP8 indexer, no MTP | 4 / 5 | 182.16 | 179.18 | 51.99 | 5 / 5 | 466.24 |
| vLLM NVFP4 KV, FP8 indexer, MTP 3 | 5 / 5 | 231.98 | 229.83 | 24.77 | 5 / 5 | 574.31 |

The table reports complete-length trials. In the other trials, one PCC
NVFP4 stream stopped at 52 tokens and one vLLM no-MTP single stream stopped
at 504. The four-client aggregate ranged from 95.69 to 96.03 tok/s in the
PCC FP16 profile and from 524.60 to 617.09 tok/s in the vLLM MTP profile.
Median client TTFT for these two four-client arms was 8,144.06 and 40.45 ms,
respectively. PCC admits one active request on the measured GPU worker.

The performance target remains missed. On the two complete five-trial
arms, PCC delivered 45.7% of vLLM's single-client decode rate and 16.7% of
its four-client aggregate rate. The earlier 318 tok/s estimate is the
single-forward weight-bandwidth estimate. This serving comparison includes
kernel launch costs, cache work, model scheduling and request publication.

The separate vLLM PCC integration uses the official FP8 weights on an RTX
PRO 6000 Blackwell with MTP off. Its accuracy-qualified profile at
`1ded578b6` streamed a median 26.71 tokens/s across five natural prompts,
with BF16 attention KV and an E4M3 indexer. Its 67- and 2,055-token
frontiers matched all 248,320 independent Torch logits. An opt-in compiled
profile with NVFP4 KV streamed 139.95 tokens/s. Ordinary vLLM reached
169.07 tokens/s on the same five prompts with the same compiled settings
and identical generated tokens. The compiled profile exceeded the
independent full-logit limits at both lengths. Exact disk continuation
passed in both integration profiles. The target is at least 100 tokens/s
with the independent accuracy and restore gates passing together. The
integration measurements are in the vLLM fork's
`pcc-qwen4-durable-restore` branch, `checkins/04-persistent-recovery.md`.

On exactly the vLLM 2,055-token fixture, the Strata binary and profile
from the 105.98 tok/s benchmark gave 0.216185 maximum and 0.038597 RMS
error against independent Torch. The compiled vLLM profile gave 3.0 and
0.508642. The reference vLLM profile gave zero for both. Each comparison
used the Torch arithmetic and cache precision for that profile. All three
chose token 400. The prior 0.019760 native FP8 maximum was measured on
the original Strata fixture.
[Same-prompt native and vLLM logits](../experimental/branching_context/evidence/runs/qwen4-vllm-strata-matched-2055-20261205.json)

Capturing the single-token residual mixer in vLLM CUDA graphs improved
the FP8 median to 28.78 tokens/s on the five-prompt test at `0c5eb2f4e`
(28.53 including the turn boundary). All five output sequences and
terminal logit rows matched the earlier reference engine. For identical
12-token turns including the final row, the timing prototype raised FP8
from 25.08 to 27.06 tokens/s and BF16 from 25.27 to 32.90.

In the compiled vLLM run, 228,163 of 248,320 logits at 2,055 tokens
differed from its matched Torch reference by more than 0.05 before
restore. Changing the attention KV format to BF16 gave 2.31250 maximum
and 0.59786 RMS error. A separate decode experiment started from an
exact 67-token prefix and kept reference attention and the original FP8
scales. Switching just the single-token expert block to vLLM's ordinary
implementation gave 2.19922 maximum and 0.33564 RMS difference on the
next forward. The third forward changed the greedy choice. The native
Strata paired E4M3 conversion above retained its existing reduction order.
[vLLM cache and expert comparisons](https://github.com/CC-David-CC/vllm/blob/pcc-qwen4-durable-restore/checkins/04-persistent-recovery.md#locating-the-optimized-fp8-discrepancy)

A separate prefill control on the same official FP8 checkpoint changed
only the routed experts in the vLLM reference worker. With the ordinary
Triton routed expert path, the 2,055-token frontier differed from Torch
by 2.52344 maximum and 0.44698 RMS. At 67 tokens those errors were
2.75928 and 0.45446. Each comparison retained the same top token.
The native Strata worker uses FP32 activations and accumulates the scaled
expert weights in FP32. The vLLM FP8 reference also quantizes the expert
inputs and intermediate activations. The independent comparisons follow
each worker's respective precision settings.
[GPU measurements and full-row hashes](../experimental/branching_context/evidence/runs/qwen4-vllm-fp8-prefill-routed-20261205.json)
[vLLM prefill control](https://github.com/CC-David-CC/vllm/blob/pcc-qwen4-durable-restore/checkins/04-persistent-recovery.md#isolating-routed-experts-during-fp8-prefill)

On the compiled vLLM worker, DeepGEMM and independent Torch also replayed
the routed block on *identical* hidden activations from layers 0, 20 and 39.
All eight selected expert IDs agreed as sets at every one of the 67 and
2,055 prompt positions at each sampled layer. At 2,055 tokens, fixing the
routing weights as well gave maximum routed-output differences of 0.0019531,
0.0009766 and 0.0078125 across the three layers. Changing the routing weights
within Torch alone gave maxima of 0.0039062, 0.0009766 and 0.03125.
The observed full vocabulary reproduced the original compiled SHA-256 and its
3.0 maximum logit discrepancy. The first end-to-end divergence remains open.
[GPU activation, routing and output comparisons](../experimental/branching_context/evidence/runs/qwen4-vllm-fp8-deepgemm-operands-20261205.json)

Rounding the router weights through BF16 in all 40 compiled layers
reduced the 2,055-token maximum error from 3.0 to 2.375 and RMS from
0.50864 to 0.42145. On the 67-token prompt the same change increased
maximum error from 2.67969 to 3.09570 and RMS from 0.50709 to 0.62834.
Both complete rows still exceeded the independent limits.
[Compiled router-weight comparison](../experimental/branching_context/evidence/runs/qwen4-vllm-fp8-router-rounding-20261205.json)

An end-to-end Torch replay of the compiled FP8 profile localized a
difference before the first expert multiplication. At 2,055 tokens the
first layer's expert inputs differed by up to 0.03125. The engines selected
different sets of eight experts at 155 positions there, 1,843 in layer 20
and 1,908 in layer 39. The first differing expert set occurred at token
position two. Both original vocabulary digests were reproduced, including
the compiled profile's 3.0 maximum and 0.50864 RMS error against Torch.
[Independent expert inputs and routing sets](../experimental/branching_context/evidence/runs/qwen4-vllm-fp8-independent-expert-inputs-20261205.json)

In the first residual mixer of the 2,055-token compiled run, embeddings,
normalization, both projections, SiLU and the injection projection were
byte-identical to Torch. The fused residual gate kept its sigmoid and
products in FP32 through accumulation. Torch rounded the sigmoid and
products to BF16 before the mean. With the same input operands, the gate
outputs differed in 776,564 values across all 2,055 positions, with
maximum 0.0625. Each instrumented run reproduced its original full-row
hash. The gate difference precedes the first routed expert.
[Compiled residual-gate operands and full-row checks](../experimental/branching_context/evidence/runs/qwen4-vllm-fp8-first-residual-gate-20261205.json)

Adding Torch's two BF16 rounding points to the compiled gate made its
first mixed state byte-identical at both prompt lengths. The 2,055-token
vocabulary error was still 2.722656 maximum and 0.554005 RMS. The
67-token error was 2.460938 and 0.507365. Both retained Torch's top ID.
[Gate-only experiment and verified vocabulary comparisons](../experimental/branching_context/evidence/runs/qwen4-vllm-fp8-residual-gate-rounding-20261205.json)

On the vLLM reference path, the corrected text-indexer rotary calculation
passed all eight combinations of prompt length (67 and 2,055), attention KV
(BF16 and NVFP4) and indexer precision (BF16 and E4M3). Every captured
frontier matched independent Torch across all 248,320 FP32 logits.
Every fresh worker reopened with zero prefix forwards and matched all
nine public-generation rows and the continuation IDs. With both compressed
caches, depth three also reproduced those rows, including a fresh restart
after a rejected draft. The 139.95 tokens/s result used the experimental
compiled profile.
[Corrected cache matrix, full-row hashes and work counters](../experimental/branching_context/evidence/runs/qwen4-vllm-blackwell-corrected-matrix-20261205.json)

The corrected vLLM service with NVFP4 KV and the E4M3 indexer measured
27.86 tok/s median single-client decode with MTP off and 15.82 with depth
three. With four clients, the aggregate through durable publication was
29.66 and 14.98 tok/s, respectively. The worker admitted one generation
at a time. All 60 requests including warmups matched the token sequence
and terminal full row for their prompt across depths and concurrency.
Five measured trials followed each warmup. Depth three accepted 40.0% of
draft tokens. The 100 tok/s accuracy-qualified target remains open.
[Blackwell serving measurements and disk digests](../experimental/branching_context/evidence/runs/qwen4-vllm-blackwell-qualified-serving-20261205.json)

The corrected and previous BF16-weight vLLM workers both matched their own
cold continuations. Five single-token steps after the 2,055-token prefill,
a separate scheduled Torch run gave maximum error 2.44921875 for both
workers and RMS 0.473852 and 0.473741, respectively. All chose ID 88. This
BF16 decode comparison exceeds the independent limits.
[BF16 continuation comparisons and verified row hashes](../experimental/branching_context/evidence/runs/qwen4-vllm-bf16-text-rope-regression-20261205.json)

### BF16 cached decode against Torch

After an exact 2,055-token BF16 prefill, the first single-token GDN update
in vLLM and Torch had identical input and convolution history. The
stored FP32 recurrent state differed by up to 0.0000001192 in layer zero.
At layer two the first differing BF16 block output had 17 changed
entries. vLLM used a batched matrix-vector product on its native
value-by-key state. Torch multiplies elementwise and sums over the key
axis on a contiguous key-by-value state.

A GPU control changed only these single-token reductions and kept the
same five input IDs. All six full rows matched independent cached Torch
byte for byte. At position 2,060, maximum error fell from 2.44921875 to
zero and RMS from 0.473852 to zero. This experiment used BF16 weights,
BF16 attention and indexer KV, and MTP off. The compiled FP8 profile
has its own outstanding numerical discrepancies.
[Full-row and recurrent-state evidence](../experimental/branching_context/evidence/runs/qwen4-vllm-bf16-cached-gdn-reduction-20261205.json)

The opt-in vLLM text service flag `--reference-gdn-sum` passed fresh
reopens at both test lengths and speculative depths one through three.
Each interrupted snapshot restored with zero prefix forwards, and all six
cold continuations matched the uninterrupted tokens and terminal full row.
[BF16 disk and MTP readback](../experimental/branching_context/evidence/runs/qwen4-vllm-bf16-gdn-sum-recovery-20261205.json)

### Dense BF16 projection on Blackwell

The single-token dense projection now initializes the unused lanes of its
warp reduction in registers and removes the initial block synchronization.
The FP32 accumulation and zero-padded reduction order stay the same.

Two raw native-worker comparisons each used five fixed 512-output-token
trials per arm. Median decode rates rose from 105.63 to 106.28 tok/s in the
first order and from 106.35 to 107.01 tok/s in the reverse order. The trial
ranges did not overlap in either order. Each comparison reproduced all
generated IDs and forced frontier logits byte for byte. The CUDA candidate
also reproduced all 248,320 Flash Q4 baseline logits. These measurements
cover raw decode with a GPU-resident n-gram table and FP16 KV. The HTTP
measurements use the configuration listed in the preceding table.

### Recurrent CUDA Graphs

`tools/qwen4_profile.py --recurrent-graphs` opts a direct text worker into
CUDA Graph replay for the recurrent layer segments. The worker prepares
the graphs at startup. Attention uses the live position and branch page
table between segments. The option is pinned in both the worker and the
execution profile. This profile supports text requests without MTP.

On the RTX PRO 6000, five fixed 512-output-token trials with the FP8 source,
GPU-resident n-grams and FP16 KV improved raw median decode from 106.40 to
107.96 tok/s. Median end-to-end throughput rose from 103.94 to 105.38 tok/s
and median warmed time to first token moved from 122.15 to 122.04 ms. Each
trial reproduced the generated IDs. The BF16 and FP8 runs with graphs also
matched all ten short frontiers and the 2,055-token native control frontier
byte for byte. These measurements use the native worker pipe.

The graph worker loaded the 1,048,064-token FP8 native checkpoint in two
separate processes. Four branches in each order reproduced their previous
full logits, shared 10,370 pages apiece and copied 30 pages on append.
Cold load consumed zero prefix forwards. A pinned PCC graph profile also
rebuilt the 22-token sampled history, restored RNG cursor 8, and reproduced
six continuation tokens, their snapshot and full logits. Its strict restart
performed zero prefix forwards. The CUDA build passed six targeted regressions
and reproduced the 248,320-logit Flash Q4 baseline.

### On-demand branch cache allocation

The `--defer-branch-pools` profile uses the native branch allocator for
attention K/V and pooled indexer keys from the first forward. On a single
96 GiB RTX PRO 6000 with the FP8 checkpoint, GPU-resident n-grams, FP16
attention K/V and FP8 indexer keys, a worker configured for 1,048,576 cells
used 56,753 MiB at startup. The same profile with full-capacity session pools
used 77,553 MiB. The difference was 20,800 MiB. Both workers produced the
same logical checkpoint and all 248,320 logits byte for byte after consuming
2,055 tokens. Restoring their 2,051-token ancestor added zero forwards.

Hot pages stay in GPU memory. The COW service uses the configured RAM pool
and durable filesystem store for retained state. The native file transport
uses its own short-lived staging directory. Set `STRATA_STATE_STAGING_DIR`
before generating the profile to stage temporary files on a selected
filesystem if the default RAM filesystem has insufficient space. The setting
is part of the execution profile environment.

With file-backed FP8 n-grams, the FP8 indexer and configured disk staging, a
fresh ten-token oracle matched all 248,320 native logits byte for byte. A
separate process held the 67,423,320-byte durable checkpoint and restored
the same frontier with zero prefix forwards. Temporary staging files were
released when the worker closed.

Four authenticated HTTP clients released from the same barrier each answered
a separate retrieval question from one 16,384-token warehouse journal.
They retrieved all four expected codes. The root used 170 physical 2 MiB
pages and stayed at its original tip. Each branch copied 10 tail pages,
allocated 20 additional pages, and restored 66,179,112 bytes of recurrent
state from the hot model cache. No branch read a cold native state file.
Each client ran 80 forwards, comprising its 16-token suffix and 64 output
tokens. Each independent fresh replay ran 16,464 forwards and matched
all 248,320 logits from the served branch's durable frontier byte for byte.
First token latency ranged from 0.22 to 5.00 seconds, and completion from
1.92 to 6.68 seconds with the worker scheduling one active request at a time.

In a separate exact-capacity test at 16,384 cells, PCC consumed 15,872 prefix
cells and 512 output cells before refusing one additional token. A fresh
worker loaded the 396,382,768-byte prefix checkpoint in 0.229 seconds with
zero prefix forwards and reproduced every output token and final logit.
That boundary test used FP8 source weights, FP16 attention K/V and the FP8
indexer.

The four-client fixture also ran for 25 consecutive rounds from the same
16,384-token root. All 100 requests returned their expected codes and ran
zero prefix forwards. Each round started four synchronized clients. Time to
first token ranged from 0.216 to 5.136 seconds and completion from 2.016
to 6.942 seconds. The 25 active round intervals totaled 171.55 seconds.
The store retained 101 canonical snapshots across five unique native payloads
and released all outstanding pins and reservations.

### vLLM four-agent sharing and retrieval

On the official FP8 checkpoint, vLLM consumed one 16,384-token prompt in
49.03 seconds. Four simultaneous authenticated branches each retrieved their
assigned value. Each branch added 16 input and 64 output tokens. The worker
recorded exactly 320 additional forwards, zero repeated prefix forwards and
13.40 generated tokens/s across the four requests. The root and four branch
heads shared 89,886,720 bytes of physical pages. Each also had 115,568,640
private bytes. Device memory was 88,909 MiB after creating the root and
after all four requests finished. The per-client timings and a readback of
all five checkpoint digests are in the receipt.
[Four-agent sharing and timing](../experimental/branching_context/evidence/runs/qwen4-vllm-four-agent-sharing-20261205.json)

A separate NVFP4 KV worker consumed 3,584 positions and generated 512. A
fresh worker restored the 130,443,176-byte payload in 0.247 s, with zero
prefix forwards. Both retrieved all three requested values, matched every
output ID and the full terminal row, and refused a position past 4,096.
At 1,048,576 positions, workers have demonstrated sufficient cache
allocation. Retrieval and cold restart at that length remain open.
[4,096-position disk restart](../experimental/branching_context/evidence/runs/qwen4-vllm-4096-retrieval-restart-20261205.json)
[Million-position cache allocation](../experimental/branching_context/evidence/runs/qwen4-vllm-million-position-capacity-20261205.json)

The corrected reference worker and independent cached Torch produced identical
full rows at 67 and 2,055 tokens with matching batch boundaries. At 2,055
tokens, switching Torch from the worker's 1,024 + 1,024 + 7 schedule to a
single batch changed the maximum comparison error to 2.578125 and RMS to
0.466539. The checkpoint records its actual prefill batches.
[Matched and single-batch full-vocabulary comparisons](../experimental/branching_context/evidence/runs/qwen4-vllm-matched-chunk-prefill-20261205.json)
[vLLM check-in 08](https://github.com/CC-David-CC/vllm/blob/pcc-qwen4-durable-restore/checkins/08-million-token-agents.md)

On a separate 4,099-token prefill, the memory-bounded vLLM attention
path read one shared KV head at a time. The original three query batches
contained 2,046, 2,046 and seven rows. The first measured difference was
at position 4,097 in layer three. All 4,099 inputs and selected sparse
groups matched at that layer. Dividing the same queries into 1,367, 1,367
and 1,365 rows preserved the temporary memory limit and reproduced all
248,320 independent Torch logits. The original maximum and RMS errors
were 2.54248 and 0.464923 with NVFP4 KV, and 3.609375 and 0.649249
with BF16 KV. Both pairs fell to zero in the two GPU controls.
[Full-vocabulary rows and layer-by-layer sparse selections](../experimental/branching_context/evidence/runs/qwen4-vllm-fp8-balanced-attention-4099-20261205.json)

### Progressive long-context recovery

The vLLM PCC backend at `54466e688` restored a 1,048,064-token FP8
prefix from NVMe on `llm-60`. A fresh worker performed zero prefix
forwards and generated all 512 original IDs through position 1,048,576.
The full saved and terminal logit rows matched their original digests.
The visible answer recovered all three inspection codes. Publication of
the 6,491,719,016-byte checkpoint took 15.97 s. Restore took 9.21 s
after worker startup with zero file-cache pages resident before the read.
The warm and reopened turns ran at 3.87 and 4.94 generated tokens/s.
This vLLM profile used NVFP4 KV, an E4M3 indexer and MTP off.
[Full-length vLLM and separate four-agent measurements](../experimental/branching_context/evidence/runs/qwen4-vllm-million-context-cold-nvme-20261205.json)

The FP8 worker used GPU-resident n-grams, FP16 attention K/V, FP8 indexer
keys and on-demand branch pages. It advanced through chunks of 4,096 input
tokens, using internal prefill groups of 32. The GPU figures include
weights and worker allocations. File sizes are the native state payload.

| Consumed input cells | GPU use, MiB | Checkpoint bytes | Write time, seconds |
| ---: | ---: | ---: | ---: |
| 4,096 | 56,855 | | |
| 16,384 | 57,095 | 407,034,416 | 0.144 |
| 65,536 | 58,077 | 1,429,592,624 | 0.314 |
| 131,072 | 59,377 | 2,793,003,568 | 0.603 |
| 262,144 | 61,977 | 5,519,825,456 | 1.148 |
| 524,288 | 67,177 | 10,973,469,232 | 2.138 |
| 1,048,064 | 77,557 | 21,870,105,136 | 4.250 |

Independent native workers reopened the 262,144- and 524,288-token
checkpoints with zero prefix forwards and exactly the saved frontier.
Across the three worker runs, the prefill chunks took 8,146.35 seconds in
total. The final worker consumed 512 generated tokens in 6.72 seconds,
reaching exactly 1,048,576 positions with 77,577 MiB of GPU memory in use.
The answer retrieved all three inspection codes from input offsets 17,
524,032 and 1,048,014. A fresh worker loaded the final prefix in 8.10
seconds with zero prefix forwards, then reproduced all 512 IDs and the
248,320 final logits byte for byte in 6.76 seconds. Both workers refused
one additional token and retained the full-capacity position.

Four native forks from the 1,048,064-token saved prefix retained 10,370 of
the root's 10,400 physical 2 MiB pages each and copied 30 tail pages each.
Every fork executed four forced suffix tokens and four generated tokens.
A fresh process reopened the root with zero prefix forwards and ran the
forks in reverse order. Each branch reproduced its output IDs and all
248,320 logits. Both workers reproduced the retained root frontier and
released all branch pages. The authenticated HTTP soak above used a
16,384-token root.

The combined CUDA build passed six QSA, branch-page, session and snapshot
tests. Its live Flash Q4 regression reproduced the baseline 248,320 logits
byte for byte. The optimized CUDA build reopened the near-limit checkpoint
and reproduced all four forks, their physical page counts, and the exact
frontiers in both branch orders.

### Request cancellation and bounded admission

A streamed text request with an 8,192-token suffix was cancelled during
prefill from a 16,384-token branch root. The worker discarded the 256
tokens it had consumed and preserved the branch tip. Retrying a shorter
request took 80 forwards and reproduced the expected 64 generated IDs.
The service used a 2 GiB RAM pool. Stale branch revisions, requests over
the context capacity, and an oversized RAM reservation were refused
without forward work.

A separate worker restored the retry checkpoint with zero forwards.
After deliberate numerical eviction, strict restore failed before forward
work. Explicit reconstruction replayed 16,464 positions and reproduced
all 248,320 logits byte for byte.

The existing G2 crash worker also ran from a separately persisted FP8
source. Both injected termination points exited with code 73. The branch
tip and canonical snapshot set were preserved. A third worker reopened the
source with zero prefix forwards and exact logits.

### Explicit reconstruction of sampled text

Both official checkpoints rebuilt a plain sampled text branch after
deliberate numerical eviction. Each rebuild replayed 22 consumed positions
and preserved the saved RNG cursor of eight draws. Resuming produced the
same six sampled tokens, snapshot identity and full logits. A fresh worker
then strictly restored the new checkpoint with zero prefix forwards and
the same controller. A missing strict checkpoint and an inconsistent
retained controller were refused before any forward work.

### Durable Python token streams

The execution profile option `--durable-token-stream` saves the numerical
state of each consumed `BranchingModel.stream` token before yielding it.
With the FP8 indexer and file-backed n-grams, G1-027 cleared the hot cache
at three successive token boundaries and compared all 248,320 logits
against a fresh native full-history process each time. All three
comparisons were byte exact.

An injected failure before manifest publication withheld the token and
preserved the source branch. An authorized retry published the checkpoint.
A new process restored it with zero prefix forwards, identical logits and
the same controller. A principal without checkpoint permission was refused
before performing forward work.

### Frozen BF16 output-head LoRA

PCC captures the output head's input and logits from the native BF16 text
worker. The native trainer freezes those forward values and differentiates
the two F32 LoRA factors through the full-vocabulary cross-entropy loss.
The bounded profile uses rank 8 and alpha 8 on `output.weight`, with
2,002,944 trainable values. It allows up to eight examples with at most
128 input tokens and one supervised target each. Each completed AdamW
update consumes one example. The documented CPU placement covers the
factor graph, its gradients and optimizer state. Feature capture uses CUDA
for the frozen trunk and ordinary BF16 output head.

The real-model test used two synthetic examples and a separate evaluation
input. At learning rate 0.002 the two updates changed training loss from
1.14654 to 1.11548 and from 4.49503 to 4.16395 on their respective examples.
An independent Torch AdamW run had maximum loss and factor errors of
0.000006203 and 0.000001523. The largest relative gradient-norm error was
0.000371. The native graph's peak allocation plan was 10,934,368 bytes with
a 384 MiB host budget. The two AdamW moment pairs occupied 16,023,552 bytes.
On the single held-out input, the target's negative log likelihood moved
from 5.75456 to 5.49930. The synthetic examples assess the update mechanics.

Two uninterrupted updates and a fresh process resuming after one update
produced identical adapter and optimizer files at cursor two. The frozen
checkpoint identity matched before and after the operation. The separate
attached inference profile matched the Torch prediction on 248,320 logits
with maximum error 0.000000530 and RMS 0.0000000567. It forked independent
continuations, restored a durable fork with zero prefix forwards and matched
an independent fresh replay byte for byte. The base profile refused the
adapter's checkpoint, and the original base logits reproduced exactly.
On synthetic features, the trainer refused an insufficient memory budget,
a wrong rank and a corrupted optimizer file. A process cancelled during
graph allocation published no candidate. Duplicate registration preserved
the original manifest byte for byte.

The local training command registers an immutable candidate for owner review.
The serving profile takes an explicit adapter selection. This test covers
FP32 factor training on the BF16 source checkpoint. Broader target sets,
FP8-source training, video gradients and BranchWrite lesson-job dispatch for
this profile are outside the measured envelope.

### BF16 PyTorch training for vLLM

`tools/qwen4_pytorch_lora.py` trains a rank-eight PEFT output-head adapter
from frozen, independently captured BF16 features. An uninterrupted
two-update run and a fresh-process AdamW restart produced identical
adapter factors, optimizer tensors and held-out losses on `llm-60`.
The adapter-free vLLM control exactly reproduced all 248,320 independent
logits on each held-out prompt. Serving the selected adapter and restoring
its interrupted branch are still pending.
[Training, optimizer restart and serving gates](https://github.com/CC-David-CC/vllm/blob/pcc-qwen4-durable-restore/checkins/09-lora-training-and-recovery.md)

### QSA head grouping

The eight-head group shares the existing split-K attention arithmetic and uses
its own matching merge layout. Existing Flash groups keep the same twelve-head
dispatch. The synthetic eight-head gate refused the geometry before the change.
On CUDA it subsequently passed six FP16, INT8 and Q4_0 cases at 1,500, 2,100
and 4,096 context cells. Batched and single-step outputs matched byte for byte.
The largest absolute error against the independent FP64 reference was
`5.64e-6`. The conventional twelve-head parity checks also passed all six cases.
The live Flash Q4 regression still matched all 248,320 baseline logits after
the grouping change.
The tensor-core prompt path still uses the twelve-head specialization. The
eight-head group can use the existing batched FP32 path for prompt attention.
This is an operator check with synthetic weights and caches.

## Verified profiles

| Operation | BF16 source | FP8 source |
| --- | --- | --- |
| Load and short native text | Source readback checks and independent short text check passed | Source readback checks and independent short text check passed |
| Independent 2,055-token text check with FP16 KV | Frozen bounds exceeded | Frozen bounds met with either F32 or FP8 indexer |
| COW text forks and durable recovery | Hot sharing, strict restart and explicit reconstruction tested | Hot sharing, strict restart and explicit reconstruction tested |
| BranchWrite | Text and still-image flows tested | Text and still-image flows tested |
| Native video | Unqualified | Two-frame MP4 over the PCC HTTP route |
| Native MTP | Greedy depths 1–4 checked against serial | Greedy depths 1–4 checked against serial |
| NVFP4 attention KV | Experimental. Frozen medium bounds exceeded | Experimental. Frozen medium bounds exceeded |
| Million-token context and shared agents | Unqualified | Exact native limit and near-limit forks. Four HTTP clients with a 16,384-token root |
| Native LoRA and optimizer recovery | Frozen trunk, rank-8 output-head adapter | Unqualified |

The cumulative gate runner passed all 58 G0 tests. Of its 27 G1 tests,
23 passed on the initial serial FP8 profile with the FP8 indexer and
file-backed n-grams. A corrected test fixture reached the intended 1,024
input positions and passed its three exact continuation checks. Two
direct controller cases passed with a 16 GiB checkpoint cache after the
initial 1 GiB cache evicted their unpersisted source images. The remaining
direct stream case clears its sole materialization and expects a subsequent
logit read to reconstruct it implicitly. The strict read refused it.
That case passed separately with the durable Python stream option above.
The full rerun then passed all 27 G1 cases on the file-backed FP8 profile
with durable streams, the corrected fixture, and the 16 GiB checkpoint
cache. G2 passed 11 of 19 cases. Several legacy G2 fixtures open an
unpersisted source in a child process or expect a logit read to rebuild
state implicitly after eviction. Those cases fail on the explicit
reconstruction contract. The cumulative runner stopped at G2.

The native dual-coda Loop profile has separate evidence for the official FP8 and BF16 checkpoints. [Dual-coda profile and qualification](QWEN4-DUAL-CODA.md)

## Reproduce

Set `CHECKPOINT` to either official local snapshot, `WORK` to an empty scratch
directory, and `BUILD` to the CUDA CMake build directory. Set
`CMAKE_CUDA_COMPILER` through CMake if `nvcc` is outside the search path.
The reference check uses Transformers, Torch, SafeTensors and tiktoken.

```sh
cmake -S . -B "$BUILD" -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=ON
cmake --build "$BUILD" --target strata-load strata-branch
python3 tools/qwen4_checkpoint.py "$CHECKPOINT" --hash-sources \
  --load-plan "$WORK/qwen4.ranges" > "$WORK/qwen4-source.json"
"$BUILD/strata-load" --checkpoint-ranges "$CHECKPOINT" "$WORK/qwen4.ranges"
python3 tools/qwen4_checkpoint.py "$CHECKPOINT" --model-plan "$WORK/qwen4.model" \
  > "$WORK/qwen4-model-source.json"
"$BUILD/strata-branch" --qwen4-load-only "$CHECKPOINT" "$WORK/qwen4.model"
cmake --build "$BUILD" --target qwen4_model_readback
"$BUILD/qwen4_model_readback" "$CHECKPOINT" "$WORK/qwen4.model" "$WORK/native-readback"
python3 tools/test_qwen4_checkpoint.py
HF_HUB_OFFLINE=1 python3 tools/test_qwen4_checkpoint.py --reference-checkpoint "$CHECKPOINT" \
  --native-readback "$WORK/native-readback"
"$BUILD/strata-branch" --qwen4-logits "$CHECKPOINT" "$WORK/qwen4.model" "$WORK/logits.f32" \
  5 123 123 248044 88 248044 248044 88 1045 248319
HF_HUB_OFFLINE=1 python3 tools/test_qwen4_text_reference.py "$CHECKPOINT" "$WORK/logits.f32" \
  5 123 123 248044 88 248044 248044 88 1045 248319
python3 experimental/branching_context/scripts/verify.py --gate G0 --no-write
cmake --build "$BUILD" --target qsa_prompt_attn_parity
ctest --test-dir "$BUILD" -R '^qsa_eight_head_group_parity$' --output-on-failure
"$BUILD/qsa_prompt_attn_parity" 4096 8 1 12
```

The medium fixture has a repeated 2,051-token prefix and a four-token suffix.
The verifier exits with an error when the frozen criteria fail.

```sh
set -- $(python3 -c 'p=[5,123,123,248044,88,248044,1045,248319,2096,400,493]; print(*((p*187)[:2051]+[924,541,18,248044]))')
"$BUILD/strata-branch" --qwen4-logits "$CHECKPOINT" "$WORK/qwen4.model" "$WORK/medium.f32" --last "$@"
HF_HUB_OFFLINE=1 python3 tools/test_qwen4_text_reference.py "$CHECKPOINT" "$WORK/medium.f32" --last --medium-gate "$@"
```

To exercise file-backed FP8 rows, add `--ngram-placement file` when generating
the load plan and use fresh paths for the plan and readback directory.

```sh
python3 tools/qwen4_checkpoint.py "$CHECKPOINT" --model-plan "$WORK/qwen4-file.model" --ngram-placement file
STRATA_QWEN4_FP8_NATIVE=1 python3 tools/test_qwen4_decode.py \
  "$CHECKPOINT" "$WORK/qwen4-file.model" "$BUILD/strata-branch" "$WORK/decode-file"
STRATA_QWEN4_FP8_NATIVE=1 python3 tools/test_qwen4_decode.py \
  "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" "$WORK/decode-gpu"
```

For the optional CUDA Graph comparison, use the same FP8 checkpoint and
GPU n-gram plan, with a fresh output directory for each run.

```sh
STRATA_QWEN4_FP8_NATIVE=1 python3 tools/test_qwen4_decode.py \
  "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" "$WORK/decode-graphs" --recurrent-graphs
```

The profile builder hashes the model shards, native worker, selected Python
runtime sources, and execution plan. The plan is part of the execution
identity, so placing the same FP8 n-gram weights differently keeps the model
identity and changes the execution identity.

```sh
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/profile.json" --revision "$(git rev-parse HEAD)" --capacity 4096
PYTHONPATH="$PWD:$PWD/experimental/branching_context/src" python3 -m serve.cow_http \
  --profile "$WORK/profile.json" --store "$WORK/store" --text
```

Use `--prefill-chunk 32` on the profile builder to request the tested
layer-major schedule. The direct worker comparison runs both schedules in
fresh processes.

```sh
python3 tools/test_qwen4_prefill.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  --context 4096 --chunk 32
python3 tools/test_qwen4_cow.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/hot-fork-evidence"
PYTHONPATH="$PWD:$PWD/experimental/branching_context/src" python3 tools/test_qwen4_recovery.py \
  "$WORK/profile.json" "$WORK/recovery-evidence"
```

For a durable direct Python stream, build a separate profile and exercise
its interruption and strict restart path.

```sh
export PYTHONPATH="$PWD:$PWD/experimental/branching_context/src"
export STRATA_QWEN4_FP8_NATIVE=1
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4-file.model" "$BUILD/strata-branch" \
  "$WORK/durable-stream.json" --revision "$(git rev-parse HEAD)" --capacity 4096 \
  --fp8-indexer --defer-branch-pools --durable-token-stream
python3 tools/test_qwen4_durable_stream.py "$WORK/durable-stream.json" "$WORK/durable-stream-fault"
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4-file.model" "$BUILD/strata-branch" \
  "$WORK/sampled-profile.json" --revision "$(git rev-parse HEAD)" --capacity 4096 \
  --prefill-chunk 32 --defer-branch-pools
python3 tools/test_qwen4_sampled_rebuild.py "$WORK/sampled-profile.json" "$WORK/sampled-rebuild"
```

For BranchWrite, build the FP8 profile with `--capacity 16384 --prefill-chunk 32`
and set `PCC_API_KEY` in the shell that owns the isolated test server. The
grammar endpoint requires the pinned `llguidance` version 1.9.1.

```sh
PYTHONPATH="$PWD:$PWD/experimental/branching_context/src" python3 -m serve.cow_http \
  --profile "$WORK/profile.json" --store "$WORK/store" --text \
  --grammar-store "$WORK/grammars" --api-key "$PCC_API_KEY" --host 127.0.0.1 --port 8765
```

In the BranchWrite checkout, set `BW_COW_API_KEY` to the same key and
`BW_COW_CONNECTION` to a fresh connection file under the scratch directory.
The fixture is a `calculator.py` with `def add(a, b): return a - b` and a
`test_calculator.py` with `unittest.TestCase` cases for `add(7, 3) == 10` and
`add(4, -3) == 1`. Set `PROJECT` to that synthetic project directory.

```sh
python3 -m branchwrite connect http://127.0.0.1:8765
python3 -m branchwrite code "$PROJECT" --connection "$BW_COW_CONNECTION" \
  --state "$WORK/bw-run" --branch calculator-repair --thinking off --instructions compact \
  --read test_calculator.py --edit calculator.py --test-command 'python3 -m unittest -q' \
  --explore --select-candidate first --max-steps 160 \
  --approach 'Read calculator.py. Repair add directly using return a + b. Run python3 -m unittest -q and finish.' \
  --approach 'Read calculator.py. Repair add using return sum((a, b)). Run python3 -m unittest -q and finish.' \
  --task 'Fix add in calculator.py so it returns the sum of both integers. Use the granted file and shell tools. Run the exact verification command and finish.'
python3 -m branchwrite resume "$WORK/bw-run" --max-steps 450
```

The first process reached its step budget in the measured run. Restart PCC
with the same profile, store, grammar catalog, and endpoint before resuming.
Keep the existing profile pinned for that run. A new branch can use a profile
built with `--reasoning-effort low`, `high`, or `xhigh` and BranchWrite's
`--thinking standard` mode. Profile choice is part of the saved execution
identity.

For the still-image workflow, set `LLAMA_SOURCE` to the pinned llama.cpp
checkout and `VISION_BUILD` to a build directory. Use an image-enabled
profile and a separate scratch store. The Python harness needs the pinned
BranchWrite checkout and PCC runtime on `PYTHONPATH`, including Pillow and
`llguidance` 1.9.1.

```sh
cmake -S tools/vision -B "$VISION_BUILD" -DLLAMA_DIR="$LLAMA_SOURCE" \
  -DSTRATA_PORTABLE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$VISION_BUILD" --target strata-vision
python3 tools/qwen4_vision_artifacts.py "$CHECKPOINT" "$LLAMA_SOURCE" \
  "$VISION_BUILD/strata-vision" "$WORK/vision"
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/image-profile.json" --revision "$(git rev-parse HEAD)" --capacity 4096 \
  --prefill-chunk 32 --images
PYTHONPATH="$PWD:$PWD/experimental/branching_context/src:$BRANCHWRITE" \
  python3 tools/test_qwen4_branchwrite_image.py "$WORK/image-profile.json" \
  "$WORK/vision/encoder.json" "$WORK/image-test"
```

For video, build `strata-vision` with its pinned mtmd video support. Supply the
directory containing FFmpeg and FFprobe as `FFMPEG_BIN_DIR` and a two-frame
2 fps sample as `CLIP`. The encoder profile pins both programs.

```sh
python3 tools/qwen4_vision_artifacts.py "$CHECKPOINT" "$LLAMA_SOURCE" \
  "$VISION_BUILD/strata-vision" "$WORK/video-vision" --video-tools "$FFMPEG_BIN_DIR"
export PYTHONPATH="$PWD:$PWD/experimental/branching_context/src"
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/video-profile.json" --revision "$(git rev-parse HEAD)" --capacity 4096 \
  --prefill-chunk 32 --images --videos
python3 tools/test_qwen4_video.py "$WORK/video-profile.json" "$WORK/video-vision/encoder.json" \
  "$CLIP" "$WORK/video-test"
```

Build a separate plan to exercise draft weights and the verifier. The second
command uses a four-step recurrent tail after six forced trunk inputs.

```sh
python3 tools/qwen4_checkpoint.py "$CHECKPOINT" --model-plan "$WORK/qwen4-mtp.model" --mtp-device
"$BUILD/strata-branch" --qwen4-mtp-logits "$CHECKPOINT" "$WORK/qwen4-mtp.model" "$WORK/draft.f32" \
  --draft-tail 4 5 123 123 248044 88 248044 248044 88 1045 248319
HF_HUB_OFFLINE=1 python3 tools/test_qwen4_text_reference.py "$CHECKPOINT" "$WORK/draft.f32" \
  --draft-tail 4 5 123 123 248044 88 248044 248044 88 1045 248319
python3 tools/test_qwen4_mtp_greedy.py "$CHECKPOINT" "$WORK/qwen4-mtp.model" \
  "$BUILD/strata-branch" "$WORK/mtp-benchmark"
python3 tools/test_qwen4_mtp_checkpoint.py "$CHECKPOINT" "$WORK/qwen4-mtp.model" \
  "$BUILD/strata-branch" "$WORK/mtp-checkpoint"
python3 tools/test_qwen4_mtp_checkpoint.py "$CHECKPOINT" "$WORK/qwen4-mtp.model" \
  "$BUILD/strata-branch" "$WORK/mtp-cancel" --prefix 2047 --speculation-depth 4
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4-mtp.model" "$BUILD/strata-branch" \
  "$WORK/mtp-profile.json" --revision "$(git rev-parse HEAD)" --capacity 4096 \
  --prefill-chunk 32 --mtp-depth 4
PYTHONPATH="$PWD:$PWD/experimental/branching_context/src:$BRANCHWRITE" \
  python3 tools/test_qwen4_branchwrite_mtp.py "$WORK/mtp-profile.json" "$WORK/mtp-http"
```

For the Blackwell cache experiment, use an FP8 source plan with GPU n-grams
and the separate `--mtp-device` plan for the draft tests. The profile stores
the selected `STRATA_` settings in its execution identity.

```sh
export STRATA_QWEN4_FP8_NATIVE=1
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4-mtp.model" "$BUILD/strata-branch" \
  "$WORK/nvfp4-profile.json" --revision "$(git rev-parse HEAD)" --capacity 4096 \
  --prefill-chunk 32 --mtp-depth 4 --nvfp4-kv
"$BUILD/qsa_prompt_attn_parity" 4096 8 1 8
python3 tools/test_qwen4_mtp_checkpoint.py "$CHECKPOINT" "$WORK/qwen4-mtp.model" \
  "$BUILD/strata-branch" "$WORK/nvfp4-checkpoint" --nvfp4-kv
python3 tools/test_qwen4_mtp_checkpoint.py "$CHECKPOINT" "$WORK/qwen4-mtp.model" \
  "$BUILD/strata-branch" "$WORK/nvfp4-cancel" --nvfp4-kv --prefix 2047 --speculation-depth 4
python3 tools/test_qwen4_cow.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/nvfp4-cow" --nvfp4-kv
```

The long-context text tools use an FP8 load plan with GPU n-grams on one
CUDA worker. The four-client command creates and shuts down its own local
authenticated service. Run the fresh oracle after that service exits so
each replay has the GPU to itself. The raw capacity probe can retain
milestone files with `--milestone-files` and restart from a retained file
with `--resume-prefix`.

```sh
export PYTHONPATH="$PWD:$PWD/experimental/branching_context/src"
export STRATA_QWEN4_FP8_NATIVE=1
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/concurrent-profile.json" --revision "$(git rev-parse HEAD)" --capacity 32768 \
  --prefill-chunk 32 --fp8-indexer --defer-branch-pools
python3 tools/test_qwen4_concurrent_cow.py "$WORK/concurrent-profile.json" "$WORK/four-clients"
python3 tools/test_qwen4_concurrent_oracle.py "$WORK/concurrent-profile.json" "$WORK/four-clients" "$WORK/fresh"
python3 tools/test_qwen4_pressure.py "$WORK/concurrent-profile.json" "$WORK/four-clients" "$WORK/pressure"
python3 tools/test_qwen4_long_context.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/long-context" --capacity 16384 --fp8-indexer --defer-branch-pools
```

Use the same model plan and worker for both the million-cell probe and its
near-limit forks. Pass the saved prefix stem to inspect physical ownership
and repeat the four continuations in a new native process.

```sh
python3 tools/test_qwen4_long_context.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/million" --capacity 1048576 --prefill-chunk 32 --output-budget 512 \
  --fp8-indexer --defer-branch-pools --milestone-files
python3 tools/test_qwen4_limit_branches.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/million/prefix" "$WORK/million-forks"
```

For head LoRA, use the BF16 checkpoint and an unadapted text profile. Set
`TRAINER` to `pcc-native-train` built with the pinned CPU instructions in
the native training directory. Provide `EXAMPLES` as a JSON list of token
prefixes and their next-token targets. Each entry has `tokens` and `target`
fields. Use an independent `HOLDOUT` file with the same schema for evaluation.
The one-update result returns a `version` path to use as `PARENT_VERSION`.

```sh
export PYTHONPATH="$PWD:$PWD/experimental/branching_context/src"
python3 tools/qwen4_head_lora.py capture "$WORK/profile.json" "$EXAMPLES" "$WORK/head-features"
python3 tools/qwen4_head_lora.py capture "$WORK/profile.json" "$HOLDOUT" "$WORK/head-holdout"
python3 tools/qwen4_head_lora.py train "$WORK/head-features/features.json" "$TRAINER" \
  "$WORK/head-first" --steps 1 --learning-rate 0.002
python3 tools/qwen4_head_lora.py train "$WORK/head-features/features.json" "$TRAINER" \
  "$WORK/head-two" --steps 2 --learning-rate 0.002
python3 tools/qwen4_head_lora.py train "$WORK/head-features/features.json" "$TRAINER" \
  "$WORK/head-resumed" --steps 1 --learning-rate 0.002 --parent "$PARENT_VERSION"
python3 tools/qwen4_profile.py "$CHECKPOINT" "$WORK/qwen4.model" "$BUILD/strata-branch" \
  "$WORK/head-profile.json" --revision "$(git rev-parse HEAD)" --capacity 4096 \
  --prefill-chunk 32 --head-lora "$WORK/head-two/native/adapter.gguf"
python3 tools/test_qwen4_head_lora.py "$WORK/head-features/features.json" "$WORK/head-first" \
  "$WORK/head-two" "$WORK/head-resumed" --serving "$WORK/head-holdout/features.json" \
  "$WORK/head-profile.json" "$WORK/head-evaluation"
```

### Prefill on the shared million-position fixture

On `llm-60`, native PCC and the vLLM PCC backend consumed the same
canonical token IDs. From positions 131,072 to 262,144 native PCC
processed 149.87 input tokens/s, and vLLM processed 230.56 input tokens/s.
Both used official FP8 weights and an E4M3 indexer. Native PCC used FP16
attention KV with internal batches of 32, and vLLM used NVFP4 attention KV
with batches of 4,096. These figures cover prompt ingestion in this
interval. Decode and checkpoint timing are measured separately.
[Chunk timings and prompt digest](../experimental/branching_context/evidence/runs/qwen4-vllm-strata-prefill-262144-20261205.json)

Over the next 262,144 input positions, ending at 524,288, native PCC
spent 1,916.11 seconds in prefill (136.81 input tokens/s). The same vLLM
worker completed that interval in 1,702.02 seconds (154.02 input
tokens/s). It continued past two allocator warnings. The full-length
vLLM retrieval and cold restart still require the end-of-run checks.
[Half-length timing and memory evidence](../experimental/branching_context/evidence/runs/qwen4-vllm-strata-prefill-524288-20261205.json)
