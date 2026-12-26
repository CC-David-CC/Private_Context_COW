Image admission v1 uses service budgets and actual prompt capacity for ordered still images. G0 passed. G1 is blocked on a real model profile in this environment. [CPU checks and limits](runs/image-policy-v1-20261225.json)

Native two-pass universal Loop now supports opt-in greedy MTP. On both official checkpoints, depths 1 and 2 matched serial Loop for all 128 generated IDs and all 248,320 final logits on four coding prompts. Interruption and fresh-worker restore passed on both sides of the thinking marker. Serial Loop had the highest decode throughput in this benchmark. [Measured rates and restore checks](runs/qwen4-native-two-pass-mtp-20261205.json)

The project owner signed off on native Qwen4 PCC self-consistency for the tested BF16 and FP8 Loop profiles on 2026-12-05. BranchWrite subsequently passed fork, service restart and explicit reconstruction on both two-pass universal profiles. [BranchWrite receipts](runs/qwen4-native-dual-coda-branchwrite-20261205.json) The short cold restores were byte-exact and the 2,051-token physical forks matched fresh PCC runs for both checkpoints. [Decision and scope](../../../docs/QWEN4-DUAL-CODA.md#pcc-qualification-decision) · [Physical fork receipts](runs/qwen4-native-dual-coda-pages-20261205.json)

The native BF16 two-pass universal Loop exceeds the frozen independent limits at 2,055 tokens and on the held-out document. The trace records every expert selection and indexed-attention mask. Both independent cached prefills reproduce their standalone reference rows exactly. [Long BF16 routing and continuation measurements](runs/qwen4-native-loop-diagnosis-20261205/README.md)

Native Qwen4 dual-coda Loop passed independent short Torch comparisons and fresh-worker restore for both official BF16 and FP8 checkpoints, with two or three passes and either coda bank. Each of 16 sibling restores reproduced its full frontier, sampled continuation and controller with zero prefix forwards. [Short logits](runs/qwen4-native-dual-coda-short-20261205.json) · [Disk restore and continuation](runs/qwen4-native-dual-coda-recovery-20261205.json)

Using reference rotary rounding for the vLLM text indexer brought both
failing 2,055-token Blackwell prefills to zero error across all 248,320
logits. At the first differing attention layer in each case, substituting
Torch's selected blocks on the same operands exactly reproduced its output.
The new text arithmetic has a distinct checkpoint identity. The corrected
engine is undergoing the complete check-in 07 matrix.
[Rotary rounding and matched logits](runs/qwen4-vllm-text-indexer-rope-20261205.json)

In the first vLLM Blackwell cache matrix, all four FP8 cache profiles
matched independent Torch at 67 tokens. BF16 attention with an E4M3
indexer and NVFP4 attention with a BF16 indexer also matched at 2,055
tokens. All six cases restored their full row and eight subsequent rows
with zero prefix work. At 2,055 tokens, BF16/BF16 measured 0.28125
maximum and 0.0582203 RMS error, and NVFP4/E4M3 measured 2.0703125 and
0.2665894. Both exceed the frozen limits. Check-in 07 remains open and
the throughput benchmark requires a passing correctness matrix.
[Cache formats and verified row hashes](runs/qwen4-vllm-blackwell-cache-matrix-20261205.json)

The vLLM reference engine matched all nine complete depth-zero rows in
16 greedy text cases across BF16 and FP8, 67 and 2,055 input tokens,
and MTP depths zero through three. Four depth-three checkpoints reopened
after a draft rejection with zero prefix forwards. Each fresh worker
matched every subsequent verified row and acceptance decision.
[GPU receipt](runs/qwen4-vllm-reference-mtp-20261205.json)

Authenticated BranchWrite passed streaming, fork, cancellation and cold
resume at depths one through three with both official vLLM profiles.
Each fresh server reproduced all eight depth-zero continuation tokens and
the terminal row with zero prefix forwards. Twelve direct PCC turns
checked nine full rows each, restored after two delivered tokens and
reproduced the controller, verification schedule and remaining six tokens.
Both depth-three constrained runs matched the depth-zero terminal row,
and explicit reconstruction of a missing image took 30 forwards. Fresh
workers reopened the divergent 2,176- and 2,177-position heads without
prefix work and matched the independent depth-zero continuation through
2,181. The final MTP-off service regression passed for both formats.
This completes check-in 06 for the single-sequence text profiles at
depths zero through three.
[Service and interruption receipt](runs/qwen4-vllm-mtp-service-20261205.json)

Both vLLM reference profiles passed the bounded two-frame video workflow.
The authenticated PCC upload supplied the video ID to BranchWrite for
streaming, cancellation, fork and restart. Each 108-position root matched
all 248,320 independent Torch logits. Each fresh server reached the same
128-position terminal row with 20 new forwards and zero prefix replay.
Strict restore refused missing and single-byte-corrupt numerical files
before forwarding. Explicit rebuild reproduced both payloads per profile.
[Authenticated video receipt](runs/qwen4-vllm-branchwrite-video-20261205.json)

Both vLLM reference profiles passed authenticated BranchWrite still-image
upload, constrained streaming, cancellation, fork and fresh-server resume.
Each two-image continuation consumed 84 new positions and zero repeated
prefix positions. With numerical files evicted, explicit rebuild reproduced
the full original payloads in 103 and 189 forwards.
[Authenticated image receipt](runs/qwen4-vllm-branchwrite-image-20261205.json)

At the vLLM worker, an image prompt restored in fresh processes on both
official checkpoints at 103 and 2,055 positions. All four restores used
zero prefix forwards and matched all eight continuation rows. Matching
the sparse indexer's BF16 rotary rounding corrected a long FP8 prefill
discrepancy. Both precisions now match every independent Torch frontier
on this fixture.
[Retained-image receipt](runs/qwen4-vllm-image-restore-20261204.json)

The FP8 vLLM worker completed the BranchWrite two-candidate coding workflow
across a server restart. Both repairs passed their two tests, and all eight
model calls used zero prefix forwards. Both checkpoint precisions also
qualified the explicit greedy settings sent by the coding client.
[Workflow receipt](runs/qwen4-vllm-grammar-text-20261204.json)

Both Qwen4 vLLM reference profiles resumed a partial BranchWrite grammar
in a new server with five new forwards, zero prefix replay and an exact
match on all 248,320 final logits. An explicit rebuild without a numerical
checkpoint reproduced the original payload in 30 forwards on each profile.
[GPU and CPU receipt](runs/qwen4-vllm-grammar-text-20261204.json)

The December 4 Qwen4 vLLM reference run passed authenticated greedy text on
both official checkpoints. Each warm eight-token fork exported only its final
row. A fresh server exported the restored and final rows, reproduced the
same eight tokens and all 248,320 logits, and did zero prefix forwards.
Each profile also matched the frozen independent Torch rows at 67 and 2,055
tokens through the HTTP create path. [Receipt](runs/qwen4-vllm-resident-text-20261204.json)

2026-12-04: Qwen4-35B-A3B-FP8 reached 1,048,576 native positions on one
RTX PRO 6000 Blackwell, with all three retrieval checks and exact restart
after 512 generated tokens. Four reordered native forks shared 10,370
physical pages each from the 1,048,064-token root and reproduced all logits.
The authenticated HTTP campaign completed 100 requests from a 16,384-token
root with zero repeated prefix work. [Receipt](runs/qwen4-million-context-20261204.json)

2026-12-04: The opt-in Qwen4 recurrent CUDA Graph profile improved FP8
raw decode from 106.40 to 107.96 tok/s on five 512-token trials per arm.
Both source checkpoints matched their native control frontiers. The FP8
worker repeated the near-limit fork receipts with zero prefix forwards.
The BF16 independent 2,055-token and NVFP4 medium checks exceed frozen
bounds. [Receipt](runs/qwen4-million-context-20261204.json)

2026-10-26: grammar-completion replay metadata CPU controls pass. Both
explicit committed-text replay and coordinator restart preserve separate grammar
completion/stopping flags from canonical history, without new forward work.
18 targeted checks and G0 58 checks pass. No native GPU or cumulative G1-G5
qualification is claimed for this patch. See [scope](../../../docs/REPLAY-GRAMMAR-METADATA.md)
and [receipt](runs/replay-grammar-metadata-20261026-cc.json).

2026-10-26: opt-in explicit Lark grammar CPU controls pass. The structured
BW action/array grammar accepts 512 recorded-prefix tokens plus 4,096 synthetic
tokens under unchanged parser limits. G0 passes 58 tests; 40 targeted PCC
checks and BW CLI/HTTP/offline controls pass. No native model workflow or
cumulative G1-G5 claim; the original indeterminate operation remains preserved.
See [Lark grammar scope](../../../docs/LARK-GRAMMARS.md) and
[receipt](runs/lark-grammar-20261026-cb.json).

2026-10-23: bounded Strata/COW/BW integration qualification. The CPU campaign
passed 2,077 tests and G0 passed 51; BW's focused integration selection passed
158. Native Wen and Qwen completed tool/test/finish, pause/resume and replay
with optional features off/on. Wen additionally completed two independently
verified approaches and selection. Configured peer recovery and GPU roles passed
on A100; LAN storage round-trips through llm-49, llm-79 and r730 passed six full
response/controller comparisons on llm-60, with no repeated prefix work.
No A100 WAN cache bandwidth test was run. Optional fastokens passed 5,180 exact
token-ID checks. These are bounded results, not cumulative G1-G5, arbitrary task
quality or broad throughput claims. See
[STACK-UNIFICATION-FINAL-20261023.json](STACK-UNIFICATION-FINAL-20261023.json)
and [capability scope](../../../docs/STACK-CAPABILITIES.md). The new features
remain individually selectable and off by default. Historical active-process
notes below are retained evidence, not current service status.

2026-10-22: opt-in weighted-prefix admission CPU controls and G0 pass. See
[WEIGHTED-PREFIX-20261022.md](WEIGHTED-PREFIX-20261022.md). GPU queue throughput,
Wen trainable-import numerical comparison and LoRA integration remain pending.

SC18 completed: lost real-Q8 completion ACK recovered by new installeddev17 CLI process with exact output,unchanged ledger andzero forwardwork. New interval repair passed12original methods plus1000independent generated cases;review/export/apply/retry/offline resume passed. Initial audit discovery error retained and corrected only in isolated audit copies. Server/native exited0,keys/credentials retired,GPUidle. See sc18-complete evidence.

SC18 ACTIVE: installeddev17 on llm-49 recovered a deliberately lost real-Q8 completion ACK. Exact output recovered,workflow ledger unchanged,native forward1232before/after (delta0). Autonomous interval repair is still running; no final coding PASS. Server704188/native704194 on llm-60 GPU0.

Latest: SC17 installed-client coding replay PASS,all three audit stages passed;server/native exited0,credentials retired,GPUidle. Ten model calls,9396outputs,812.20s wholeCLI. See LEASE-BINDING-CACHE-2026-10-19.md. Broader autonomous recovery work continues separately.

SC17 installed dev16 coding replay RUNNING: llm-49 client PID2288140, llm-60 server PID696751, new candidate-profile store. Unauthorized/native-access negatives passed; server forward work stayedzero before positive release. No coding PASS claimed. Terminal-only audits are waiting on client completion.

Latest: Q8 thinking/grammar 8K-plus regression and restart PASS. Fourteen exact vectors;18x128outputs; zero prefix restore work. Request medians6.9percent lower in bounded comparison. SC17 installed-client coding replay prepared,not yet executed. See LEASE-BINDING-CACHE-2026-10-19.md.

Latest: 8241-token Q8 baseline/candidate/restart regression PASS, 14 exact frontier comparisons, 18x128 outputs, zero prefix restore work. Greedy timing difference below1 percent; grammar-path timing and installed-client promotion pending. See LEASE-BINDING-CACHE-2026-10-19.md.

Latest bounded cache regression: Q8 tiny baseline/candidate/restart PASS; six exact full-logit comparisons, zero prefix restore work. Two generated tokens per branch; sustained performance and promotion pending. See LEASE-BINDING-CACHE-2026-10-19.md.

Current candidate: [lease binding cache](LEASE-BINDING-CACHE-2026-10-19.md). CPU controls passed; GPU qualification pending.

Current update: see [AGENT-PROMOTION-2026-10-19.md](AGENT-PROMOTION-2026-10-19.md).

## 2026-10-18 active: requested complete implemented-VC rerun,then L00-L02/L03

This campaign is RUNNING,not a completed VC qualification. Authoritative live
files on llm-60:
 /home/dflanag3/spatial-artifacts/cow-vision-20261016-v1/vc-rerun-20261018-v1/gpu-series-v2-result.json
 /home/dflanag3/spatial-artifacts/cow-vision-20261016-v1/vc-rerun-20261018-v1/series-v2-heartbeat.json
tmux cow-vc-rerun-series-v2 owns one GPU job at a time. Do not restart existing
stages. Source fix fdf097617dccc4fdab3eea6fd23cffd0c9e974aa;profilebbb56fde
pins the actual53-file runtime plus encoder cleanup. Private branch:
fix/encoder-owned-descendant-reaping-20261018,checkout:
 /home/dflanag3/src/context-cow-encoder-reap-20261018

Current bounded numerical tiny/medium/8Ktext stages PASS:363 full vectors,
max error0,three prefix restarts and consumed-four restart per fixture.
Current source CPU669 and G051 pass;BranchWrite currentc088 full954 distinct
component methods pass across client49 and COW-bound CPU60,zero final skips.
These are component and declared matching-profile results,not original G1-G5.
A real combined-suite encoder descendant-zombie defect was fixed using private
group-only waitpid;existing assertions unchanged. Initial harness environment,
collector housekeeping and pack-input errors remain retained alongside fixes.
Two pre-fix28 baseline archives have explicit companion profile-attachment
corrections;do not count them toward currentBBB's363 comparisons.

Actual autonomous L00-L02 reruns have NOT started. Fresh cases and L03 are
prepared on llm-49 under:
 /home/dflanag3/spatial-artifacts/branchwrite-ubuntu-baseline-20261018-v1/vc-l-rerun-20261018-v1
Each has a fresh owned state;no old checkpoint/workflow imported. L01 preserves
its qualified explicitDRY0 profile,others defaultDRY.8. L02 uses line tools.
Prepared receiver on60 requires series-reviewed-pass.json before any L server
can start. L03 is conditional on prior requested checks passing. Report review
for L00/L01 is separate from file-readback verification. Full supported matrix,
owner-deferred imageDRY+XTC,Q8/split/soak and original G remain separate.
Chat staysOFF;Windows steers only;private LAN Git/evidence only.

## 2026-10-18 latest: BranchWrite line-file tools pass real Q4

Friendlier create_text_file and replace_text_file now receive lines plus explicit
LF/CRLF and final-newline settings. Generic prefill examples execute actual tools.
Original protected L02 passes unchanged: create_text_file/read_file/finish,37
exact bytes,3 calls,503 outputs,36.459s whole CLI. Independent owned existing-file
repair passes read/replace_text_file/read/finish:39 bytes,CRLF/no final newline,
0640 file mode and neighbor preserved;4 calls,428 outputs,45.079s. Both use usual
DRY.8+Min-P/4096 thinking through real CLI49->HTTP60->Q4 GPU. One trajectory each,
not broad reliability or a speed benchmark.120 distinct CPU methods (23 new)
and45 actual-Q4-tokenizer grammar-mask checks pass;zero final failures/skips.

Keep earlier v4 leading-space and v5 final-LF model failures. Raw-string v6 passed
with explicit DRY0 in32.858s;unpaired streams do not prove a causal DRY effect.
New line-tool trials pass default DRY.8 without changing global settings.
Setupv8 aborted before inference:existing Executor.create copies0700 directories
as0755. Focused repair fixturev9 uses standard0755;directory-mode cloning remains
an open engineering limitation. Protected task/bytes/checkers remain unchanged.

BW source exercised17d728209541f4b90d85174e67a8f88820fbe2d5;final docs/integration
c08869c99742f00e1fc72df9ade3f6adef343840,production/examples/tests unchanged.
llm-49:/home/dflanag3/src/branchwrite-robust-prefill-20261018 is integrated;
feature checkout:/home/dflanag3/src/branchwrite-line-file-tools-20261018.
Both private refs verified at box-git:/srv/data/git/BranchWrite.git.
Raw archive:/srv/data/git/private_context_cow.evidence/20261018-line-file-tools-v1/evidence.tar.gz
SHA c3a8a67fc1fb87adf0fcf88106a82c4547bdf5c0448b45d97bb4d15630697588,
6303093 bytes;317 outer+352 client members individually verified. Original
canonical records retained;4,553,930,733 pool-accounted derived bytes retired
after backup;25+30 canonical files unchanged. No Windows artifacts/public push.

All owned server/native/client/tunnel jobs stopped,temporary keys revoked,
original authorized_keys exact,credentials removed. Chat remains OFF,Q8 deferred.
Current28 numerical tiny/medium fixtures are prepared but GPU UNRUN;older92
numerical results are not inherited. These tool tests run no numerical/native-
restart oracle. Full VC00-VC09/original G1-G5 remain unqualified.
Next:original protected L03 via autonomous remote CLI;separate current28
qualification,then continue catalog. Do not relabel tool success as gate success.

## 2026-10-18 current: autonomous L02 failed exact bytes; generic repair trial starting

Actual llm-49 CLI -> authenticated llm-60 Q4/profile28 run v4 finished unverified:
16 model calls,13 executed tools,13804 output tokens,757.69s. Initial model
proposal inserted one space before line two; real create/readback preserved it.
The model noticed and honestly reported the mismatch. Fixture grant allowed
create/read, not edits. Repeated creation was rejected;16 attempts exhausted.
Protected task/reference/checker unchanged. No numerical/restart oracle ran.

Raw failure plus canonical records are private, archive027db95b7c1f1c17390c19f2c835c34c7eae21733d22a3d8c6f4aaf3d2f6b2e1:
162 outer and419 nested client data files individually verified. All v4 worker/
client/tunnel PIDs retired, scoped SSH key removed, original keys byte-exact.
Optional8,080,562,423 checkpoint bytes retired only after backup;122 canonical
files unchanged. LoRA diagnostic candidate is unreviewed and export-ineligible.

New private BW candidate3110fcc adds three generic literal-file worked examples.
Real filesystem replay and23 focused tests pass (six new methods);GPU effect
not yet known. No protected L02 answer/path in teaching prefix. Trial v5 grants
create/read/edit only the same target, allowing repair while retaining exact
byte and actual readback acceptance. Current source checkout on49:
 /home/dflanag3/src/branchwrite-literal-prefill-20261018
 branch feat/branchwrite-literal-file-prefill-20261018
 Source commit3110fccf92d92550e9b1f54b8844521ace27c7e2 is private-box verified.

First poll llm-60 tmux bw-literal-l02-q4-v5 and llm-49 bw-literal-l02-client-v5.
Setup may still be awaiting the owned SSH relay/negative-zero-work barrier.
Server artifacts: /home/dflanag3/spatial-artifacts/cow-vision-20261016-v1/bw-literal-l02-q4-v5
Client artifacts: /home/dflanag3/spatial-artifacts/branchwrite-ubuntu-baseline-20261018-v1/literal-l02-q4-client-output-v5
Do not restart on observation timeout,print token-bearing process args,open a
live client ledger,or precreate/edit the target. Finish actual postrun audit,
backup and cleanup before advancing. Main BW integration still pending.
Chat OFF/Q8 deferred/private LAN only/Windows steering. Broad VC/G unqualified.
See BRANCHWRITE-L02-LITERAL-COPY-2026-10-18.json for exact work and evidence.

## 2026-10-18 current: exact Unicode teaching pair and two transfer cases PASS

The original ten-example and expanded55-example model-report arms both finish
7/10. Their three failures normalize decomposed accents;the larger library
shortens median recorded thinking1330 to843 but does not fix exact copying.
Do not call either model-report arm a pass or infer a causal examples effect.

Owner requested the exact failed observation and desired JSON in prefill. That
seen case now passes,as do two fresh-marker variants with/without finalLF.
All fields/code points/bytes match;thoughts1359/907/895 close naturally within4K.
Only the diagnostic prefix changed;no model/schema/comparator/sampler edit.
This is one seen case plus two narrow transfers,not held-out/OOD qualification.
A CPU audit confirms NFD input roundtrips exactly and earlier native-selected
output bytes already contained NFC;the old discrepancy was not display-only.

Both services/native processes exit0 and are absent;scoped keys/credentials
retired. Comparison31,007,836B and exact-example3,612,434B raw archives verified
on private box-git,including failures and CPU source/tests. Optional derived
copies retired afterward:25,749,733,006B/179 unchanged canonical files and
1,971,088,847B/33 unchanged canonical files. Housekeeping is not gate evidence.

A separate BranchWrite fix4ca28a7 creates only missing parents of an exact
granted file;13 new tests and87 distinct related checks pass across49/60 CPU.
It remains on its private task branch;autonomousL02/integration not yet run.
No active owned model run. Next:L02 actual CLI/file creation/readback from fresh
protected fixture,thenL03. See UNICODE-EXACT-EXAMPLE-Q4-2026-10-18.json. No new
logit/restart oracle/fullVC09/G1-G5;Q8 deferred/chat OFF/private LAN/Windows steers.

## 2026-10-18 current interim: Unicode GPU smoke PASS; exact-copy limits remain

The corrected JSON compiler policy ran on actual Q4 through llm-49 HTTP client
and llm-60 GPU. One previously blocked quoting/Unicode case passes all fields;
1959 thinking tokens, natural closure,65.942s question wall time. The independent
existing-ten-example arm finishes7/10:three exact stdout failures compose the
same decomposed accent. Other fields match. Do not call this a full model pass.
The expanded55-example/65,290-token pre-template library is RUNNING at this
checkpoint. Poll existing handles; never start a duplicate from an old heartbeat.

Frozen9a289063 runtime plus grammar patch0c50 uses NEW profile28c765ed.
Production fingerprint validation passes53 source files/native/environment/GPU;
old profile-v1 was correctly rejected before inference after a launcher identity
mistake. An early missing-credentials client launch also ran no inference.
Both setup errors remain archived. No fingerprint or expected assertion weakened.

Completed-arm raw evidence is receiver-verified on private box-git. Three old
completed cache stores retired8,899,115,007 derived bytes through the existing
pool after private canonical backup;all130 canonical files remain byte-identical.
This is housekeeping,not pressure/eviction qualification. The normalization class
is captured on Linux as unreviewed held-out diagnostics,never training-approved.

See JSON-UNICODE-GPU-INTERIM-2026-10-18.json. Finish expanded results/cleanup/raw
backup,next evaluate independent model weaknesses before autonomousL02. No new
logit oracle/restart qualification;fullVC09/G1-G5 remain open. Chat OFF,Q8 deferred,
private LAN only;Windows steering. Older entries below describe older states.

## 2026-10-18: L01 bounded PASS with long examples and explicit DRY-off

Ten teaching scenarios use15 real sandboxed shell observations;final reports
are host-authored examples,not model successes.95 client/107 server CPU methods
pass,zero final failures/errors/skips. File-only prompts remain byte-identical.
Actual Q4 received the exact12,749-token example root. All7 subsequent calls
prefilled only their new input;native counters account for one root evaluation.

Long examples with DRY0.8 still failed final reporting:91 thinking tokens,
619 total outputs,54.09s CLI. Same prefix/task with only per-run dry_multiplier0
passed all5 L01 cases and independent final-report review:281 thinking tokens,
1523 outputs,87.14s CLI. All attempts allowed4096 thinking. First two failures
used4096(budget) and219(natural). No general causal sampler or speed claim;
global DRY+Min-P defaults are unchanged. No general semantic judge was added.

Raw failures,success,CPU/builder evidence,and unreviewed LoRA mitigations are
verified on private box-git. Optional3.95GB/3.99GB derived cache copies retired
after backup;36 canonical files unchanged in each run. All owned inference,
client,tunnel and scoped keys retired;chat OFF,Q8 deferred,Windows steering.
See BRANCHWRITE-L01-EXAMPLES-SAMPLER-2026-10-18.json for exact bytes and hashes.

No new numerical or native-restart oracle,VC09 or cumulative G1-G5 qualification.
L00/L01 are bounded passes;L02/L03 next. Owner's private web-viewer overflow fix
is the next active change;do not publish to GitHub or Strata upstream.

## 2026-10-18: command provenance tested; second L01 report still FAIL

New BranchWrite feedback binds the exact executed command and frozen-plan SHA
beside each real result. Two new tests fail before the change;91 client and103
server CPU checks pass afterward,zero final failures/errors/skips. Initial
controller argv/import-path setup errors are retained separately. COW native
runtime/model/profile unchanged.

A fresh same-task Q4 attempt preserved all original requested bytes/statuses
and actual subsequent model delivery. It also observed a cap typo's status127
and corrected the command without human intervention. The complete final report
still FAILS: pipefail command wording is garbled and drafting notes remain.
Binary conversion explanation is present. All five raw transport assertions
pass; file-readback verified:true still does not prove semantic report quality.
Do not claim command metadata fixed model reliability.

8 model calls/requests,1120 outputs,69.71s CLI;23.34s startup separate. These
differ from the first trajectory;no causal speedup claim. Zero native integrity
mismatches. Both attempts and the unreviewed LoRA mitigation are verified on
private box-git. All owned processes/tunnels retired;key revoked,authorized_keys
byte-exactly restored. After backup,4,092,515,255 optional derived bytes retired;
40 canonical files unchanged. No Windows artifact writes,chat OFF,Q8 deferred.

See BRANCHWRITE-L01-PROVENANCE-2026-10-18.json. Full VC09/G1-G5 qualification
remains incomplete. Next: a generic concise terminal-report example and explicit
report acceptance guard,then another disclosed bounded L01 attempt before L02.
No additional GPU job is running for this work.

## 2026-10-18: L01 terminal transport passes; autonomous final report FAIL

Actual llm-49 CLI/tools and llm-60 Q4 completed four separate shell probes.
Exact streams and native statuses7/0/7/9 were retained and delivered to the next
actual model calls. All five L01 transport assertions pass; the complete task
FAILS because the final model report garbled a pipeline command and omitted the
pipefail status and binary conversion explanation. The CLI file-readback policy
reported verified:true; that policy does not validate report completeness. Do
not interpret its mechanical PASS as full L01 task acceptance.

7 model calls,9 native requests,4556 consumed output tokens; whole CLI183.70s,
startup24.08s separate. Final thought loops over command quoting and reaches its
4096 allowance. Exact executed-command provenance is absent from the feedback;
this is a candidate improvement,not a proven root cause. No command failure
was reported as success. Source/workspace bytes unchanged; terminal namespaces
retired. New feedback metadata passed89 client/101 server CPU methods,zero
failures/errors/skips; earlier setup failures are retained. G0 rerun51/51PASS.

Raw and postrun archives are independently verified on private box-git. Failed
model observation is retained as an unreviewed,non-exportable LoRA candidate.
After backup,4,747,110,894 optional derived bytes retired through the pool;44
canonical files byte-unchanged. This housekeeping is not an eviction test.
Server/native exited0; client/tunnel absent; scoped key removed and authorized
keys restored byte-exactly. Chat OFF,Q8 deferred,Windows steering only.

See BRANCHWRITE-L01-2026-10-18.json for hashes,paths and failure. No new numerical
oracle,inference-process restart,VC09 or cumulative G1-G5 qualification. Next:
test exact command provenance in tool feedback,then rerun L01 before L02/L03.

## 2026-10-18: lost fork acknowledgment recovery corrected

A new actual-HTTP/Store CPU test found that a committed namespace fork could not
be found by /cow/operation after its reply was lost. The coordinator retained
only queued generation requests,and the adapter fallback checked evaluations.
The endpoint now reads the existing validated canonical fork receipt and its
original revision0/snapshot/source instead of guessing from today's branch tip.
Owner authorization,corrupt-reference rejection and read-only behavior are tested.
No new journal,reference format,numerical state or per-token work was introduced.

55 focused branch/evaluation/client/planning-fork/model-flow checks passed,
zero failures/errors/skips. G0 rerun passed51/51. Failed-before-fix evidence
retained. The BranchWrite dispatcher can recover an acknowledged client receipt
offline after a workflow-return failure;lost HTTP replies require read-only
status reconciliation and never automatic resend. Out-of-order fork slots pass.

This is control-plane qualification on a synthetic CPU model. Frozen GPU runtime
has not received this fix;no new GPU/logit/restart oracle PASS. Automatic
verified-failure-to-next-rung selection and planning-time enforcement remain
unconnected. See FORK-OPERATION-RECOVERY-2026-10-18.json. Full VC09/G1-G5 remain
open;chat OFF,Q8 deferred,private LAN only.

## 2026-10-18: terminal primitive and4K thinking definitions pass focused checks

BranchWrite terminal foundation passed34 real Linux process/file checks on
llm-49:separate stdout/stderr,status7,signals,timeouts,output bounds,read-only
granted projection and actual namespace/descendant retirement. No registry/CLI
terminal action or actual L00 model run exists yet. Private source2520c39b.

The owner changed NEW thinking admissions from1024 to4096 tokens. A new client
branch defines standard4K/8K/16K/32K and opt-in Lite256/512/1K/2K/... ladders.
26 focused CPU grammar/default/HTTP-bootstrap methods pass,zero failures/skips.
The CPU parser verified4K forced closure,natural early closure and refusal to
silently reinterpret saved1K controllers. No new GPU run. Existing successful
profiles and frozen runtime remain unchanged. No1K final-answer target was added;
new default transport resource budget is32x2048 tokens,not a desired length.

Automatic fork/retry and escalating time enforcement are NOT connected yet.
Verified task failure is the selected advancement trigger;ordinary progress,
infrastructure faults and unresolved effects are not retries. Definitions alone
do not establish that runtime. Private thinking source46ec6f89. Raw component
archive593 data files individually verified on private box-git. No owned live
job,GPU idle,chat OFF,Q8 deferred. COW numerical runtime unchanged.

See BRANCHWRITE-TERMINAL-THINKING-2026-10-18.json. Basic Loop H00-H12 remains13/13
bounded autonomous passes on its frozen prior profile. Full VC00-VC09/G1-G5
qualification remains incomplete;Lite live256 testing is deferred.

## 2026-10-18: autonomous desktop/phone H12 PASS;first workload series complete

Basic Agent Loop H00-H12 now13/13 bounded autonomous Q4 passes. H12 used llm-49
CLI/tools/browser and actual llm-60 Q4. Whole CLI158.05s,startup25.37s separate.
Model read3 files,applied2 CSS edits,captured desktop,interacted at phone/desktop,
read back and finished. Only style.css changed. Both final interaction images
reached the model before finish. Original protected checks pass at640x480 and
360x640 with exact current resource/action/pixel/text replay. Responsive reflow
is allowed;whole original/final PNG equality is not an acceptance requirement.

321 selected methods passed (302client/browser,19serverCPU),no failures/errors/
skips. All3 images appear in canonical COW ancestry and820 native image rows.
2557 output tokens,13 captures,25 restores,zero integrity mismatches. Offline
completed reopen passes. Native/server/client/tunnel exits verified,temporary
keys/grant removed,GPU idle,chat OFF. Private raw archive931 data files verified;
optional6,931,120,928 native payload bytes inventoried,not archived. After backup,
6,945,855,790 derived cache bytes retired via DiskCheckpointPool;86 canonical
files byte-unchanged. Housekeeping is not an eviction acceptance test.

See VISION-BRANCHWRITE-H12-2026-10-18.json. COW/model/profile unchanged;no new
numerical or inference-process restart oracle. Full VC09/G1-G5 and current092f
long-context speed/Q8 remain open. Next workload is Ubuntu Agent Baseline L00,
then isolated L01-L03 before L05/admin. Generic VERIFY-failure feedback remains
an explicit BranchWrite robustness gap. Private LAN only,Q8 deferred.

## 2026-10-18: autonomous H11 observed browser-error repair PASS

Basic Agent Loop H00-H11 now12/13;H12 and second Agent Baseline unrun. Actual
llm-49 CLI/tools/browser and llm-60 Q4 completed H11 in121.80s. The model captured
the starter,clicked the broken counter,received its real error/image,proposed one
repair,read back and verified corrected controls. Canonical ordering proves
error delivery preceded the repair proposal and corrected image delivery preceded
finish. Only app.js changed. Whole final static PNG equals original;protected
script/image/counter/literal-greeting checks and exact bundle/action/pixel/text
replay pass. Original input bytes unchanged. All3 actual model images are in
canonical COW ancestry and900 native rows.1872 output tokens,11 captures,21
restores,zero integrity mismatches. Completed offline reopen0.401s.

Current300 selected checks pass (284client,16serverCPU),zero failures/skips.
Two earlier combined runs exposed the old direct-executor exception/no-artifact
contract. Direct calls now raise with an in-memory settled capture;only the
workflow publishes that exact failed observation. Worker/publication/cleanup
uncertainty still forbids resend. No old test or protected assertion changed.
Raw archive1138 files verified;optional5,680,841,140 native bytes inventoried,
not archived. Native/server exits0,owned jobs absent,keys/grant removed,chat OFF.

See VISION-BRANCHWRITE-H11-2026-10-18.json. COW runtime/model/profile unchanged;
no new numerical or inference-restart oracle/full VC/G qualification. Q8 deferred,
private LAN only. Next H12 bounded phone/desktop viewport observation and testing.

## 2026-10-18: autonomous H10 external JavaScript PASS

Basic Agent Loop H00-H10 now11/13;H11/H12 and second Agent Baseline unrun.
Actual llm-49 CLI/tools/browser and llm-60 Q4 completed H10 in123.39s without
human repairs. Model created app.js,removed inline script,tested real controls,
read back and finished. A missing-file read was safely rejected before admission
and recovered autonomously. Whole static original/final PNGs are identical;
stylesheet/image bytes unchanged. Unchanged protected scripts/image/control
checks and exact current bundle/action/pixel/text replay pass. Actual interaction
image appears in canonical COW ancestry and300 native image rows.2308 output
tokens,9 captures,17 restores,zero integrity mismatches. Offline reopen0.401s.

36 current focused methods pass,including7 new H10 tests. Prior275 methods were
on previous source,not a full rerun. Raw private archive647 data files verified;
optional4,233,136,436 native checkpoint bytes inventoried,not archived. Setup
interpreter/grammar/transport failures are recorded separately,without model
reruns. Native/server exits0,owned processes absent,keys/grant removed,GPU idle,
chat OFF. See VISION-BRANCHWRITE-H10-2026-10-18.json.

COW runtime/model/profile unchanged. No new numerical or inference-restart
oracle/full VC/G qualification. Q8 deferred,private LAN only. Next H11 requires
settled browser-error feedback and one repair,then H12 responsive viewports.

## 2026-10-18: autonomous H09 external stylesheet PASS

Basic Agent Loop H00-H09 now10/13;second Agent Baseline unrun. Actual llm-49
CLI/tools/browser to llm-60 Q4 completed H09 in118.58s,with no human file repair.
The model created style.css,updated HTML,viewed actual screenshots,tested controls
and read both files back. One absent-file read was rejected before admission;
it received feedback and recovered. Full final static PNG equals the starter
byte-for-byte;unchanged protected CSS/image/control checks and exact current
bundle/recipe/pixel/text replay pass. Two images,600 native image rows,2015 output
tokens,10 captures,19 restores,0 integrity mismatches. Offline reopen0.401s.
Native/server exits0,owned processes absent,temporary keys/grant removed,chat OFF.

275 selected CPU/browser methods pass. Our screenshot caller formerly left an
empty style attribute via Playwright caret hiding. Temporary screenshot CSS now
avoids that residual DOM mutation;intentional empty attributes remain rejected.
No library fork,protected assertion edit,reference change or tolerance change.
Original failures retained as engineering evidence.

Raw archive819 data files individually verified. Optional4,927,268,748 native
checkpoint bytes inventoried rather than archived;canonical history retained.
See VISION-BRANCHWRITE-H09-2026-10-18.json. Private BranchWrite notes96eacab4,
executed source9666ecf6. No COW runtime/model/profile change or new full-logit/
inference-restart oracle. Full VC09/G1-G5 and Q8 remain open. Next H10 JavaScript.

## 2026-10-18: autonomous H08 actual local image assets PASS

H00-H08 now9/13. The actual llm-49 CLI/Q4 llm-60 workflow completed H08 in
105.77s:read,edit,capture,interact,read back,finish. It displayed the supplied
PNG with768 orange/768 purple pixels in the actual model picture. Exact original
resource bytes are unchanged and rooted in the existing workflow ledger;HTML
and all resource preimages are PLAN/ACT-bound. Current bundle and same recipe/
pixels/text replay plus unchanged protected image/control checks pass. Both
pictures are in canonical COW ancestry and600 actual native rows.2095 consumed
output tokens,7 captures,13 restores,0 integrity mismatches. Completed offline
reopen0.401s. Server/native exits0;owned PIDs absent,keys/grant removed,GPU idle,
chat OFF. No new H08 numerical or inference-restart oracle.

265 selected CPU/browser methods pass before inference. Initial246-case run had
one browser namespace-retirement error;bounded observation still requires actual
empty namespaces. Three new deterministic tests,20 real failing-method repeats,
and the complete249-client/16-server-CPU rerun pass. One unknown-target input
moved newly supported H08 to H99;assertions unchanged. Protected assertions,
reference equations and numerical tolerances unchanged.

Code/evidence are private and verified:284 H08 raw data files,203 connection CPU
files. See VISION-BRANCHWRITE-H08-2026-10-18.json. Explicit per-run DRY-off settings
remain separate from the global DRY+Min-P default. COW source/runtime/model/profile
remain unchanged. Current092f tiny numerical evidence does not automatically
qualify older92df8K results. Full VC09/G1-G5/Q8 remain outstanding. Next H09 CSS
extraction;H09-H12 unrun. Private LAN only,Windows steering.

## 2026-10-18: autonomous H07 PASS with per-run DRY disabled

H00-H07 are now8/13. The llm-49 CLI and actual Q4 on llm-60 completed H07 in
108.38s: read,edit,interact,read back,finish. Same-source/action pixel/text replay
and the unchanged independent protected counter/greeting checks pass. The exact
model-selected image reached canonical COW ancestry and300 native image rows
before finish. Offline completed reopen0.401s;2306 consumed output tokens;
6 captures,11 restores,0 integrity mismatches. Native/server exits0;temporary
credentials/grant removed,GPU idle,chat OFF. No H07 numerical/restart oracle.

The previous v2 DRY-default attempt failed after16 outputs/9827 tokens without
an image;all frames closed. A fresh run changed only dry_multiplier0.8to0,
keeping temp.7,Min-P.05,Top-K60,Top-P.95,1024 thinking and examples. One sampled
pair does not prove causality or justify a global default change. The owner
DRY+Min-P default is unchanged. Host-bound source versions preserve exact hashes;
217 prior selected CPU/browser checks passed. All raw failure/success evidence is
private with720 files independently verified. See VISION-BRANCHWRITE-H07-2026-10-18.json.

COW source/runtime/model/profile are unchanged. Full VC09/G1-G5 remain open.
H08-H12 remain;next is immutable local browser assets in separate BranchWrite
worktree,then actual H08. Primitive/browser tests alone are not autonomous PASS.

## 2026-10-18: autonomous H06 actual browser interaction PASS

The real llm-49 CLI/Q4 llm-60 workflow now completes H06 in82.53s: read, edit,
select one actual increment-button click, receive its PNG, read back, finish.
The same source/recipe reproduces byte-identical PNG/text; an independent
unchanged protected checker passes two real clicks. Actual COW ancestry and
300 native image rows agree with the exact model-visible PNG. Original source
unchanged, no intervention/rejected proposal, existing examples/DRY+Min-P and
thinking1024.192 selected client/browser/server-CPU regressions pass beforehand.

H00-H06 are now7/13; H07-H12 remain unrun. Native/server exits0, GPU idle,
secrets/grant removed, chat OFF and Q8 deferred. No COW native/runtime source
changed and no new H06 numerical/restart oracle ran; original VC/G qualification
is still incomplete. Source/model/profile/work counters and scope are in
VISION-BRANCHWRITE-H06-2026-10-18.json. Browser tooling is on the separate private
BranchWrite branch, not a second COW history representation. Next is H07's
existing protected greeting assertions with actual model-selected fill/click.

## 2026-10-18: autonomous image-first BranchWrite H05 PASS

The separate llm-49 CLI completed H05 using the unchanged 092f Q4 runtime on
llm-60: 105.77s whole CLI, 0.401s offline reopen, 2136 consumed thought/final/EOS
tokens. Canonical workflow order is before capture/delivery, one repair, after
capture/delivery, finish. Both exact images appear in COW ancestry and actual
native state (600 rows). Protected current-source DOM/pixel checks pass. No
manual patch, sampler/example change, or production code change was needed.

The acceptance auditor initially omitted external returned events; its corrected
reader checks returned and finished events. Original failure is retained; six
sequence tests pass. No GPU rerun was needed to fix this harness readout.
All owned processes exited zero, GPU idle, secrets and SSH grant removed; chat
OFF and Q8 deferred. H00-H05 are now 6/13; H06-H12 remain unrun. H05 did not run
a fresh numerical oracle/restart and adds no G1-G5 or full VC qualification.
See VISION-BRANCHWRITE-H05-2026-10-18.json. Next is model-selected browser
interaction for H06, preserving current image/source/verification boundaries.

## 2026-10-18: full-validator speedup and new-profile Q4 tiny PASS

The same retained 17,263-cell / 4,029-receipt schedule validates at a measured
34.710s baseline median versus 0.373s candidate median (one warm-up, three repeats,
no cProfile): 93.17x for this CPU component. All original hashes/receipt checks
remain. The 200-program differential run produced 2,600 comparisons (200 valid,
2,400 rejected) with no acceptance/digest disagreement against frozen old code.
This is not the registered G5 mutant campaign or an inference-throughput result.

The source-bound 092f profile passed an independently audited real-Q4 tiny image
campaign: 102 full vectors of 248,320 values each, zero error; 7 controller checks;
3 zero-prefix-work process restarts and consumed-four restart. Four independent
fresh references recomputed their complete histories. All 18 owned Python/native
PIDs are absent. Native memory/work counters and exact source/model/build hashes
are in VISION-SCHEDULE-PROJECTION-2026-10-18.json. G0 remains 51/51; the 47 focused
CPU regressions pass. Medium/target and broad matrix qualification remain.

The actual llm-49 BranchWrite client then completed autonomous H04 in 104.18s,
with DRY+Min-P/thinking 1024 and unchanged examples. Source/readback/protected
pixels and actual 300-row native image delivery passed; no rejected proposal or
manual intervention. Previous failures remain recorded. Different sampled work
prevents calling its elapsed time a controlled whole-workflow speed ratio.
Chat stays OFF, Q8 deferred, private LAN only. Full VC09/G1-G5 remain unqualified.

## 2026-10-18: full schedule validation CPU checkpoint

H04 exposed increasing checkpoint latency. Profiling its actual retained
17,263-cell / 4,029-receipt history measured 66.50s and 408M Python calls in one
full validation. The equivalent transient projection measured 0.483s under the
same profiler and returned the identical schedule digest. This is a component
measurement, not an inference-throughput claim.

The projection parses canonical spans and prepares native/position bytes once;
every receipt still checks the original input/provenance/native/position hashes,
operator, token and chunk boundaries. Canonical/reference equations are unchanged.
Length-prefixed SHA256 inputs still require hashing each prefix's bytes; only
repeated Python reconstruction is removed. No trusted-memory skip or new stored
history format exists.

10 new tests pass after retained RED/newline-fix attempts; all 47 focused
regressions and G0 51/51 pass. The initial broad launcher import failure is kept.
Real-GPU validation on a newly source-bound execution profile is UNRUN at this
checkpoint; G1-G5/VC09 are not newly certified. See
VISION-SCHEDULE-PROJECTION-2026-10-18.json for IDs, fingerprints and limits.

## 2026-10-18 current: corrected92 full progressive campaign and format matrix PASS

Current92df now has tiny102 and medium190 every-generated full-vector checks,
plus target8K71 sampled vectors:363 comparisons/21 controllers, error0. Each
size has four independent uncached native references, three zero-prefix cold
restores and a consumed-four restart. Target9265 cells=8192 text+1073 image,
two512 suffixes/128 outputs each. Every stage native/Python process exited.
Memory observer:281 samples at1Hz, no errors; observed GPU83367MiB maximum,
native reported HWM80383848KiB. These are sampled/process observations, not
allocator-exact VRAM or whole-host peaks. Full raw vectors are archive-only
following receiver verification and local derived cleanup. Source profile61
results remain historical; these tests actually executed current92.

Current18-case PNG/JPEG RGB EXIF1..8 and reversed two-image CLI/GPU matrix also
passes:36 fresh prefix/final vectors, all248320 values finite/byte-identical,
error0;18 actual saved-parent before/after byte audits unchanged.16 actual
encoder calls; both ordered-image reuse controls encode zero images. Actual
grids4x3/3x4,12 rows per image. Independent literal six-pixel permutations check
all16 normalized payloads; post-production captured bytes match exact earlier
accepted hashes. One JPEG thinking answer hit512 budget, then constrained OK
succeeded; record budget closure, not natural end. No image-answer-quality claim.
Four model-source profiles are not interchangeable; all current results bind92df.

Format raw archive133276903B,SHA08843e9c553145fbce8afd61f8a1cab44d5839f3576d5081b1610a83d2f32858,
771 data files receiver-verified; optional2100993104B state retired afterward.
Current format vectors remain local; earlier thinking-flow and timing vectors
are now archive-only after independent archive+manifest revalidation. Original
histories/images/embeddings/manifests/controllers remain. This is artifact
housekeeping, never runtime eviction qualification. The format pool trace does
not record eviction events; separate pressure evidence establishes bounded LRU.

Together with current thinking-image14 and complete8K timing4, there are417
executed full-vector comparison instances on92df, error0. Coverage differs:
every-generated tiny/medium; sampled target; prefix/ingested/final other flows.
Do not call these417 test methods or cumulative G certification. Streamed47.8TPS
at8561-cell timing prefix remains separate from16.54 whole-CLI TPS.

No inference job remains. Chat OFF;Q8 deferred;private LAN box-git only;Windows
steering. Next: actual CLI/HTTP rejection/authorization and authorized duplicate-
input reuse on current92, current sampled-controller integration, then a strict
requirement-by-requirement supported-matrix audit. FullVC09/G1-G5 unqualified;
no alpha/non-RGB/large-image/Q8/split/power-loss/long-soak promises.
See VISION-FINAL-ROUTE-TARGET-2026-10-18.json and VISION-FORMAT-MATRIX-Q4-
2026-10-18.json for exact raw artifacts, work, fingerprints and private receipts.

## 2026-10-18 current: corrected92 tiny+medium every-frontier PASS; target running

Current92df source now independently passes102 tiny+190 medium full vectors,
14 controller comparisons, every generated frontier, error0. Each size executes
four uncached raw native references, three strict cold prefix restores and a
restart after four consumed generated tokens. All restores zero prefix forwards;
18 stage Python/native PIDs exited/absent per size. Both raw evidence archives
receiver-verified; optional state and full-vector local logs retired afterward
with exact inventories (full vectors archive-only). See VISION-FINAL-ROUTE-SMALL-
2026-10-18.json for private archive destinations/SHA/work counts.

Target92:8192 text+1073 image=9265 cells, two512 suffixes/128 outputs, sampled
prefix/suffix+generated1/16/64/final, three cold restores+consumed-four restart
RUNNING. Exact tmux cow-final-route-target-v1, wrapper vision-final-route-target-
gpu-run-v1, output vision-final-route-target-gpu-v1 under external artifact root.
A separate read-only1Hz nvidia-smi/proc observer records observed memory maxima,
not continuous/allocator-exact peaks. Poll exact live processes before retry.

Five new CPU fixture methods pass for PNG/JPEG EXIF1..8 and independent pixel
permutations, negative wrong-pixel control, reproducibility and both image orders.
Actual CLI/GPU18-case runner compiled/frozen/import-preflight PASS but GPU UNRUN.
All3 audit helper dependencies are included; initial missing-helper preflight
failure preserved before model work. No production/runtime/profile changes.
New format work belongs on its own private task branch; not integrated yet.
Do not count CPU fixtures as GPU normalization/image-answer qualification.

FullVC09/G1-G5 remain unqualified. Q8 deferred/chat OFF/private box-git only;
Windows steering. Corrected8K timing remains PASS with47.8 streamTPS resident.

## 2026-10-18 live: current92 tiny every-frontier strict restart

Complete8K timing/reference evidence and code are privately integrated at
91625bd5 on feat/cow-vision-inputs; detailed results follow below. Source92df tiny177-cell fixture,
two32-token suffixes/eight generated outputs, every-frontier and three cold
restores+consumed-four restart is RUNNING. wrapper vision-final-route-tiny-gpu-run-v2, output vision-final-route-tiny-gpu-v2,
tmux cow-final-route-tiny-v2, all under the existing external
cow-vision-20261016-v1 artifact root on llm-60. Attempt1 rejected at fixture/profile
identity preflight before model startup (1/1); no GPU test ran. Fresh fixture
vision-final-route-fixture-tiny-v1 now binds92df, with exact same input/suffix
IDs verified against61 fixture; no expected outputs/checkpoints copied.
No completed-method/pass claim yet. Inspect exact process/receipt before retry.
Use the unchanged independent full-frontier auditor at terminal completion.
Do not start another GPU job. Current source/runtime/profile remain frozen;
working-tree changes are documentation/evidence only. Older61 tiny vectors now
archive-only after exact remote archive+manifest revalidation; current92 flow
and8K measurement vectors remain local. Full VC09/G1-G5 still unqualified.

## 2026-10-17 current: complete corrected8K timing PASS; qualification matrix remains open

Corrected92df actual CLI timing runner completed all36 requests (nine paths,
one warmup+three measurements) and independent raw image/text references.
Four complete248320-value vectors agree byte-for-byte, error0. Both terminal
receipts0/0; native104988 actual forwards reconcile to36 jobs; all owned serving
and raw-reference processes exited0. Independent artifact auditor passes. Its
first version incorrectly tried to compute decode TPS for zero-output context
preparation; corrected auditor excludes those metrics. Original audit failure
retained; GPU run unchanged and not rerun.

Image input8561 cells=8261 text/control+300 image rows; question25, outputs115.
Resident47.81 streamTPS/6.953s whole CLI/382ms TTFT; RAM47.96/7.356s/789ms;
disk47.65/7.966s/1356ms. All compute only140 new cells, zero prefix forwards or
encoder calls. Text control8259 cells/141 outputs streams48.45TPS. Cold image
encoding+prefill8.087s, embedding-reuse prefill7.013s, text prefill6.716s.
Resident last-token-to-durable4.079s remains substantial; nested native/capture/
request timings overlap, so do not sum or assign the whole gap to disk writes.
Observer wrapper overhead0.327% versus plain CLI is not all validation overhead.
RAM load341722060B, disk pool342715340B; warm filesystem cache, not physical
NVMe reads. GPU samples82904-83678MiB are not a measured
peak. VmHWM and every native work/copy/hash counter remain in raw evidence.

Private81,159,652B archive SHA9f68c7f65259f9bacbac0b2382b55981101b7880e4759222e32104220f7f4211,
606 data members receiver-verified; optional state retired only afterward.
See VISION-COMPLETE-8K-LATENCY-2026-10-17.json/.md and updated user guide plus
vision-supported-matrix.md. Earlier61 small-context92TPS remains a different
source/context profile; no controlled regression claim or old-failure relabel.

Next: current92 every-frontier strict small restart campaign, then supported
format/EXIF/swap/auth/controller/text remaining matrix and memory instrumentation.
No full VC09/original G1-G5/Q8/split qualification. Chat OFF; Q8 deferred;
one GPU job on llm-60; Windows steering/private LAN only. Keep goal active.

## 2026-10-17 current: corrected new-image CLI/restart PASS; 8K speed next

Corrected production source d4d2745d/profile92df1837 passes the actual Q4
CLI/HTTP/GPU flow: new same-grid/different-pixel image A/B questions, repeated
cached placements, completed-turn append, original request retries before/after
restart, and cold continuation without embeddings or an encoder. Independent
stdlib artifact audit checks14 full248320-value frontiers, all byte-identical,
finite, error0; one exact full warm/cold controller comparison. Four raw native
references import no checkpoints and execute the same batches/forced tokens.
Actual native terminal work2008/86 reconciles to recorded jobs. Cold request
loads138330668 bytes and computes only23 suffix+63 generated cells, zero prefix
forwards. Output counts73/64/63/111/63, all consumed EOT;512 thinking budget.
Parent128773072 bytes remains unchanged. All eight serving/reference PIDs exit.
Independent audit run and GPU wrapper both0/0. Private archive56596661 bytes,
SHA829aa8fb60744aa7cf0ab037a8bd556cf744ce25f3249ecfad4cba973dfb2ca9,
275 data members receiver-verified; optional707600800B numerical state retired
only afterward. Full vectors/canonical/originals/embeddings remain locally.

Retained failures: missing frozen helper before model startup; actual first
admission duplicate42 system tokens on old profile8e; then harness ask on an
already stopped branch (server correctly400). Phase helper now selects ask for
idle and append-user for stopped;15 focused/116 regression/G051 pass, no skips.
Production fix remains d4; phase fix changes only harness. See
THINKING-NEW-IMAGE-FLOW-Q4-2026-10-17.json for exact scopes and archive paths.
Semantic thought quality is not scored; final OK constrained; full-vector
checks cover image-consumed/prefix/final boundaries, not every generated token.

Separate fast profile61d56af target8K passes71 sampled comparisons, seven
controllers, three cold restores and consumed-four restart, error0. It consumed
8192 text+1073 image=9265 cells, two512 suffixes,128 outputs each. Tiny+medium
check every generated frontier; target samples1/16/64/final. Their combined
363 comparisons/21 controllers do not qualify the new92df source wholesale.
Target vectors now archive-only after verified private backup.8K speed measurement is now RUNNING on profile92df in
vision-final-route-latency-8k-gpu-run-v1 (tmux cow-final-route-latency-8k-v1).
One warm-up plus three runs for each of nine paths, independent raw image/text
references at completion. Poll original processes/receipts, never duplicate.
After that, close
supported format/controller/text matrix. Full VC09/original G1-G5 unqualified.
Chat OFF/Q8 deferred/one GPU job on llm-60/Windows steering/private LAN only.

## 2026-10-17 current: 8K numeric PASS; new-image admission wiring fixed, GPU rerun pending

Fast profile61d56af now passes tiny102 and medium190 every-generated full-vector
comparisons plus target8K71 sampled full vectors:363 exact comparisons/21 full
controllers total, error0. Each size has3 cold prefix restores and a generated-
four restart, all with zero prefix forwards. Target:8192 text+1073 image rows,
two512-token suffixes and128 outputs each. Independent audits/private backups
verified; raw vectors are now archive-only after receiver verification and
local derived cleanup. Model/canonical histories/originals/embeddings remain.
8K numerical success is not an8K speed measurement; that remains outstanding.

Combined candidate8e7fa4f actual new-image CLI run caught a real defect: only
committed retries used the corrected thinking suffix helper; first-time worker
preparation still rendered a standalone message, repeating42 system tokens.
Actual delta372 cells versus expected330; removing exactly those42 leaves the
expected frame. Backend snapshot corruption/numerical failure was not shown.
Source fix makes first preparation and replay call the same checked helper,
with early boundary validation and root rendering preserved. Three new tests
reproduce two mismatches and retry error before the fix, then pass. Serving424,
API/harness115 and G051 pass, no skips. Corrected GPU profile/rerun pending.
See THINKING-IMAGE-PREPARATION-ROUTE-2026-10-17.json. Do not mark old8e passed.

First flow attempt also lacked a frozen helper before model startup; bundlev3
now has an executed exact import-closure preflight. Both failures and original
native counters/records remain. No inference job is live at this checkpoint.
Canonical private branch stays7f7715c8; candidate remains on private
work/vision-combined-thinking-suffix-20261017. Chat OFF/Q8 deferred/Windows
steering/private LAN only. FullVC09/original G1-G5 remain unqualified.

## 2026-10-17 candidate: combined new-image thinking suffix and fast receipts

Private work/vision-combined-thinking-suffix-20261017 merges2653a411 into
7f7715c8 at26aeaaf3. The combined candidate passes421 unique serving methods
(441 raw discovery),101 API regressions,16 actual Q4-tokenizer cases andG051,
zero failures/errors/skips. Counts are separate scopes, not a disjoint sum.
Frozen candidate profile8e7fa4f7a25a97c03adc8b2e28dd8adc203d2a8d7c8b05409a9209fe18660682
has source/build preflight only; combined new-image GPU validation is UNRUN.
Canonical private feat/cow-vision-inputs stays at qualified-speed7f7715c8.
See THINKING-IMAGE-SUFFIX-COMBINED-CPU-2026-10-17.json.

Fast profile61d56af medium campaign attempt1 stopped at free-space preflight,
no native work. After archive+manifest revalidation,244346880B of old medium
.f32 logs were retired locally; original vectors remain in the verified private
20261017-vision-full-frontiers-medium-v1 archive. Canonical histories/originals/
embeddings/manifests remain. Attempt2 is live on frozen runtime, preparation
and first two raw references PASS so far. Inspect exact run receipts before
scheduling anything else: vision-owned-schedule-medium-gpu-run-v2.
Q8 deferred/chat OFF/Windows steering/private LAN only. No fullVC/G pass.

## 2026-10-17 current: Q4 incremental receipt validation restores ~92 streamed TPS

Core source c2af920f/profile61d56afbbb79519633ff937aa335bc81991c6d4de692587d5458ceb71346e341
has bounded real evidence. Tiny177-cell/two32-token suffix/eight-output A/B
campaign passes102 full vectors/seven controllers/every generated frontier,
error0. Three prefix and consumed-four restarts perform zero prefix forwards;
all18 stage Python/native PIDs absent. Current CPU regression101/101 and G051/51
pass, no skips. Full old-profile292-vector tiny/medium evidence remains separate.

The actual CLI 1K-source-code+image context is1393 model cells. Same25-cell
question and186 generated thinking/final/EOT tokens: resident17.0018s ->3.7181s
whole CLI (4.57x), stream11.96 ->92.16TPS. RAM17.3690 ->4.0286s (91.85 streamTPS),
disk17.6224 ->4.2716s (91.92 streamTPS). One warm-up plus three measurements.
Native compute stays~1.406s; CPU validation replay13.6035 ->0.3055s (44.53x,
not overall speedup). Full entry/publication/load/save audits and native hashes
remain. Resident TTFT~222ms unchanged; last token to durable~1.38s remains.
These are small-context Q4 results, not Q8/long-context claims.

All36 CLI measurements completed;24 paired baseline cases have identical
schedules/tokens/full vectors. Independent checkpoint-free image/text prefix
and final references match error0. Original whole timing runner remains FAIL:
it sent text through image-only ingest, then cleanup masked that rejection
with BrokenPipeError. Harness90560f0c fixes routing/cleanup (nine focused tests).
Only the missing text-reference stage was rerun and passed. The combined audit
explicitly records this recovery; corrected whole runner has not rerun.
See VISION-OWNED-SCHEDULE-SPEED-2026-10-17.json/.md and TINY evidence.

Private archive20261017-vision-owned-schedule-latency-v2/evidence.tar.gz:
104272700B,SHAb6a8e29cb4518baf6f0945700ccad0d5953c734eedd01cb4ee57eeb59ea424e0;
all683 data files receiver-verified. Optional614345360B state retired afterward;
canonical/originals/embeddings/vectors retained. Tiny archive183835277B,
SHA98f910f7938ae090bc225ac602eef2eb2d084ed24865a4bd105023694731dce0.
No inference job remains. Chat OFF/Q8 deferred/private LAN only/Windows steering.

Next unexecuted work: current-profile medium and8K every-frontier/restart and
longer-context speed checks; corrected complete timing-runner rerun; thinking
new-image suffix2653a411 separate CPU-only integration/GPU qualification;
remaining format/EXIF/repeat/swap/auth matrix. Original G1-G5 and completeVC09
remain unqualified. Free host disk~2.4GiB: recheck before allocating more.
Older sections below are historical.

## 2026-10-17 current: owned incremental schedule validation under GPU test

The first CLI timing campaign is PARTIAL/FAIL due to a harness text-root
encoder-receipt assumption, not a demonstrated restore failure. Its 24 completed
measurements include cold encoding, embedding prefill, resident, ordinary CLI,
RAM and disk paths. Image requests produce the same 186 tokens; independent
checkpoint-free raw references match full prefix/final logits exactly (error0).
Median resident whole CLI latency17.001846s; stream about12TPS. RAM17.369045s,
disk17.622404s. Native decode computation about1.406s; per-token full schedule
revalidation repeats historical work. Isolated three-repeat CPU comparison
reduces validation median13.603537s to0.305482s (44.53x/97.75%), including full
entry and publication audits. This is not a GPU throughput claim.

Source c2af920f on private work/vision-owned-schedule-20261017 adds a private,
thread-owned incremental receipt cursor. It retains canonical history/hashes,
checks each exact extension, detaches receipt aliases, rejects foreign threads,
and runs unchanged full validation before capture/publication.13 new tests;
66 focused integration/regression tests and G0 51 PASS, no skips. Real tiny GPU
campaign is live under new source-bound profile61d56afbbb79519633ff937aa335bc81991c6d4de692587d5458ceb71346e341;
inspect external vision-owned-schedule-tiny-gpu-run-v1 before scheduling more.
No performance result for this profile yet. Previous profile0c0bc546 has292
full every-generated small-case vector comparisons/14 controllers exact0.

Timing harness counter fix fb457d9f is CPU-only, queued for rerun after tiny
correctness. Thinking new-image suffix fix2653a411 remains a separate private
CPU-only branch (421 serving tests/16 real tokenizer cases/G0 51 PASS), not yet
integrated or GPU qualified. Prior timing evidence archived privately at
/srv/data/git/private_context_cow.evidence/20261017-vision-latency-partial-v2/
evidence.tar.gz (87684597B,SHA307e6dbbb33210469220ee7a0bfa37a3ac7cd2e9d7f5ea01034476f81de06638).
Optional .state test payloads retired only after receiver verification;
canonical/originals/embeddings/frontiers retained. Windows steering only,
private LAN box-git only, llm-60 GPU0, Q8 deferred, chat OFF. Original G1-G5
and complete VC09 remain unqualified. Older sections below are historical.

## 2026-10-17 latest ? VC09 medium numerical/restart PASS

Current unchanged profile:1,024 text/control+1,073 image rows=2,097 cells, A/B64-token suffixes,16 outputs each. Four independent raw fresh references,3 cold prefix restarts and generated-four restart pass;49 exact full248,320-float comparisons/7 controllers/error0. Prefix restore work0; actual native totals reconcile.18 stage Python/native PIDs absent. Tiny+medium totals98 sampled vector/14 controller comparisons, not full qualification. See VISION-VC09-MEDIUM-2026-10-17.json/.md.

Private verified archive136,112,976B/SHAe0d3d414b41035a8ccce93afcdbe7e60012a3d04404c153b794310db2128ae40; optional numerical payloads retired after backup, canonical/originals/full vectors retained. Next numeric run is target8,192 text/control+1,073 image rows/two512/up-to128 on frozen harness7c9f927a/profile2e5e0a02. Inspect tmux cow-vision-vc09-target-v1 and external vision-vc09-target-gpu-run-v1 before any restart; do not duplicate a live job.

Serving investigation found the documented thinking-profile new-question guard: standalone rendering injects a reasoning-system message; simply appending that frame repeats system context. CPU anchor-differential probe isolates the new user+assistant frame and preserves literal control-looking data, but it is not implemented/qualified. Fix and test before end-to-end new-question serving timings. Raw API numerical suffix tests do not prove that CLI flow. Live encoder/timing/current text/supported matrix and original G1-G5 remain open. Q8 deferred/chat OFF/private LAN only; Windows steering only. Older sections are historical.

## 2026-10-17 latest ? VC09 tiny current-profile numerical/restart PASS

128 text/control+49 image rows=177 cells, A/B32-token suffixes,8 outputs each. Four independent checkpoint-free fresh references,3 process-separated prefix restores and generated-four restore pass;49 full248,320-float comparisons/error0 and7 complete controller matches. Each restore has0 prefix forwards; native work totals independently reconcile. Prefix byte audits/saved hashes unchanged;18 producer/reference/restore Python/native PIDs absent. Current profile unchanged, no production edits.13 focused CPU/G0 51 pass. See VISION-VC09-TINY-2026-10-17.json/.md.

Receiver-verified private archive126,751,303B/SHA0b6c2d7db33c57083bb90d94488773651737b4b7615fb77b62b22a53c219b14e. Optional numerical test payloads retired after backup; full vectors/canonical/originals retained. Numerical audit is sampled, not every token or performance. Retained real encoder bytes supplied; live encoder paths remain separate.

Next is the same frozen runner on medium1,024 text/control+1,073 image rows, A/B64-token suffixes/up-to16 outputs, followed by target8,192 text/control+1,073 image rows/A-B512/up-to128. Then VC09 timing/current-text/supported matrix. Original G1-G5 remain unqualified. Q8 deferred/chat OFF/private LAN only. Linux checkout /home/dflanag3/src/context-cow-vision-active-20261017, work/vision-vc09-qualification-20261017. Inspect tmux cow-vision-vc09-medium-v1 and external vision-vc09-medium-gpu-run-v1 receipts for the next attempt; do not duplicate a live job. Older sections are historical.

## 2026-10-17 latest ? deeper consumed-boundary disconnect PASS

Actual Q4 disconnect after360-cell image prefill and after4 consumed outputs cancels/non-durable with unchanged branches/parent bytes/controller and released transient owners. After captured-state writer handoff, disconnect instead allows durable publication once; original journal replay returns identical saved answer/receipt without native work. Recovery controls/reconciled answer match uninterrupted seed11 reference:36 tokens/full controller/248,320 final logits exact,error0.44 related CPU including6 harness tests and G0 51 pass; independent audit PASS. Server/native0/absent. No production/native changes. First failed cross-dataclass harness assertion is retained, not a verified backend branch-move defect.

Evidence VISION-DEEP-CANCEL-2026-10-17.json/.md. Private receiver-verified archive34,859,022B/SHA5691561faeb4d3d05002f82d3a165cc143e23c8935be1b3f455ea55f59b2676a. Optional numerical payloads retired after verified backup; canonical/originals/full vectors retained. Prior completed pool/ENOMEM/crash/ENOSPC/corruption/cancel results remain below. These bounded fault subcases do not imply complete supported-matrix qualification.

Next primary work: VC09 larger Q4/restart/performance, starting with inspection/reuse of actual native fresh-reference and process-separated restart runners. Preserve matching-profile/operator/batch boundaries, 8K text+image counts separately, two512-token suffixes/up-to128 outputs, three restores, sampled prefix/suffix/generated1/16/64/final frontiers and warm-up+three timing repetitions. Do not claim historical text TPS as current image performance. Extended physical-host-pressure/new-user suffix/controller/cancellation-site matrix and original G1-G5 remain open. Linux checkout /home/dflanag3/src/context-cow-vision-active-20261017, work/vision-deep-cancel-20261017; no GPU job remains. Chat OFF/Q8 deferred/private LAN only. Older next-step paragraphs are historical.

## 2026-10-17 latest ? bounded encoder-loader host ENOMEM PASS

Actual child-only128MiB RLIMIT_AS produces a traced91,929,640B mmap ENOMEM loading libcuda.so.1, after successful exec of the pinned encoder. Ordinary UID1000, child127/CLI2; failed/non-durable/no new branch,0 model work and unchanged old prefix. Staging/pins/reservations clear. With the limit removed, new-operation image preparation encodes once/saves360 cells. Same Q4 worker continues retained366-cell image prefix with0 prefix replay, identical36 tokens/full controller/all248,320 final logits(error0).51 related CPU including6 new harness methods/G0 51 pass; independent audit PASS. No production/native changes.

Evidence: VISION-HOST-ENOMEM-2026-10-17.json/.md. Receiver-verified private archive33,361,373B/SHA b5720c6661876b6ecf4a108570efe333cb682465af0c89ea40f6e112897696c3. Optional test numerical payloads retired only after verified backup; canonical/originals/full vectors retained. Encoder/tracer/model/server all absent. This tests loader virtual-address allocation failure, not physical host RAM exhaustion or later encode-time/serializer allocation failure.

Next: deeper cancellation boundaries, broader allocation/pressure scope and VC09 larger Q4/restart/performance. Combined-pool LRU/idle pressure is already passed below. Original G1-G5 unqualified, Q8 deferred/chat OFF/private LAN only. Linux checkout /home/dflanag3/src/context-cow-vision-active-20261017, task work/vision-host-enomem-20261017. No inference job remains. Older sections are historical.

## 2026-10-17 latest ? combined image-pool pressure PASS

Actual Q4 capacity LRU and real-clock idle expiry passed and an independent terminal audit passed. Nine distinct roots,1GiB shared pools; newest identical prefix uses0 forward tokens. Two active image pins preserve exact bytes across4.28s of real sweeps at2s TTL. After release/expiry and confirmed process exit, each reconstruction reencodes once, pays366 prefix+36 output forwards, reports replay and matches the uninterrupted reference's tokens/full controller/all248,320 final logits exactly(error0). Six server/native pairs exit0/absent. Final related172 unique CPU methods and G0 51 pass. No production/native/tolerance/registered-test changes.

Evidence: VISION-POOL-PRESSURE-2026-10-17.json/.md; raw on llm-60 under /home/dflanag3/spatial-artifacts/cow-vision-20261016-v1/vision-pool-pressure-cli-gpu-v2. Receiver-verified private archive48,152,902B/SHA92d7be760e4cddf8d0f35afefef5f0f288eeb011cb66ce0c95360abf4863a606. Optional test numerical payloads retired after verified backup; canonical/originals/full vectors retained. Initial harness encoder-count assumption failure preserved separately. Native cache is separately bounded16GiB; process exit, not shared TTL alone, proves final native release.

Next: bounded host-allocation/deeper-cancellation VC08 coverage, then VC09 Q4 progressive target/restart/performance. VC09 is not passed; original G1-G5 remain unqualified. Q8 deferred/chat OFF/private LAN only. Active Linux checkout /home/dflanag3/src/context-cow-vision-active-20261017, task branch work/vision-pool-pressure-20261017. No inference job remains. Older sections below are historical and may list now-completed next steps.

2026-10-17 latest VC08: real Q4 checkpoint-volume ENOSPC PASS, first GPU
attempt. Private512MiB ext4 at Store/checkpoints only; canonical history/evidence
outside. Actual stage4,194,304 logical/4,198,400 allocated bytes hits errno28;
129,608,784B target payload/manifest remain unpublished, stage removed, old
branch/controller/parent bytes unchanged, CLI error with no durable ACK.
Original-operation retry saves identical prepared payload, moves once; duplicate
retries/replay issue0 native calls. Complete controller/tokens and248,320 logits
match pre-save frontier exactly, error0. Retained-root control has same36 tokens
and full numerical payload hash, prefix0. Native totals366 prefix+36+36=438.
Server/native0/absent; private mount unmounted/loop detached; wrapper exits0.
64 focused unique CPU (5 new harness)/G0 51 pass. No production code changes.
Private archive29,739,565B/217 members SHA
6b350c2cae663cc383695b0edb062161e4b74417c70ef1a570a538b52942608f verified;
optional detached loop retired, physical free delta516,960,256B. Canonical data,
originals/embeddings, full vectors, exact source and raw logs retained. Fresh
fixture required to rerun; optional numerical payloads deliberately evicted.
See VISION-CHECKPOINT-ENOSPC-2026-10-17.json/.md and VC qualification ledger.
Current branch work/vision-checkpoint-enospc-20261017; runtime/core/profile stay
cow-reference-stage-green-source-v1/aa17edfe/2e5e0a02; harness55fd158a.
No GPU job remains. Next: inspect ContextCoordinator idle-expiry/lease APIs and
CLI pool limit/TTL configuration, then actual image shared RAM/disk pressure
plus active-lease expiry/regeneration; keep test-only capacity limits distinct
from full inference resources. Bounded host allocation/deeper cancellation remain.
Then VC09 Q4 8K+images/two512 questions/up-to128 outputs/three restarts and
cold/embed/resident/disk measurements. Full VC08/09/G1-G5 not qualified. Chat
OFF, Q8 deferred, Windows steers/Linux works, private LAN only. Older next-
checkpoint-ENOSPC/RUNNING entries below are historical.

2026-10-17 latest VC08: actual Q4 image CUDA OOM recovery PASS. Helper held
14,667,481,088B/6,994 allocations; SUT cuMemCreate error2, forward0, no ACK/move.
Helper released/exited0. Same HTTP process retired poisoned native child (-9),
then replaced it and continued; separate restart also passes. Both36-output
continuations match full canonical controllers/tokens and248,320 logits exactly,
error0, saved-prefix prefill0. P366 cells/rotary86 ->402/122; prefix full-frontier
hash matches native before/after setup. All8 audited PIDs absent, reservations/
pins0, wrapper receipts0.51 focused unique CPU/G0 51 pass. No production code
change. See VISION-CUDA-OOM-RECOVERY-2026-10-17.json/.md for exact scope.
Fixture explicitly captures+hot-restores an immutable native image to create
separate page tables; counters+1/+1/forward0, frontier unchanged, page owners2.
Freeze alone aliases a table and owners1 does NOT prove no sharing. Earlier
GPUv1/v2 precondition failures and corrected interpretation remain archived.
Private verified backup56,079,094B/544 members SHA
bfd292d534cbffec906126c799cca1a8d481f25aaa88429a6e32ce2eda3ce830.
Optional KV retirement freed904,462,336 physical bytes; canonical data/images/
full output vectors/source/logs retained. Core/profile/runtime remain aa17edfe/
2e5e0a02/cow-reference-stage-green-source-v1; harness c6ffaec2 source-v3.
Current branch work/vision-cuda-allocation-recovery-20261017. No GPU job remains
queued or running. Next: combined image RAM/disk/idle pressure and checkpoint-
volume ENOSPC (existing full-filesystem image test filled canonical references,
not checkpoint volume). Bounded host allocation failures/deeper cancel remain.
Then VC09 progressive Q4 target8K+images/two512 questions/up-to128 outputs,
three restarts and cold/embed/resident/disk measurements. VC00?09/G1?G5 remain
unqualified as a whole. Chat OFF, Q8 deferred, Windows steering/Linux work,
private LAN Git only. Previous RUNNING/next-OOM notes below are historical.

2026-10-17 latest VC08: reference-stage cleanup is real-GPU green,11/11
crash/restart points PASS, all checkpoint/reference stages empty. Zero logit
error over248,320 values per case; exact tokens/controllers, prefix work0;
precommit redo36 outputs, both postcommit recoveries forward0. All23 owned
server/native pairs absent, both launcher exits0. Core aa17edfe, frozen runtime
cow-reference-stage-green-source-v1, fresh profile2e5e0a02. All processes are
terminal; no background GPU test or automatic next job remains. CPU4 focused,
271 affected unique,38 serving,3 harness,18 normalization/rendering and G0 51
pass in overlapping suites. Independent all8 PNG/all8 JPEG pixel orientations
pass; no production normalization change. Raw private backup240,672,691B,
1,735members SHA cfe4f9f38ad2e02db88b4e9af46de4caa386dd4b2f9c740c8c0c3242c0144c64
verified. Optional state retirement freed1,554,391,040 physical bytes; full vectors,
canonical records/images/source/logs retained. See REFERENCE-STAGE-RECOVERY-GPU-
2026-10-17.json/.md and VC-CURRENT-QUALIFICATION-LEDGER-2026-10-17.json.
Current branch work/vision-reference-stage-cleanup-20261017. Previous RUNNING
notes are historical snapshots. Next: mixed-image pool pressure/allocator tests;
review/adapt the existing token-only CUDA OOM runner instead of flattening image
history. Then VC09 Q4 about8K text+images, two512 questions/up-to128 outputs,
three restarts and cold/embed/resident/disk timing. Full VC08/09/G1-G5 remain
unqualified; no power-loss claim. Q8 deferred, chat OFF, Linux/private LAN only.
Private feature ref feat/cow-vision-inputs is to be advanced only after explicit
review and verified ordinary fast-forward; receipt records the actual result.

2026-10-17 current: reference-stage cleanup aa17edfe is CPU-green
(4 focused,271 affected unique,38 serving,3 harness,G0 51). Distinguishing
REDs retained:2 actual-store failures and11 negative harness subtest failures.
A fresh source-bound Q4 profile2e5e0a02 reruns all11 real GPU crash points with
an added empty-reference-stage assertion. At this checkpoint 5/11 PASS,
no failures; still RUNNING in tmux vc08-vision-publication-crash-v4 (pane176738).
See REFERENCE-STAGE-CLEANUP-LIVE-2026-10-17.json for exact paths. Prior terminal
11/11 profilecb244ccd result remains separate and privately backed up.
18 CPU normalization/rendering tests pass, including independent exact pixels
for all8 PNG +8 JPEG EXIF orientations; no product change or GPU claim.
VC-CURRENT-QUALIFICATION-LEDGER-2026-10-17.json maps all10 VC phases to evidence
and outstanding work without certification percentages. Next: finish existing
GPU campaign, verify/archive, then combined pool pressure/allocation and target
VC09 Q4 8K+images/two512 questions/restarts/performance. Q8 deferred, chat OFF,
Windows steering only; private LAN Git only. No complete VC08/09/G1-G5 claim.
Current branch work/vision-reference-stage-cleanup-20261017; canonical feature
ref remains prior stable ba8d6936 while the new-profile campaign is reviewed.

2026-10-17 VC08 bounded image publication process-crash campaign PASS:11/11,
max saved/restored full-frontier error0, tokens/controllers exact. Nine precommit
recoveries redo36 unacknowledged outputs; both postcommit recoveries forward0;
all saved-prefix prefill0. Real SIGKILL/reap for11 owned server/native pairs,
12 graceful producer/recovery shutdowns; all absent.263 affected CPU/38 serving/
3 harness/G0 51 pass. Core062a2512 fixes abandoned checkpoint stages at startup;
prior RED and GPU failures retained. One small reference-stage cleanup remains.
Private archive174,821,567B/1,024 members SHA d1e161c0196247f79e92687bb32feb1d907815cdf99cb36d0503ca57a9b2f377 verified; optional derived state retired,
physical free delta2,006,351,872B. See VISION-PUBLICATION-CRASH-2026-10-17.json/.md.
Current source branch work/vision-publication-crash-20261017. Previous RUNNING
snapshots below are historical. Next: reference-stage cleanup under transaction
lock with killed/live writer regressions, then remaining VC08 pressure/allocation
and VC09 progressive Q4 matrix. Not complete VC08/09/G1-G5; not power-loss.
Chat OFF; Q8 deferred; Linux/private LAN only.

2026-10-17 VC08 crash campaign RUNNING, profilecb244ccd on llm-60.
Private core commits ee0cd35a/062a2512 fix abandoned checkpoint-stage ownership
and recovery at startup. Actual dead-writer RED and GPU startup-cleanup failure
retained; final263 affected CPU,38 serving,3 new harness and G0 51 pass.
First two real-Q4 points PASS: payload_during_write recovers old head/reclaims
stage and redoes36 unacknowledged outputs; branch_committed_before_ack recovers
committed output with zero inference/no extra move. Both saved frontiers error0.
Remaining9 of11 points are still running in tmux vc08-vision-publication-crash-v3.
Read VISION-PUBLICATION-CRASH-LIVE-2026-10-17.json for exact paths/live handle.
Do not restart a duplicate or claim whole-campaign/VC08/G1-G5 PASS. Feature ref
feat/cow-vision-inputs remains at prior stable ba8d6936 until this review completes.
Chat OFF, Q8 deferred, Linux/private LAN only; no power-loss test is claimed.

2026-10-17 VC08 artifact guards/reconstruction: all5 actual Q4 cases PASS.
Corrupt embedding, valid-checksum wrong position digest, wrong rotary cursor and
declared post-GPU-encoder finite-float mismatch reject with exact integrity guards,
zero main-model forward work and unchanged source/controller/head. Normal all-
derived-evicted control re-encodes once, explicitly pays366 prefix cells +36 output,
reproduces saved prefix hash/tokens, and final248,320-logit vector matches exactly
(max error0) under matching arrangement. No separate full-history oracle claim.
Final30 CPU/G0 51 pass; sourcev1 reporting correction and REDs retained. All6
server/native pairs0/absent. Runtime/profile unchanged; no production/native edit.
Private backup1,652 members/42,805,278B SHA
8dfed9382bf86c495aabea432b48a5e61517dc3ecf41b0442884a82da604b5e0 verified.
See VISION-RECONSTRUCTION-GUARDS-2026-10-17.json/.md. VC08 still needs crashes,
allocation/pressure/deeper cancellation; VC09 Q4 8K/restart/performance and original
G1-G5 remain unqualified. Chat OFF, Q8 deferred, Linux/private LAN only.

2026-10-17 VC08 canonical-full-filesystem image subcase PASS on actual Q4.
Real errno28 at the exact branch-ref writer preserved old head/controller/payload
and prepared129,608,784B checkpoint. Original-operation publication retry moved
once; repeated retries and fresh-CLI saved-answer replay did no native work.
Retained image root still answers OK. Six new/42 related tests and G0 51 pass;
three harness failures retained and corrected. No production/native changes.
Final29.346s incl20.366s startup, both thoughts natural33/512. Server/native0/absent,
private ext4 mounts/loop removed. Private backup1,369 files/18,524,350B SHA
2ae5d3c99b493c67deac18ca5856eda7b3cf58e7a3515c65cb654146e0f3bf9b verified.
See VISION-CANONICAL-ENOSPC-2026-10-17.json/.md. Numerical oracle NOT_RUN;
not crash/OOM/checkpoint-volume-full, VC08/09 or G1-G5 qualification. Next:
corrupt position/payload and regeneration mismatch, publication crashes/pressure,
then Q4 8K matrix. Chat OFF, Q8 deferred, Linux/private LAN only.

2026-10-17 VC08 root cancellation: initial context/prepare failed to carry
HTTP disconnect to the worker; post-prefill root publication also missed it.
Three distinguishing RED failures fixed. Final150 unique related methods,
BW357 and G0 51 pass; duplicate discovery executions disclosed in the report.
Actual Q4 CLI termination on both root routes cancels GPU-allocated encoders,
with zero model forward/prefill work, no new branches, unchanged retained root
bytes/controller and zero reservations. Retained-root thinking continuation
passes (natural33, final OK, forward36/prefill0). All owned processes absent.
New profile1fcece65 / cow-root-cancel-green-source-v1 / fresh store. Private
203-member3,810,840B backup SHA
306e9a714df2b2bee3262e3580a231052ed60781bbd8bda818ebbed52cfbbcc7 verified.
See VISION-ROOT-CANCELLATION-2026-10-17.json/.md. Focused partial VC-022/024, not
complete VC08/09 or G1-G5. Full filesystem/OOM/publication crashes, regeneration
mismatch and VC09 Q4 target8K/restart/performance remain next. Chat OFF, Q8
deferred, Linux/private LAN only. No new model failure class for LoRA here.

2026-10-17 VC08 encoder lifecycle: leader-only cleanup leaked a real fixture
helper on timeout/cancel/normal completion (3 RED failures). Group cleanup fix
passes8 focused/72 related/G0 51; actual GPU encoder payload is byte-identical
(3,072,020B), and actual startup cancellation after14MiB allocation leaves no
native PID/staging/reservations. Fresh-profile H05 CLI/HTTP/GPU passes all three
stages with identical prior token IDs. New profile871115bf, fresh store/source
cow-encoder-group-green-source-v1; old profiles must not be relabelled.
Private receiver-verified backup10,775,949B/245members SHA
d388c63ed447537ebc7451d836d12eb093a858086082c750a75855008a1313f1.
See ENCODER-GROUP-CLEANUP-2026-10-17.json/.md for exact scope/limitations.
This is focused VC08 progress, not full VC/G qualification. Next: integrated
image publication/cancellation/reconstruction faults and capacity pressure, then
VC09 declared Q4 8K/restart/performance matrix. Q8 deferred, chat OFF.
Active COW checkout stays on llm-60; Windows steers only, private LAN Git only.

2026-10-17: BranchWrite H04/H05 actual Q4 repair loops PASS. H04 exact color-only
edit; H05 image-only vertical observation, exact column-to-row edit, fresh render
and correct horizontal observation. Protected DOM/pixel checks pass, original
fixtures unchanged. All five thoughts naturally close within512; final actions
are bound to durable receipts. BW357/357 and G0 51/51 pass, setup failures retained.
Unchanged COW1e02cb09/runtime/profile36652139; numerical oracle NOT_RUN, maxerror
unmeasured. Receiver-verified private backup13,507,212B/574members, SHA
4745cc440aa871769c3735c08372985d9dfc809681952dd4e30b0ae5d42369fe.
See BRANCHWRITE-H04-H05-Q4-2026-10-17.json. No full VC/G certification; VC08
capacity/fault integration and VC09 8K/restart/performance remain next. H06+
not run. Chat OFF, Q8 deferred, private LAN only; Windows steering only.

# Context COW current status

2026-10-17 newest: server-derived thinking/final view is implemented and
passes5 focused/102 related CPU checks, G0 51 and real Q4 CLI/HTTP/GPU. At512,
short greedy thought naturally closes at358 and final LEFT passes. Partial
response final_text=null, complete response final_text=LEFT, both derived from
canonical consumed tokens and bound to receipt snapshot. Literal </think> text
in thought/final is not parsed as a boundary; the actual registered token is.
No native/model/matcher/sampler or snapshot format changes. Original RED and
fixture-tokenization failure retained. No full-vector oracle, Q8, thinking
restart/fault campaign, H04/H05 or full VC/G qualification. All owned inference
processes exited0 and are absent. Chat OFF. Exact measurements/source/private
backup: THINKING-FINAL-VIEW-Q4-2026-10-17.json.

All active work now on llm-60, /home/dflanag3/src/context-cow-vision-active-20261017.
Windows is steering/transport only; no new local build/evidence/archive writes.
New task runs start512; increase only if budget exhausted AND task failed.
H04 color edit and H05 image-driven repair remain next, using this final view.


2026-10-17 latest: selective natural-end thinking Q4 PASS for the previously
failing short greedy image question.256 budget returns LEFT but hits its limit;
512 naturally closes after358 thinking tokens and returns LEFT. Original128
NOT_VISIBLE failure remains. Stop after natural closure regardless of quality;
no1024+ or already-passing expanded/sampled repetitions. CPU13 focused/74 affected,
G0 51/51 pass with zero green failures/errors/skips. Initial RED import and G0
report-write permission failure are retained; corrected launcher uses --no-write.
Only diagnostic runner/test changed. Native/model/controller/matcher unchanged.
No fresh full-logit oracle, Q8 or complete VC/G qualification. Both owned Python
and native processes exited0 and are absent; chat OFF. Exact profile/source/
measurements/private archive: THINKING-NATURAL-END-Q4-2026-10-17.json.

BranchWrite H03 is now bounded PASS with an explicit observer retry: real
create/read and protected capture pass; first image-only observer count1/none
quality FAIL retained, independent category-example retry single PASS on same
PNG/schema/model. Full349/focused38 pass. Private BW commit
3bfcca9f3caae982d241915d751762f948a729e4; raw archive20261017-branchwrite-h03-v1.
H04/H05 remain next. LoRA candidate families and generator briefs now persist
both original failures and successful mitigations; no training/export occurred.

2026-10-17 newest: bounded thinking controller + real Q4 CLI/HTTP/GPU PASS for
registry budgets0/128. Greedy and Min-P fork/resume work from four-token thought
tips. Expanded LEFT after72/88 thinking tokens; short greedy NOT_VISIBLE after128
(quality FAIL), Min-P LEFT after128 (one quality PASS). Both legal wrong choices
remain available. CPU affected69/69, G0 51/51; no skips. Verified dedicated
type4 closing marker, UTF-8 boundaries and canonical replay. No native change.
General budget CLI option, automatic state scheduling, advanced sampler GPU
matrix, thinking restart/faults, Q8 and full VC/G remain outstanding. Numerical
max error unmeasured; no fresh-vector oracle/performance qualification here.
THINKING-CLI-Q4-2026-10-17.json and docs/BOUNDED-THINKING.md give exact scope.

2026-10-17 current: bounded VC06 image lost-reply mechanics PASS on actual Q4 CLI/
HTTP/GPU, both prompts. Expanded quality PASS (LEFT), short quality FAIL
(NOT_VISIBLE), accepted/documented by owner; both retained. New-client-process
reconciliation has zero additional native work, unchanged checkpoint bytes and
one dispatch per original operation. Machine errors no longer infer rejection
from CLI exit2; malformed/legacy failures stay uncertain. Leading-dash API key
launcher fixed/tested. BW338, COW CLI51, launcher/grammar7, G0 51 pass; no skips.
No full-logit oracle or measured RAM/VRAM peaks; numerical max error unmeasured.
Private archive20261017-branchwrite-image-ack-v1/evidence.tar.gz,15387229B,
SHA238ad21598a8b786da8777e1a17d153c660f1b285ab9bc4c21b3478113969479 verified.
Thinking remains DISABLED/unimplemented; actual controller/CLI is next priority.
Q8 exact-pair test deferred to later end-to-end. Broader restart/fault/VC/G
qualification remains open. CURRENT-HANDOFF.md has exact paths and limits.

2026-10-17 latest: structured-text CLI misbinding corrected with --messages-file;
plain --file unchanged. Affected32/32, G0 51/51. GOLDEN PATH helper now uses
ordinary COW branches with evidence-bound host observations and derived summaries.
Actual Q4 CLI produced two versions and an independent worker from the older tip;
canonical prefix/work counters and unchanged old tips pass. BW333/333, focused9/9,
no skips. Whole-call times0.806/3.134/5.461/1.329s; native forward work123/359/493/40,
each exactly its added canonical cells. Zero saved-prefix replay/file-load bytes.
Numerical max error unmeasured, no restart/vector/long-context qualification here.
Private receiver-verified archive20261017-branchwrite-golden-v1/evidence.tar.gz,
5229714B,SHA926a893264eef4a4cf20aaec24ad1673f32ca6cdc0d4281312fa6285fd406b91.
Failures retained, all owned processes exited0/absent. Thinking budgets remain
unimplemented; automatic collection/adoption and full VC/G qualification remain.
See CURRENT-HANDOFF.md for exact source/profile paths and next task.

2026-10-17 H02 bounded image-only CLI delivery/interpretation PASS: three actual
screenshots, three correct first answers, 300 GPU embedding rows each. Final
BranchWrite323/323, COW affected29/29, G0 51/51; zero skips. Uploaded image-ID
CLI parts preserve input order and namespace grants without another upload.
Initial failed setup, reused journal and incorrect harness span access remain
recorded. Full-logit oracle NOT RUN; numerical maximum error unmeasured.
Private receiver-verified archive20261017-branchwrite-h02-v1/evidence.tar.gz:
14188881B,SHA118382c1f5006ab4a48c78a3d0e56f66a38754d3e9e581a9fab907665fd7f71e.
See CURRENT-HANDOFF.md for paths and next tasks. Structured CLI load is an
independent known bug; thinking budgets/GOLDEN PATH are requested, not delivered.
H02 does not establish full VC00-VC09 or cumulative G1-G5 qualification.

2026-10-17 BranchWrite integration: actual JSON-output H00 and actual browser
CLI H01 PASS in their bounded scopes. H00 generated one JSON create_file action,
used real grant-checked create/read, and passed unchanged protected checking;
43 consumed tokens,13 exact file bytes, no repair. H01 rendered unedited supplied
source into a real640x480 screenshot; source/served/image hashes and protected
pixel oracle pass. No model inference occurred for H01. H02 image delivery and
interpretation remain UNRUN. Browser admits trusted self-contained fixtures;
arbitrary candidate HTML OS isolation, assets/interactions remain unqualified.

Owner explicitly retired blanket JSON bans because JSON is now supported.
Combined BranchWrite suite316/316 and focused77/77 pass, zero failures/errors/
skips. Former two inherited failures are retained historically and superseded
only for this authorized policy change. Existing pickle rejection remains;
no numerical/schema/grant/protected assertions changed. Source7e105fe6837d983433fc8c237e4a9b4c99f24dcf
is integrated/pushed only to private BranchWrite box-git. COW source/runtime
51907a39 unchanged. Exact receipts, screenshot and fingerprints live in
BranchWrite validation/H00_JSON_Q4_2026-10-17.md and H01_CAPTURE_2026-10-17.md.
Raw private backups 20261017-branchwrite-h00-json-v1 and20261017-branchwrite-h01-v1
are independently size/hash verified. No public push or current GPU job;
chat remains off. VC00-VC09/original G1-G5 remain unqualified overall.

2026-10-17 JSON Schema beside GBNF: BOUNDED_JSON_SCHEMA_CLI_RESTART_PASS.
The same canonical grammar/controller path now accepts host-owned inline schemas;
no prompt-only fallback. Required fields, tool enums, argument types, bounds and
extra-field rejection pass. Unsupported keywords/non-local refs fail closed.
Affected CPU122/122 and G0 51/51 pass. Real Q4 CLI resumed four consumed tokens
after both processes exited:40 remaining tokens/bytes match the same-boundary
uninterrupted reference;119,422,656 native bytes loaded;40 new forward tokens,
zero saved-prefix recomputation. Listed continuation fields match; branch stream
identities stay distinct. This is not a full-logit oracle or full sampler matrix.
All eight196-text-token timing outputs are identical. Median whole-call TPS:
JSON29.649,GBNF29.615; no meaningful loss and the8% threshold was not exceeded.
Native model-compute-only medians132.84 consumed tokens/s for both are separate
from whole-call throughput. Actual-tokenizer engine/session construction is
reported separately. A loss-of-schema mutant triggers13 failed assertions across
three methods. The first GPU audit failed on a legacy lineage reader; its fix
uses canonical input spans and rejects image rows as output IDs. Failure retained.
See JSON-SCHEMA-2026-10-17.json, JSON-SCHEMA-BACKUP-2026-10-17.json and
docs/context-cow/JSON-SCHEMA.md. Both services/native workers exited0 and are absent.

BranchWrite H00 is also bounded real-Q4 PASS on private branch
work/basic-loop-h00-20261017 at cdd73cffd5b363f941e6fcb41b83c43ffb2d76e5.
One proposal, no repair: exact13-byte Hello, loop.+LF created and actually read
using separate host grants; independent protected checker passes. Focused60 pass.
Full BW300:298 pass/two inherited blanket JSON-policy failures; unchanged base282
has the same two failures. Rerun against JSON-enabled COW gives the same298/300.
No tests were weakened to mask those failures. H01 browser and H02 image delivery
remain unrun. Playwright is in the isolated client venv; inference env unchanged.
H00 code/evidence is verified on private box-git; no GitHub publication.
VC00-VC09 and original G1-G5 remain unqualified. Chat server stays OFF.

2026-10-17 integration-first checkpoint: current RNG campaigns COMPLETE.
All four real Q4/FP16 KV CLI campaigns pass: DRY+Typical, DRY+DynaTemp, both
filters together, and the combined1K-text case. Totals:88 CLI commands,234 exact
full-vector comparisons,36 exact controllers,770 independent reference choices;
matching-arrangement maximum error0. An additional controlled GPU probe passes
36 selections and8 vector/read-only comparisons, bringing the vector total242.
Native mixed V4 calls total495. Tiny prefixes are24 text/control tokens+49 image
rows; medium is1028+49=1077 cells. These are durable request-frontier audits,
not every streamed frontier, speed measurements or image-answer-quality tests.
CPU14 focused,1030 broad executions/1002 unique,G0 51/51 remain green.

Raw source/log/vector/checkpoint archive is verified on private box-git:
/srv/data/git/private_context_cow.evidence/20261017-cow-vision-dry-entropy-v1/.
It contains2784 inventoried members,4930524849 bytes,SHA256
88558870ed7ac7c0f1a6b7d36346a60e9210b2c034187a56dfb185ab4064e626.
See VISION-DRY-ENTROPY-2026-10-17.json and its BACKUP receipt. Initial failures
and their fixes remain recorded. All sampler campaign processes exited; chat OFF.

Owner reprioritized integration before additional feature expansion. The current
failing DRY/XTC native fixture is fixed and isolated on private
work/vision-dry-xtc-native-20261017 in context-cow-vision-dry-xtc-native.
Six actual C++ handler CPU cases,1036 broad executions andG0 51 pass; a deliberate
missing-image-barriers mutant is detected by3 subtest failures. This does not
qualify a full engine build, image API admission or GPU DRY/XTC integration.
Main admission still rejects it. Individual DRY/XTC and their ordinary text-only
combination exist. David does not currently need the image-aware combination;
the guide explains its exploratory uses and invites a future focused PR with
native receipts, RNG/image isolation and restart evidence. No public publication.

Added code comments at actual image admission/transport/stop boundaries explain
what must be implemented before each guard can open. INTEGRATION-NOTES-AUDIT-
2026-10-17.json proves all5 primary module edits and the isolated builder comment
edit have identical Python ASTs to their executed sources. No behavior, reference
equation, test assertion, native binary or state format changed in this overlay.

Existing BranchWrite0b393214 client passed32 CPU checks against frozen COW.
The actual current Q4 BranchWrite->CLI->HTTP->COW->GPU coding pilot also finished
all8 cases without infrastructure failure. Four GBNF/constrained cases passed
real protected edit/test/feedback; four unconstrained cases were FORMAT_REJECTED.
The result is MODEL_OUTCOMES_RECORDED, not a full pass. Service/native exited0.
Its text inputs do not prove a BranchWrite image-upload interface. Raw pilot
backup/qualification summary remains to collect separately from sampler evidence.

The new basic-agent-loop-codex-handoff-v0.1.0 workload has122 files matching its
supplied inventory. Start only H00-H02. Review found actual-client gaps in bounded
file create/read, browser integration and image uploads. The selected llm-60
Python lacks Playwright; installed Chromium paths exist, but launch/navigation
are unqualified. No installation, model call or candidate execution for this
pack occurred during review. Keep protected fixtures out of model contexts.

NEXT: freeze this supported prototype and drive the supplied basic workload via
existing BranchWrite/COW boundaries, fixing H00 before H01/H02. Additional sampler
integration, pending UTF8/text stops, legacy retry/full frontier matrix,VC06
lost-ack cases,VC08 pressure/crash work andVC09 larger/performance qualification
remain required later. This reprioritizes work; it does not complete or shrink
VC00-VC09. Q8 deferred. Original G1-G5 remain unqualified.
2026-10-17 VC07 DRY + Typical/DynaTemp: bounded tiny CLI PASS; wider campaign RUNNING.
The combined Q4/FP16 KV path passed22 CLI commands,59 exact full-logit
comparisons,9 exact controller comparisons and191 independent reference choices.
Maximum matching-arrangement error0. Controlled real-GPU selection additionally
passed36 choices and8 full-vector/read-only comparisons. Actual native counters
report123 mixed V4 calls during the CLI requests. The controlled fixtures trigger
real DRY penalties and detect false matches across image boundaries; the short
CLI tool strings trigger no penalties. No throughput or image-answer-quality claim.

The CLI campaign covers fork, GBNF/plain resume, sampler changes, seed/reseed,
exact retry, changed retry, producer-free process restart after embedding eviction,
and retry after verified image re-encoding. Cold continuation loaded120153916
bytes, prefilling zero saved-prefix tokens and consuming only16 new outputs.
The expired embedding was re-encoded once from the retained original. Parent
payloads and sibling state stayed unchanged. All three Python servers exited0
and their native PIDs disappeared; raw reference/selector exits are captured.

A checked native sample_mask_image_v4 command derives text and image barriers
from session inputs, applies existing segmented DRY once to temporary scores,
then calls the unchanged V4 selector with DRY disabled. Existing commands and
frozen headers/equations remain unchanged. Queried capability metadata advertises
only this implemented family. Native binary SHA256:
ae62045f75a8e11ba9d01b4da301d3bb87fe4ff342bab0ea7edc57276377824e.
Canonical history/controller/checkpoint formats are unchanged.

CPU:14 focused/14 unique,1030 broad executions/1002 unique,G0 51/51. No completed
green-suite failures/errors/skips. Initial red records retain missing builder
setup(exit5), closed transport(8 errors), and constructor regression(3 subtest
errors). The first CLI attempt failed before conversation work because a V4
constant import was missing; an actual-constructor regression reproduced it,
and the one-line import fix passed both focused and broad reruns. A test-only
missing-image-barriers mutant is detected by3 failed subtests in1 method. This
is not registered G5 mutation qualification. All9 local code/test/runner hashes
match executed source vc07-dry-entropy-source-v8.

Evidence: VISION-DRY-ENTROPY-TINY-2026-10-17.json. Raw artifacts remain on llm-60
under /home/dflanag3/spatial-artifacts/cow-vision-20261016-v1/.
Separate-filter CLI checks run serially: Typical currently auditing references,
then DynaTemp, then combined1K. Driver run: vc07-dry-entropy-followups-run-v1;
source: vc07-dry-entropy-source-v8. Each child writes command.exit/wrapper.exit;
failure stops expansion. Final multi-campaign archive/box-git raw backup pending.

Integration readiness: the bounded Q4 CLI/HTTP/COW/GPU path is available for
client integration now. It does not require finishing VC09 first. Rough built
estimates are VC00 100%,VC01 95%,VC02 90%,VC03 95%,VC04 90%,VC05 85%,VC06 90%,
VC07 85%,VC08 35%,VC09 25%. These are engineering estimates, not acceptance-pass
percentages or formal qualification. VC00-VC07 have focused evidence; VC08/09
lack their complete integrated campaigns. No numerical full-qualification
percentage has been established.

NEXT: finish and collect the current three followups, verify raw private backup,
then use the supported profile for cross-component integration while continuing
DRY+XTC/Mirostat/Adaptive, pending UTF8/text stops and the sampler-frontier matrix.
VC06 lost-ack/format followups,VC08 integrated failures/capacity andVC09 target8K,
latency breakdown/text control/supported matrix remain. Q8 is deferred. Original
G1-G5 remain unqualified; cross-arrangement equivalence remains excluded. Chat
OFF; private LAN only. Older entries below describe historical states.
2026-10-17 VC07 image Adaptive-P: FOCUSED-PASS.
Image admission and backend transport now require the queried V7 command plus
versioned feedback. Existing canonical controllers own independent EMA, RNG,
grammar and repetition progress. No native binary, sampler/reference equation,
history/controller/checkpoint format or feature flag changed. DRY proposal
combinations remain closed; incompatible terminal samplers remain rejected by
the unchanged policy rules.

Completed CPU:13 focused;1016 broad executions/988 unique IDs;55 Adaptive-P core;
G0 51/51. All completed suites have zero failures/errors/skips. Initial RED
retains13 methods,3 subtest failures and9 errors because image admission was
closed. A test-only unconditional V7-availability mutant is caught by3 subtest
failures in1 method; not registered G5 mutation qualification. CPU cases cover
feedback/cursor/grammar isolation, policy changes, reseeding, disable/re-enable,
combined filters and failed consumption without parent publication/mutation.

Real Q4/FP16 KV, llm-60 GPU=[0]: Adaptive-P tiny, combined tiny and combined
1K-text CLI campaigns all PASS on their first GPU attempts. Prefixes73/73/1077
cells; the last is1028 text/control tokens plus49 image rows. Totals:66 CLI
commands,177 exact full-vector comparisons,27 exact controllers and603 fresh
reference choices with exact native draw/source/filter/probability/feedback
receipts. Native serving counters report384 Adaptive-P calls,zero V4 calls.
Cold continuation loads real disk bytes and computes only new outputs. Parent
payload bytes and sibling state remain unchanged. Fork, GBNF/plain generation,
settings changes, seed/reseed, producer-free restart, exact retry and changed
retry after image expiry/re-encoding pass. Independent references import no
checkpoints. These check durable request frontiers, not every streamed frontier.

A separate read-only probe starts two fresh native GPU processes and passes24
choices against the unchanged CPU pipeline. Cases include actual Top-K removal,
combined entropy/probability filters, progressed EMA, zero decay and both adapted
target clamp boundaries. Selection performs zero forward work; its two exact
full-vector comparisons/post-selection byte audit bring the total to179, maximum
absolute error0. All reference/selector processes exit zero. Native server
process exit codes are not individually captured; zero Python exits and native
PID absence are recorded. No throughput or image-answer-quality claim.

All six local feature code/test/runner hashes match executed source v3/v4. The
collector also pins eight unchanged reference/controller source hashes against
the Mirostat baseline. Unlike the earlier Mirostat audit, the new choice logger
does not repeat derived full candidate-ID lists; all reference computations and
assertions remain, with raw frontiers, policies, counts, choices and feedback
retained. No test assertion or numerical tolerance was relaxed for these runs.

See VISION-ADAPTIVE-2026-10-17.json and its private backup receipt.
Archive: box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-adaptive-v1/evidence.tar.gz
3647318535 bytes,2159 inventoried members; SHA256
1f56ce21a0aa020aeced65efd0952908c1b9ec95ede3884edb2e8e49bf1f09e4.
All archive members and receiver bytes/hash verified. Publication stays private
LAN only. All GPU jobs exited; chat stays OFF; Q8 remains deferred.

Manual storage cleanup retired28 closed Mirostat derived .state/.sve copies,
3305558584 bytes, after rechecking the receiver archive and each inventory hash.
Histories, originals, manifests, vectors, logs and archives remain. No active
Adaptive-P data removed. See VISION-MIROSTAT-DERIVED-RETIREMENT-2026-10-17.json.
This is artifact cleanup, not a runtime pressure/eviction qualification claim.

NEXT: explicitly tested image DRY combinations, pending UTF8/text stops, legacy
typed9/11 changed retries and the complete sampler-frontier matrix. VC06 real
lost-ack/format, VC08 integrated faults/pressure and VC09 8K/performance/supported
matrix remain. No complete VC07-VC09 or original G1-G5 qualification. Earlier
entries are historical checkpoints; old pending handles below have exited.

2026-10-17 VC07 image Adaptive-P: CPU-FOCUSED-PASS / GPU-IN-PROGRESS.
Uncommitted admission/transport changes use the existing queried V7 command and
versioned feedback. New CPU checks pass13/13; broad1016 executions/988 unique;
Adaptive core55/55; G0 51/51. No completed CPU failures/errors/skips. Initial
RED retains13 methods,3 subtest failures and9 errors with image admission closed.
A test-only unconditional availability mutant is caught by3 subtest failures in
one method; not registered G5. No native binary, sampler equation, history,
controller/checkpoint format or feature flag changed. DRY proposals stay closed.

The tiny real Q4 CLI campaign has finished PASS. Source v3/v4 is immutable.
Combined tiny and then1K-text GPU campaigns, followed by a read-only native
selector audit, are scheduled serially. Do not claim their pending results.
Exact handles under /home/dflanag3/spatial-artifacts/cow-vision-20261016-v1:
vc07-adaptive-followups-run-v1 / tmux vc07-adaptive-followups-v1;
vc07-adaptive-finalize-run-v1 / tmux vc07-adaptive-finalize-v1 waits for the
verified follow-up pass, then collects and backs up private evidence. The active
child writes vc07-adaptive-combined-gpu-run-v1, then vc07-adaptive-1k-gpu-run-v1,
then vc07-adaptive-selector-run-v1. Inspect exact PIDs/sessions, command.exit,
wrapper.exit and result.json; never duplicate work after observation timeout.

Last private-verified Git commit is3ce10695 (image Mirostat2). New Adaptive-P
code/tests/runners are not committed. Six local file hashes and CPU state are
recorded in external VC07-ADAPTIVE-IN-PROGRESS-2026-10-17.json. The new CPU
reference log retains scalar receipts/feedback rather than duplicating full
candidate-ID support arrays; the unchanged reference still computes full support.
Manual cleanup retired28 closed Mirostat derived copies totaling3305558584 bytes
after rechecking the receiver archive and each inventory hash. Histories,
originals, manifests, vectors, logs and archive remain. No active Adaptive data
removed. The retirement receipt is on llm-60 and private box-git.

Chat OFF; GPU0 on llm-60 only; Q8 deferred; private LAN only. Full VC07-VC09,
original G1-G5, DRY combinations, pending UTF8/stops and the fuller controller
matrix remain unqualified. Earlier entries are historical checkpoints.

2026-10-17 VC07 image Mirostat 2: FOCUSED-PASS.
Image admission/transport now reuse the existing queried V6 Mirostat command
and versioned feedback capability. RNG, grammar and progressed mu remain branch-
owned, consume-bound canonical controller state. No native binary, frozen
sampling equation, history/controller/checkpoint format or feature flag changed.
DRY combinations and Adaptive-P remain closed for this image path.

Completed CPU:11 focused;1003 broad executions/975 unique IDs;61 Mirostat core;
G0 51/51. All completed suites have zero failures/errors/skips. A test-only
unconditional native-feedback-capability mutant produces six expected failed
subtests across two methods; this is not registered G5 qualification. The initial
closed-admission CPU RED retains11 methods,3 failures and7 errors.

Real Q4/FP16 KV on llm-60 GPU=[0]: tiny and 1K-text CLI campaigns PASS. Prefixes
are73 and1077 consumed cells; the latter has1028 text/control tokens plus49 image
rows. Totals:44 CLI commands,116 exact full-logit comparisons,18 exact controllers
and388 independent reference choices with native draw/source/probability/surprise/
feedback receipts. Native serving counters report249 Mirostat calls,zero V4 calls.
Cold continuation computes only new outputs and loads real disk bytes; parent
payload bytes remain unchanged. Fork, GBNF/plain generation, settings changes,
seed/reseed, producer-free restart, exact retry and changed retry after image
expiry/re-encoding pass. Independent fresh references import no checkpoints.

A separate two-process read-only GPU probe passes18 choices, including single
legal support, negative/wide mu, changed target and disabled feedback. Native
probability/surprise/next-mu values match the unchanged CPU reference exactly.
Selection performs zero forward work; before/after frontier bytes are unchanged.
Its two full-vector comparisons bring the total to118; max absolute error0.
These are durable request-frontier correctness audits, not every streamed
frontier, throughput or image-answer-quality qualification.

Retained harness failures: the first CLI audit completed client operations but
its new reference callback assumed an omitted disabled dry_multiplier field was
present. It now uses the existing zero default. The first standalone selector
fixture rejected JSON0 versus reference0.0 despite exact numerical agreement.
The corrected fixture accepts JSON int/float numeric receipts, excludes bool,
keeps IDs/counts strictly integer and still requires exact numerical equality.
No production math, reference equation or tolerance changed for either fix.
Sources v1-v6, failed terminal receipts and raw logs remain backed up.

See VISION-MIROSTAT-2026-10-17.json and its backup receipt. All six local feature
code/test/runner hashes match executed source v3/v5/v6. The Git profile replaces
32 large derived candidate-ID arrays with counts/hashes; all scalar measurements,
test IDs and outcomes remain. The complete222115890-byte report and arrays are
retained in the raw archive, with its hash/member recorded in the compact profile.
Private archive: box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-mirostat-v1/evidence.tar.gz
3620340328 bytes,1942 inventoried members; SHA256
41ed5a4339ca3e6b1cfe4b158ad5115b5191119d20a6637d58e78a08e4d3025f.
All archive members and receiver bytes/hash verified. All GPU jobs exited;
chat stays OFF. Native server exit codes are not individually captured; zero
Python exits and native PID absence are recorded. Raw reference/selector exits
are captured. Code and evidence remain private LAN only.

Storage cleanup:38 closed XTC derived .state/.sve copies totaling4427515424 bytes
were retired after rechecking the private archive and each file's inventory hash.
Canonical histories, originals, manifests, vectors, logs and archive remain.
See VISION-XTC-DERIVED-RETIREMENT-2026-10-17.json; no active Mirostat data removed.

NEXT: image Adaptive-P, then explicitly tested DRY combinations, pending UTF-8/
text stops, legacy typed9/11 changed retries and the complete sampler-frontier
matrix. VC06 real lost-ack/format, VC08 integrated faults/pressure and VC09
8K/performance/supported-matrix qualification remain. Q8 deferred. No complete
VC07-VC09 or original G1-G5 qualification. Earlier entries are historical.

2026-10-17 VC07 image Mirostat 2: CPU-FOCUSED-PASS / GPU-IN-PROGRESS.
Uncommitted admission/transport changes reuse the existing queried V6 command
and versioned feedback state, with DRY disabled. No native binary, frozen
sampling equation or canonical history/controller/checkpoint format changed.
New tests:11/11; broad1003 executions; Mirostat core61/61; G0 51/51. No completed
CPU suite failures/errors/skips. A test-only unconditional-V6-capability mutant
is detected by six subtest failures across two methods; not registered G5.

Initial CPU RED:11 methods,3 failures/7 errors with mixed Mirostat admission
closed. First GPU attempt completed its CLI operations but its new independent
reference callback raised KeyError for an omitted optional dry_multiplier field.
Only new harness default handling was corrected to the existing zero default.
That failed attempt and source v3 remain retained; it is not a GPU pass.
Corrected source v5 is running the tiny real Q4 CLI/reference campaign.

Exact live handles under /home/dflanag3/spatial-artifacts/cow-vision-20261016-v1:
vc07-mirostat-tiny-gpu-run-v2 / tmux vc07-mirostat-tiny-v2;
followups-run-v2 / tmux vc07-mirostat-followups-v2 waits for its verified pass,
then runs vc07-mirostat-1k-gpu-v1 and vc07-mirostat-selector-v1 serially.
finalize-run-v1 / tmux vc07-mirostat-finalize-v1 waits for successful follow-ups,
then validates, archives and backs up evidence. Never start duplicates from an
observation timeout. Inspect command.exit,wrapper.exit,PID/session and result.
The source snapshots are immutable; local code is not committed yet.
Last private-verified Git commit remains64e8adbe (image XTC).
Chat OFF; llm-60 GPU0 only; Q8 deferred; private LAN only. Full VC07-VC09 and
original G1-G5 remain unqualified. Earlier entries are historical checkpoints.

2026-10-17 VC07 image XTC proposals: FOCUSED-PASS.
The mixed input path now uses the existing queried V5 selector, including
Typical/DynaTemp combinations with DRY disabled. Exact branch-owned RNG progress
is committed after consumption, not reconstructed from output length. No native
binary, sampling equation, checkpoint format or controller/history schema changed.

The initial GPU run returned HTTP409 at a changed-policy retry: coordinator
validation wrongly assumed one random draw per consumed output. XTC can use one
or two according to legal support. Eight new client tests exposed the error.
The canonical target preserves its exact cursor; coordinator validation checks
tight policy bounds, while consume-bound proposals/native receipts validate
individual exact draw counts. Fixed single-draw and greedy checks remain exact.
An initial new test helper patched a different Store instance; correcting that
helper retained its assertions and reproduced six production errors before the
fix. All earlier RED/failure sources and logs are retained.

Completed CPU: focused20/20; broad992 executions/964 unique IDs; text XTC/proposal
core58/58; G0 51/51. Zero failures/errors/skips in these completed suites. A
separate test-only always-available-V5 mutant is detected by one failed method;
this is not registered G5 mutation qualification. The earlier core-v1 log retains
an existing TemporaryDirectory ResourceWarning.

Real Q4/FP16 KV, llm-60 GPU=[0]: XTC tiny, XTC+Typical+DynaTemp tiny, and the
combined 1K-text campaign all PASS. Measured prefixes are73/73/1077 cells; the
last is1028 text/control tokens plus49 image rows. Totals:66 CLI commands,
168 exact full-vector comparisons,27 exact controllers,583 independently checked
fresh-reference choices and corresponding native proposal receipts. Serving
counters report373 V5 calls and zero V4 calls. Cold continuation computes only
new outputs; parent payload bytes remain unchanged. Fresh references import no
checkpoints. Fork, GBNF/plain generation, changed settings, seed/reseed, producer-
free restart, exact retry and changed retry after image expiry/re-encoding pass.
These are durable request-frontier audits, not every streamed frontier or TPS.

A separate read-only image-frontier probe starts two fresh native processes and
passes18 choices against the unchanged CPU reference, including actual candidate
removal and both one/two-draw cases. It performs zero selection forward work;
its two full-vector comparisons and post-selection byte audit are exact. Total
full-vector comparisons across these four GPU campaigns:170; max absolute error0.
All inference jobs exited; native processes are absent; chat remains OFF.

See VISION-XTC-2026-10-17.json and VISION-XTC-BACKUP-2026-10-17.json.
Private raw archive: box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-xtc-v1/evidence.tar.gz
4841872461 bytes,2436 inventoried members; SHA256
42ee7ab81dd6f7a47a50e0a891fea7e76a4cffb2927bf0e1714fb4c4d305b5a2.
All archive members and receiver bytes/hash verified. All nine local feature
code/test/runner hashes match executed source v8/v9. Code remains private LAN.

NEXT: image Mirostat2/Adaptive-P and explicitly tested DRY combinations; then
pending UTF-8/text stops, legacy typed9/11 changed retries and the full sampler-
frontier matrix. VC06 real lost-ack/format, VC08 integrated faults/pressure and
VC09 8K/performance/supported-matrix qualification remain open. Q8 deferred.
No complete VC07-VC09 or original G1-G5 qualification. Entries below are historical.

2026-10-17 VC07 image XTC: CPU-FOCUSED-PASS / IMAGE-GPU-UNRUN.
Uncommitted code extends the mixed path to the existing checked V5 selection
proposal command. Schema-4 resume keeps branch-owned variable RNG progress.
Admission and backend transport check actual V5 availability; unsupported DRY
and feedback combinations reject explicitly before model work. A saved proposal
controller cannot switch into an unqualified DRY path during continuation.
No native binary, sampling equation or controller/checkpoint schema changed.

Executed CPU: focused 12/12; broad client/image 984/984; text XTC/proposal core
58/58; G0 51/51. Failures/errors/skips are zero in those completed suites.
One existing TemporaryDirectory ResourceWarning remains in the raw core log.
Earlier RED runs are retained: 8 methods/6 errors; 11 methods/3 failures/6 errors;
12 methods/3 failures/7 errors. No image XTC GPU test has run.
Source v4 and exact receipts are under the usual llm-60 vision artifact base.
The external VC07-XTC-IN-PROGRESS-2026-10-17.json records local hashes.

Last committed/private-verified baseline is f33366e0: image entropy qualification
plus the integrated fixture correction. Next implement the CLI XTC audit with
the unchanged choose_v5 reference, consume-bound SelectionProposals and actual
native receipt traces, then run tiny and true 1K-text fixtures. GPU0 only; no
duplicate GPU jobs; chat stays OFF. No XTC performance/correctness certification
or full VC07-VC09/original G1-G5 qualification. Earlier entries are historical.

2026-10-17 VC07 fixture correction integrated: FOCUSED-PASS.
Feature commit 3fec817f enables the tested image Typical/DynaTemp path.
The separate fixture correction 2a9651ed is cherry-picked as a1f36a0d.
Combined source v6 passes 112/112 unique CPU methods and G0 51/51, with zero
failures/errors/skips. All eight local code/test/runner hashes match execution.
The only code differences from the entropy GPU source are the two fixture
snapshot-schema fields; runtime/native code and every test assertion are unchanged.
The prior legacy schema errors remain preserved as historical baseline evidence,
rather than current failures on the corrected combined source.

See VISION-METADATA-INTEGRATED-2026-10-17.json and its verified private backup.
Archive: 136,478 bytes, 21 members, SHA256
ab50cb87cc00a2a86d77d5e21730ba50404c75a6ba027624617a49fcc632f456,
at box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-metadata-integrated-v1/.

NEXT is XTC: eight request tests are RED at closed mixed admission, and three
backend tests identify missing direct mixed-proposal guards. These uncommitted
tests are a separate ticket, not an XTC feature pass. No XTC GPU run yet.
Mirostat 2/Adaptive-P, DRY combinations, every-token sampler-frontier coverage,
pending UTF-8/text stops and legacy typed9/11 changed retries remain. VC06 lost
ack/format, VC08 integrated failure/pressure and VC09 8K/performance remain.
No complete VC07-VC09 or original G1-G5 qualification; Q8 still deferred.
GPU jobs are stopped; chat stays OFF. Private box-git only.
Earlier entries below record their original scope and outstanding work at that time.

2026-10-17 VC07 image Typical/DynaTemp: FOCUSED-PASS.
Typical and DynaTemp, separately and together without DRY, reuse the existing
native V4 command. Admission and backend transport require its actual queried
capability. No sampler equation, native binary, canonical history/controller or
checkpoint format was changed. DRY plus entropy remains explicitly rejected.

Focused CPU: 9/9; broad client/image: 972 executions / 944 unique IDs, all pass;
G0: 51/51. A test-only unconditional-native-capability mutant is detected by
four failed subtests across two methods. This is not registered G5 qualification.
The initial closed-admission run has six methods and six errors across subtests.
One later new transport fixture accessed the wrong nested lease: one error in
nine methods. Only that new fixture was corrected. Registered tests and frozen
sampling/reference equations remain unchanged in this feature checkpoint.

Real Q4, llm-60 GPU=[0], FP16 KV: five CLI campaigns pass. Three tiny campaigns
exercise Typical, DynaTemp and both at 73 cells (24 text + 49 image rows). The
combined intermediate fixture has 917 cells (868 text + 49 rows). The combined
1K-text fixture has 1,077 cells (1,028 text + 49 rows). Totals: 110 CLI commands,
284 exact full-vector comparisons, maximum absolute error 0, 45 controller
comparisons and 966 independently computed CPU sample decisions. Forty fresh
native references import no checkpoints. Each campaign covers independent
branches, GBNF/plain sampling, settings changes, seed/reseed, producer-free cold
continuation, exact retry and changed retry after image re-encoding. Actual
native V4 selection counters equal consumed output counts; cold continuation
evaluates only new outputs, and saved parent payload bytes stay unchanged.

A separate read-only audit starts two fresh native model processes, supplies
the same retained image embeddings and compares their full frontiers exactly.
Nineteen greedy/basic/Typical/DynaTemp/combined/threshold/single-legal choices
match the unchanged CPU reference. Typical actually removes candidates and
DynaTemp changes effective temperature. Selection performs zero forward work;
before/after full frontier bytes are identical. Both native processes exit zero.

The first collector assumed 1,077 cells for the 54-repeat fixture, whose measured
size was 917 cells. It stopped before creating an archive; no backend comparison
failed. The result remains retained. A separate 64-repeat run supplies the
intended 1,028 text tokens plus image rows; no numerical assertion was relaxed.
Exact commands, IDs, actual output counts, work and all failures are in
VISION-ENTROPY-2026-10-17.json. These are audits, not throughput measurements.
CLI comparisons cover durable request frontiers, not every streamed frontier;
all fresh-reference sampled choices are independently checked.

An additional older text suite has 46 passes / one fixture error on BOTH the
unchanged baseline and feature source: its Store double omits snapshot schema.
The separate private fix/vision-test-store-metadata commit 2a9651ed adds schema 1
to two text test doubles without changing their assertions or production code.
Its two complete suites pass 94/94 and G0 51/51. Combined entropy plus corrected
fixtures pass 112/112 and G0 51/51 on source v6. Git integration of that separate
fixture commit is the next step; the entropy raw report retains the old error.

All six local entropy code/test/runner hashes match executed sources v4/v5.
Raw evidence is verified on private box-git at
/srv/data/git/private_context_cow.evidence/20261017-cow-vision-entropy-v1/.
Archive: 6,483,157,528 bytes, 2,848 members, SHA256
bad6cc803584dd2bcf50d430ce6a3c47c2db0aae8a6bcb0035823b7e2d9bd187.
See VISION-ENTROPY-BACKUP-2026-10-17.json for destination verification.

NEXT: integrate the fixture correction and bind the 112-method combined result;
then image XTC, Mirostat 2, Adaptive-P and explicitly tested DRY combinations.
XTC request/transport tests are already RED; no XTC GPU pass is claimed. Pending
UTF-8/text stops and the fuller every-token sampler-frontier matrix remain.
VC06 real lost-ack/format matrix, VC08 integrated faults/pressure and VC09 target
8K/performance/supported-matrix work remain. No full VC07-VC09 or original G1-G5
qualification. Q8 deferred; HIP/SYCL/Windows/split-GPU vision unqualified.
All GPU jobs exited; chat remains OFF; private LAN only. Older entries below
are historical checkpoints and retain their original limitations.


2026-10-17 VC07 image-aware DRY: FOCUSED-PASS.
The checked mixed-text-runs-dry-u53-v1 native command derives its bounded text
window from existing session IDs and image placements. It validates the host
tail, prevents repetition matches through image boundaries, and still searches
valid earlier text runs. Literal pad IDs outside recorded placements remain text.
There are no invented tokens or additional canonical histories/controllers.
The default text command and frozen reference equations remain unchanged.

Focused CPU: 18/18; broad client/image: 963 executions / 935 unique IDs, all pass;
G0: 51/51. The focused suite includes 160 segmented random scans, 80 unchanged
text-reference cases and 160 projection cases. A separate legacy text DRY suite
has 46 passes / 1 error on BOTH baseline and candidate: its Store double omits
the snapshot schema needed by history_for_snapshot. This remains an open fixture
error, not a completely clean text regression qualification. Existing tests and
Store validation were not weakened.

Real Q4, llm-60, GPU=[0], FP16 KV: tiny 73-cell and medium 1,077-cell CLI campaigns
pass. Totals: 44 CLI commands, 116 exact full-vector comparisons, max error 0,
18 controller checks and 388 independent CPU sample choices. Cases cover GBNF/
plain sampling, settings changes, forked RNG/parser progress, seed/reseed, new
images, producer-free restart and changed retry after embedding regeneration.
Every selected output executes the actual mixed native sampling command.
Comparisons cover durable request frontiers, not every streamed frontier.

The tiny tool-string campaign triggers no DRY penalties. A separate controlled
real-GPU probe supplies genuine repeat patterns and false image bridges: 8
sampled/greedy choices, 8 exact frontier/read-only comparisons, 4 choices with
nonzero penalties and 4 wrong-tail rejections pass. Sampling neither mutates the
frontier nor increments forward work. All 8 raw native processes exit zero.
These are arithmetic fixtures, not image-answer-quality measurements.

Earlier failures remain retained: missing native primitive setup refusal; one
new independent-scan fixture misread the existing allowed_length=0 breaker rule;
6 new binding-fixture errors omitted mandatory repetition_penalty; the first
GPU selector harness sent the reference-only positions argument to the SUT.
Only these new fixtures were corrected. A compiled test-only image-boundary
omission mutant is detected; this is not registered G5 mutation qualification.
Two evidence-collector failures misparsed unittest's multiline description;
the corrected collector verifies all explicit method results and suite totals.

Executed v2 native binary SHA256:
414ffd9390da0db10d0600118be4ba7266c1a9f82122d262b0567644e0c5d2f9.
All 11 final local code/test/runner hashes match executed sources. CPU source v7,
main CLI v8 and controlled probe v10 share the same runtime/header implementation.
Complete commands, test IDs, builds, fingerprints and retained failures are in
VISION-DRY-2026-10-17.json. Private raw archive verification covers 1,560 members:
2,693,914,498 bytes, SHA256
11d104038c7be938a596b98c8e89653c3b8fabd372a6d1a964ce0ab1d68d5e03.
Destination: box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-dry-v1/.
The separate VISION-DRY-BACKUP-2026-10-17.json records destination verification.

NEXT: image Typical and DynaTemp without DRY, then XTC/Mirostat 2/Adaptive-P and
explicitly tested combinations. DRY plus entropy/feedback combinations remain
rejected. Pending UTF-8/text stops, legacy typed schemas 9/11 changed retries
and the old text-test metadata fixture remain open. VC06 real lost-ack/format
matrix, VC08 integrated faults/pressure and VC09 8K/performance/matrix remain.
These are correctness audits, not TPS/peak-memory results. Q8, split GPU,
HIP/SYCL/Windows and cumulative original G1-G5 remain unqualified.
Chat/general images remain OFF; private LAN only. Older entries are historical.


2026-10-17 VC07 changed-policy image retries: FOCUSED-PASS.
Changed plain/GBNF/typed-image retries reuse the recorded canonical source and
exact delta. Admission pins retained originals without requiring a derived
embedding or launching an encoder. The serialized model worker then leases
cached bytes or uses the existing pinned reconstruction producer to re-encode
and validate the original expected embedding. Leases survive publication.
No new history, controller/checkpoint schema, flags or native binary was added.

Seven focused CPU tests and 945 broad executions / 917 unique IDs pass; G0 51/51.
The initial four-test red run had 3 errors, including the pre-worker missing-
embedding failure and absent retry preparation evidence. Tests now cover worker
thread ownership, zero prefix replay, cache-only retry without a producer,
missing producer, failed/cancelled encoding, changed embedding identity and
producer-free exact replay after restart. CPU faults use synthetic fixtures;
real GPU fault injection is not claimed. Registered tests/equations unchanged.

Both tiny 73-cell and 1,077-cell Q4 CLI campaigns pass on llm-60, GPU=[0]. Each
runs 22 CLI commands, 3 server/native lifetimes, 8 fresh no-checkpoint references
and 2 real encoders (initial preparation plus post-eviction regeneration). Each
changed retry's actual forward work equals its recorded new delta plus selected
outputs, with no saved-prefix replay. Cached typed retries encode zero times;
expired embeddings regenerate once and preserve exact input/embedding identity.
The unchanged parent checkpoint passes saved-byte audits. Numerical comparisons
cover available durable request frontiers; all reference sampled choices are
checked independently with the CPU selector. Totals: 44 CLI commands, 116 exact full-vector comparisons, max error 0,
18 controller
checks and 388 independent CPU sample decisions. Counts/actual outputs are in
VISION-SAMPLING-RETRY-2026-10-17.json; these are not throughput measurements.

Private raw archive and verified receipt:
VISION-SAMPLING-RETRY-BACKUP-2026-10-17.json, under
box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-sampling-retry-v1/.
Archive: 2,627,474,147 bytes, 1,296 members, SHA256
ea6be5b67ff0509260bdece9c0aa4dc45c254e49ca6a3b1df6f682dd516179a0.
Executed runtime source v4 matches final CPU source v3; the GPU runner is the only
added source in v4. Native server exit codes are not individually captured;
Python servers exit zero and native PIDs are absent. The SVE read audit is
Python-only, not native-file interception or an OS sandbox.

NEXT VC07: image-aware DRY first. Inspection finds dry_history length checks in
strata_backend.py and native adaptive_p_select.h use model consumed cells.
They must validate the canonical actual-text extent for mixed inputs, while
sequence matching honors image barriers from InputHistory.text_runs. Do not
insert fake tokens, join separate text runs or merely open the capability guard.
Add a versioned native protocol if necessary, preserving existing text behavior.
Then Typical/DynaTemp/XTC/Mirostat2/Adaptive-P, including variable RNG-draw receipt
accounting. Pending UTF-8/text stops and legacy typed schemas 9/11 changed retries
remain. VC06 real lost-ack/format matrix, VC08 integrated faults/pressure and VC09
8K/performance/matrix remain; Q8 deferred, general images/chat OFF, private only.
No complete VC07-VC09 or cumulative original G1-G5 qualification.
Older entries below are historical checkpoints and keep their original limits.


2026-10-17 VC07 image basic sampling and RNG through CLI/HTTP: FOCUSED-PASS.
Temperature, Min-P, Top-K and Top-P now work on capable mixed-input workers,
with optional GBNF and seed/reseed. Controllers count actual text tokens;
image rows remain model input/position cells. Definitions are immutable;
parser progress, RNG cursor and repetition counts remain branch-owned.

Generation descriptors 12/13 bind basic sampling, optional grammar and seed
to mixed sources with text/typed-image suffixes. Existing descriptors retain
their old meaning. No controller/checkpoint format, native binary, sampling
math or reference equation changed. Actual declared native capabilities are
checked; no enable flag or alternate history representation was added.

Final focused core9/9 and client14/14; broad CPU938 executions/910 unique IDs;
G0 51/51. Final failures/errors/skips are zero. Earlier failing runs are retained,
including an unbound-fixture helper regression, the plain-retry grammar-registry
case and seeded typed-presentation admission. Production fixes passed existing
tests unchanged. A runtime RNG-cursor-reset mutant is detected; not registered G5.

Real Q4, llm-60 GPU=[0]: tiny73 cells (24 text/control+49 image rows) and larger
1077 cells (1028+49) both pass. Total36 actual CLI commands,52 exact full-vector
comparisons,max error0,10 exact controller comparisons and191 independently
computed CPU reference sample decisions. Four reseed transitions preserve all
controller fields except stream key/draw cursor. EDIT outputs total20 tiny/21
larger; cold continuations consume only16/17 remaining outputs, with disk-loaded
bytes and zero saved-prefix work. GBNF TEST and new-image TEST each consume11.
Plain sampling exercises4 outputs, a policy change for4, then reseed and4 more.

Four server lifetimes exit zero; native PIDs are absent (native individual exit
codes not captured). Eight fresh no-checkpoint native references and two real
encoders exit zero/absent. Saved prefix bytes stay unchanged. Comparisons cover
available durable request frontiers, not every streamed frontier. The serving
SVE read audit is Python-only, not OS/native-file interception. This is not a
throughput, peak-memory, actual full-disk/OOM/crash or power-loss campaign.

Report: VISION-SAMPLING-CLI-2026-10-17.json. All8 recorded local source/test/runner
hashes match executed sourcev7; final CPU sourcev6 has the same runtime/tests.
Private backup: VISION-SAMPLING-CLI-BACKUP-2026-10-17.json,
box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-sampling-cli-v1/evidence.tar.gz;
2281234014 bytes,1016 members,SHA256
a429b58a142a9ead5e8d81fdd8d75117894234bee5e04591413e7495606a82ad.

NEXT VC07: real-GPU changed-policy retries (plain/GBNF/typed image suffix),
including missing delta embedding recovery. CPU changed retries pass, but the
typed retry currently requires retained embedding bytes. Then image-aware DRY,
Typical/DynaTemp/XTC/Mirostat2/Adaptive-P; keep active unqualified combinations
rejected. DRY must respect text-run image barriers; variable-draw samplers need
matching receipt cursor accounting. Pending UTF-8 and image text stops remain.
VC06 real lost-ack/format matrix, VC08 faults/pressure and VC09 8K/performance/
matrix remain. General images/chat OFF,Q8 deferred,private LAN only. No complete
VC07-VC09 or original G1-G5 qualification. Older entries below are historical.


2026-10-17 VC07 image GBNF CLI/HTTP flow: FOCUSED-PASS.
Image branches now accept named server-owned grammars through answer, ask,
continue/resume and append-user, including new image suffixes. Active parser
state is inferred on continuation; a caller cannot switch it mid-turn. Forks
preserve independent progress. Exact committed-answer replay needs no encoder and selects the saved operation
ID. Changed image sampler/seed/stop requests
remain rejected pending the next controller tickets.

Generation receipt schemas 10 and 11 bind a checked grammar descriptor to a
mixed source with text or typed image suffixes respectively. Existing schemas
8/9 keep their original greedy-only field sets. The reader validates grammar
identity against the committed controller, typed input identity against the
canonical history and source/presentation/stream bindings. No checkpoint,
native binary or canonical history format changed.

Focused 11/11; broad CPU 915 executions / 887 unique IDs; G0 51/51. Final failures,
errors and skips are zero. Real parser, Store, coordinator, client HTTP and
synthetic CPU backend tests cover cold continuation, fork isolation, both
image-question routes, corrupt descriptors, forbidden legacy reinterpretation,
exact retry, changed active state and unsupported controls. Initial eight-test
red run had seven errors. First implementation left one typed-image admission
guard closed; correcting it passed all eight, then all eleven expanded tests.
A runtime mutant omitting the target-controller grammar binding is detected.
The first mutant attempt inspected a wrapper and failed setup before any test;
that attempt is retained separately, not counted as a test execution.

Real Q4/GPU=[0], llm-60: two complete CLI campaigns passed. Tiny prefix:
73 cells = 24 text/control + 49 image rows. Larger code fixture: 1,077 cells =
1,028 text/control + 49 rows. Each executes ten actual CLI subprocess commands,
two separate HTTP server/native lifetimes, one real encoder and two fresh raw
native references. Across both: 22 byte-identical full-logit comparisons,
124 independent CPU legal-greedy token-choice checks and six controller checks.
Every available durable request frontier is compared; this client audit does
not sample every streamed frontier. The preceding core campaign does.

EDIT consumes four tokens before a fork, then sixteen more. A enters TEST and
consumes eleven; B's EDIT state stays unchanged. A separate new-image TEST
question consumes eleven outputs and reuses the existing validated embedding
at a new position. After removing all managed embedding files, a new server
without a configured producer continues B with exactly sixteen forward tokens
and actual disk-loaded bytes. Its result/controller match uninterrupted A.
Exact answer replay succeeds after restart. No independent GPU counter pair
was taken around the replay-only command; the CPU regression asserts zero work.

Saved prefix/payload hashes stay unchanged. All four servers exit zero and
all their native PIDs are absent; individual native exit codes are not captured.
Four raw references and two encoders exit zero/absent. The Python SVE read audit
passes; it is not OS/native-file interception. Tool-shaped proposals are not
executed by this harness. This is not a serving throughput or peak-memory test.

Report: VISION-GRAMMAR-CLI-2026-10-17.json. Primary source/test hashes match local
files; CPU source v4, tiny harness v5, larger harness v6 (fixture sizing only).
Private verified archive/receipt: VISION-GRAMMAR-CLI-BACKUP-2026-10-17.json,
box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-grammar-cli-v1/evidence.tar.gz.
CLI instructions and grammar-registry documentation now describe the tested path.

NEXT VC07: nonzero RNG/Min-P image continuation from CLI, including fork/restart
and per-generation policy identity; then the other supported samplers. Sequence
penalties must respect InputHistory.text_runs at image barriers, rather than
joining text across image rows. GBNF reseed, pending UTF-8/text stops and broader
combinations remain open. VC08 actual faults/pressure and VC09 8K/performance/
supported matrix remain. General images/chat OFF, Q8 deferred, private LAN only;
no complete VC07-VC09 or original G1-G5 qualification is claimed.
The entries below are historical checkpoints and retain their original limits.


2026-10-17 VC07 image greedy GBNF core: FOCUSED-PASS.
The core API now runs host-selected GBNF on canonical mixed histories. Parser
scope offsets and repetition counts use actual text tokens, excluding image
pad rows. Native histories and execution receipts still bind all image cells,
embeddings and positions. This is a derived projection, not another saved
history. New image suffixes retain artifact leases through consumption/capture.
No controller/checkpoint schema or native executable changed.

Twelve new focused tests pass. Broad regression: 904 executions / 876 unique
IDs, with zero final failures, errors or skips; G0: 51/51. Retained red runs
show the original unsupported profile/artifact call and the missing explicit
greedy-only resume guard. A runtime mutant that counts image rows as parser
text is detected by an assertion failure; this is not registered G5 coverage.

Real Q4, llm-60 GPU=[0]: tiny prefix 177 cells (128 text + 49 image rows) and
medium prefix 2,097 cells (1,024 text + 1,073 rows, two different image grids).
Each seven-process campaign passes 170 full-vector comparisons at max error
zero and nine exact controller comparisons. Every consumed generated frontier
is checked. Each EDIT branch consumes 20 output tokens; A's TEST scope consumes
11, including EOS, within a 32-token bound. A enters TEST while B's saved EDIT
progress stays unchanged. Definitions are shared; mutable parser progress is not.

Both campaigns strictly restore the image prefix and a four-generated-token
checkpoint in new Python/native processes with zero prefix forward computation,
absent embedding files and forbidden Python image/embedding access. Definitions
are supplied by the same pinned GrammarEngine; no parser object is assumed to
be part of native KV export. Parent-byte audits and saved-file hashes remain
unchanged. References are fresh, uncached native processes with independent CPU
image positions and CPU legal-token greedy selection, separate from the SUT's
native finite-mask selector. Retained real encoder fixtures are reused; these
campaigns do not run an encoder.

Two supplemental resident runs pass another three vector comparisons and two
controller checks each. A complete EDIT request performs one restore and one
capture, not one per token. Actual suffix/output work is 41 cells per tiny
request and 84 per medium request, with zero saved-prefix work. Stream callbacks
observe no published child until consumed-state completion. This is an audit,
not a repeated performance/throughput qualification. All 16 native processes
exit zero and are absent. General images and chat remain OFF; Q8 stays deferred.

Report: VISION-GRAMMAR-CORE-2026-10-17.json. Source real.py and both GPU runners
plus the new tests match the executed source fingerprints. Full CPU production
source is v4; main GPU harness v5; supplemental harness v6 adds only its runner.
Raw archive and verified private receipt: VISION-GRAMMAR-CORE-BACKUP-2026-10-17.json,
box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-grammar-core-v1/evidence.tar.gz.

NEXT: wire this proven GBNF path through image CLI/authenticated HTTP,
coordinator admission, retry descriptors and recovery, and test that full path.
Existing mixed client controls still reject grammar selection. Version any
necessary generation-receipt extension; do not reinterpret schemas 8/9.
Then qualify nonzero RNG/Min-P and additional image samplers. Image GBNF reseed,
text stops, pending UTF-8 fixtures, broader controller combinations, VC08 faults/
pressure and VC09 target/performance remain open. Original G1-G5 are unqualified.
This is a core checkpoint, not complete VC07 or VC00-VC09 qualification.
The entries below are historical checkpoints and retain their original limits.


2026-10-17 VC06 retained-original read admission: FOCUSED-PASS.
The original-buffer accounting gap recorded below is fixed in the executed
source vc06-original-memory-source-v6. Cached originals are fully SHA-verified
using admitted unbuffered chunks, at most64KiB, without retaining a full copy.
Actual re-encoding reserves the opened original size plus an EOF probe byte
before allocating input and holds that reservation through callback/persistence.
The preparer no longer charges the same original a second time. Normalization
and encoder output staging retain their separate reservations.

Test-first regressions also found and fixed descriptor cleanup after fdopen
allocation failure and incorrect translation of an encoder FileNotFoundError.
All three red attempts remain in the raw archive. Final focused13/13; broad
CPU892 executions/864 unique IDs, zero failures/errors/skips; G0 51/51.
A runtime-only unreserved-read mutant is detected; not registered G5 coverage.

Actual read measurements with a524288-byte varied original and36-byte synthetic
embedding: cached verification stays within1024 bytes of admitted scratch;
two active cached leases fit a128-byte pool; regeneration peaks at524325
accounted bytes in a1MiB pool; a1KiB pool refuses regeneration before callback.
All cases release scratch and pins. These are read/payload accounting checks,
not process RSS, interpreter/fixture heap, host OOM or GPU memory qualification.

Real Q4 serving reconstruction rerun passes5 independent numeric full-vector
comparisons at max error0 plus3 source-frontier digest checks. Four unique
frontiers are also byte-identical to the preceding implementation; all3 final
canonical snapshot IDs and controller records are unchanged. Four server
lifetimes and six CLI commands exercise cached and re-encoded recovery.
The accepted cross-arrangement difference remains0.9272321462631226.
Audit wall time151.4355169s is not a throughput benchmark.

Report: VISION-ORIGINAL-MEMORY-2026-10-17.json. Private raw archive and verified
receipt: VISION-ORIGINAL-MEMORY-BACKUP-2026-10-17.json; destination
box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-original-memory-v1/evidence.tar.gz.
Source hashes match the local tree. General images/chat remain OFF,Q8 deferred,
private LAN only. Strict restore still never silently replays.

NEXT: VC07 image GBNF first, then nonzero RNG/Min-P and advanced image samplers.
VC06 real lost-ack/image-format matrix,VC08 integrated faults/pressure andVC09
8K/performance/matrix remain open. Legacy token-root first-image promotion is
unsupported. No cumulative original G1-G5 or complete VC00-VC09 qualification.
The entries below are historical checkpoints and retain their original limits.


Private serving-reconstruction archive verified:
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-serving-rebuild-v1/evidence.tar.gz`,
135,960,515 bytes /232 members, SHA-256
`3a7031efa9eb367884af4bfc72601915a5586aa366e8d2ee0c21e60382a7b895`.
Every regular archive member and destination size/hash checked. Receipt:
VISION-SERVING-REBUILD-BACKUP-2026-10-17.json. No GitHub publication.

VC06 explicit mixed serving reconstruction FOCUSED-PASS, 2026-10-17.
Report: VISION-SERVING-REBUILD-2026-10-17.json. GPU source
vc06-serving-rebuild-source-v7; runtime/tests identical to CPU v5. Serving now
connects a missing numerical source to the existing explicit rebuild API with
retained artifact access and optional trusted regeneration on the model worker.
Cached embeddings work without a configured producer. Missing embeddings require
the matching pinned producer, exact normalization and exact regenerated payload.
RetainedImageArtifacts is a view over the existing files/pools, not another
history/cache. No original-admission budget means new original/grant/metadata
admission is rejected; it does not disable derived-payload integrity checks.
Strict checkpoint restore remains separate and never silently replays.

Focused15 and broad CPU879 executions /851 unique IDs pass; G0 51/51. Final
failures/errors/skips zero. Tests cover corrupt originals/embeddings/checkpoints,
missing producers, normalization/payload mismatch, active cancellation before
native work, unchanged source/controllers, rejected publication and no-work
publication retry. Source reconstruction receipts include actual cell/text/row
work, encoder receipts, the successful schedule and a SHA-256 of the captured
float32 frontier. A runtime-only omitted-cancellation mutant is detected by one
expected assertion failure; not registered G5 qualification.

Real Q4 vc06-serving-rebuild-gpu-v2 uses a159-cell prefix:110 text/control+49 image
rows. Four actual HTTP server Python lifetimes/native workers: prepare; cached
embedding reconstruction with no producer; all-derived-evicted re-encoding;
generated-history reconstruction after another complete eviction. Six actual
CLI commands report the existing recomputation notice and publish three answers
(red/blue/blue),2 consumed outputs each versus limit8. Prefix work is159/159/189
cells; subsequent suffix+output work30/30/32. Actual oracle forward totals are
189/189/221. Source snapshots/controllers remain unchanged; final controllers
match canonical greedy equations. Three real encoder processes produce49 rows
and501,780 bytes each, exit0/absent. Servers exit0 and all four native PIDs are
absent; individual native exit codes are not captured by this server harness.

Five numeric full-vector comparisons have max error0 for matching arrangements.
Three additional reconstructed-frontier SHA checks match independent fresh raw
vectors; do not count these as three additional numeric candidate comparisons.
All three fresh native references use independent CPU positions, no checkpoint
import, and exit0/absent. The prior generated frontier versus whole-history
reconstruction differs by0.9272321462631226, retained as the accepted
cross-arrangement limitation. Reconstruction does not preserve an evicted
computation. Audit duration149.570294 seconds is not a throughput measurement.

The first GPU attempt was a harness refusal: it treated write-only native tmpfs
transport as an external read. The corrected audit distinguishes writes and
rejects Python SVE reads outside managed cache/encoder staging; it is not an OS
sandbox or interception of C file opens. The isolated oracle-only embedding is
not an allowed server Python read. Failed attempt and prior sources are retained.

Known admission gap from inspection: ImageArtifacts.lease currently reads an
original image into bytes without a separate shared-RAM reservation on the
producer-free cached reconstruction path. Each file is bounded16MiB, but many
such buffers can exceed pool accounting. This must be corrected before pressure
qualification; the tiny numerical pass does not establish pool-bounded RSS.
VC06's main functional paths now exist, but admission/fault followups, VC07
controllers, VC08 combined pressure and VC09 target/performance remain. General
images/chat OFF, Q8 deferred, split GPUs and original G1-G5 unqualified.

Previous client-suffix checkpoint follows.

Private client-suffix evidence verified:
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-suffix-cli-v1/evidence.tar.gz`,
1,031,370,031 bytes /279 members, SHA-256
`688c7b2208cd2ec2b2a03bb3b414950f98f2c0c6fafeaa346e66ca11a0aeac5f`.
Every regular archive member and destination archive size/hash checked. Receipt:
VISION-SUFFIX-CLI-BACKUP-2026-10-17.json. No GitHub publication.

VC06 CLI/HTTP incremental image questions FOCUSED-PASS, 2026-10-17.
Report: VISION-SUFFIX-CLI-2026-10-17.json. Executed GPU source
vc06-suffix-client-source-v6; runtime/tests match CPU v5. Public ask/append-user
accept ordered image/text parts on compatible mixed histories. The CLI supports
repeated --image and --parts-file, obtains the upload namespace from additive
/cow/head metadata, uploads bytes and journals immutable IDs. No history download
is required. Completed schema-nine requests are validated/re-rendered from their
recorded image spans before any producer/upload admission. A new request needs
the configured producer; a completed replay does not. Pending process-owned work
gets an explicit recovery conflict rather than another encoder admission.
Input-preparation telemetry is returned separately from generation work.

Focused17 and broad CPU864 executions /836 unique IDs pass, G0 51/51. Final
failures/errors/skips zero. HTTP disconnect during encoding cancels before any
model work or branch publication. Malformed image parts now map to validation
400 before encoding. Initial absent controls, the intermediate 409 status, and
the new CLI fixture's class-name typo are retained. No registered test, equation
or tolerance changed. A runtime-only producer-first replay mutant produces one
expected error; this is not registered G5 qualification.

Real Q4 vc06-suffix-cli-gpu-v1:11 actual CLI subprocess commands, two HTTP server
Python processes and two native worker processes. Prepare P=1,097 cells/two
images, fork A/B, then each first image question consumes84+2 cells (Red/Blue).
Each next-user image question swaps to the other small image and consumes85+2
(Blue/Red); the85 includes the existing inter-turn newline. Parent payload bytes
remain unchanged. Three real encoder calls produce49/1,024/49 rows and exit0.

After the first server/native worker exits, delete three managed embeddings and
six client PNG/parts files. Start a new server at the original URL without a
producer. Two separate pending client journals replay the original ask and
append-user via CLI with recovered receipts. Their exact bodies were copied
from real completed requests to simulate missing local acknowledgments; this is
not network-drop, process-kill or power-loss injection. New text followups answer
Red/Blue, each loading151,284,240 native bytes and evaluating30 inputs+2 outputs.
No managed embedding is recreated. All six controllers match canonical greedy
equations. Both servers exit0; their native PIDs are absent, although individual
native exit codes were not retained by this server-level harness.

Eight full-vocabulary vectors are exact, max error0: four retained independent
root/first-question vectors plus four new later-turn/cold vectors from two fresh
uncached native reference processes. Each reference evaluates1,302 cells using
independent CPU positions, exits0 and is absent. This is sampled frontier
coverage, not every generated token. Each answer stops naturally at2 outputs
versus limit8. Audit campaign duration96.543743 seconds is not serving throughput.

Remaining VC06: integrate explicit all-checkpoint-evicted mixed reconstruction
into serving with actual encoder/prefix work and changed-arrangement notices.
Legacy token-only roots cannot accept their first image yet. Image controllers,
failure/pressure, target8K and performance matrix remain VC07-VC09. Q8 deferred,
split GPUs unqualified; general images and chat OFF. Original G1-G5 unqualified.

Previous worker-preparation checkpoint follows.

Private suffix-preparation archive verified:
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-suffix-preparation-v1/evidence.tar.gz`,
737,744,119 bytes / 200 members, SHA-256
`02ec05dd8941efb8e6afbfa162fbc5f3536b481360b51a71e7f412dd925d5d92`.
Every regular member and destination archive size/hash checked; receipt:
VISION-SUFFIX-PREPARATION-BACKUP-2026-10-17.json. No GitHub publication.

VC06 worker-owned image suffix preparation FOCUSED-PASS, 2026-10-17.
Source vc06-suffix-preparation-source-v5 (runtime/tests identical to CPU v4).
Report: VISION-SUFFIX-PREPARATION-2026-10-17.json. ContextCoordinator.prepare_suffix
uses the existing worker queue to prepare derived inputs while holding source,
upload and embedding leases. It creates no numerical root, history snapshot,
operation intent, branch move or durable acknowledgment. The caller submits the
result through the existing typed submit path, which binds the immutable inputs,
operation and source revision and owns publication. This is a two-stage internal
admission, not a second history. Initial/user-turn framing uses the existing
qualified boundary checks; user-turn separators are preserved.

Focused 13/13 and broad CPU 847 executions / 819 unique IDs pass; G0 51/51.
No final failures/errors/skips. Expanded race tests exposed a terminal encoder
TimeoutError being treated as an incomplete Future wait. The specific stuck
CPU child was inspected and terminated; its exit 241 and partial log are
retained, not a completed test suite. Production now distinguishes completed
errors from observation timeouts. The corrected fixture cleans up its failing
probe, and a separate runtime-only omission mutant triggers one expected test
failure. This is not registered G5 mutation qualification.

Real Q4 vc06-suffix-preparation-gpu-v1 passed six exact full-vector comparisons,
maximum error zero, in 87.312773 seconds for the audit campaign. Four vectors
use retained independent references and two use newly executed uncached native
references. P=1,097 cells; each image suffix=84 cells plus two consumed outputs
(Red/Blue, limit eight). A reuses its embedding; B is original-only at admission
and executes the real pinned CUDA encoder once: 49 rows, 501,780 bytes, expected
payload digest. Both preparation receipts report zero model forward tokens.
First worker evaluates 1,269 cells total. Parent checkpoint bytes are unchanged.

After native-worker shutdown, three managed embeddings are deleted and a new
worker opens without a producer. Both operation receipts recover and replay;
text followups yield Blue/Red, evaluating 32 cells each and loading 148,986,020
native bytes per request. New worker validates zero embedding bytes. Initial
controllers match retained uninterrupted records with stream keys rebound;
cold controllers match the canonical greedy equation. Two native workers,
one encoder and two new reference processes exit zero and are absent; maximum
active per GPU remains one. The Python driver survives the worker transition.

Remaining VC06: connect public ask/append-user/HTTP/CLI mixed suffix controls,
recover completed retries before requiring uploads/producer, and expose explicit
all-checkpoint-evicted image reconstruction with paid-work notices. No new
server-process restart, every-token, performance, peak-memory, 8K, Q8, split-GPU
or advanced image-controller qualification is claimed. General images and chat
stay OFF; VC07-VC09 and original G1-G5 qualification remain open. Private only.

Previous resolved-queue checkpoint follows.

Verified resolved-queue archive on private box-git:
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-delta-queue-v1/evidence.tar.gz`,
741,452,143 bytes / 213 members, SHA-256
`c73933691b4538463b7ad0bea3293d9609f511e7a53885011d56ac7c24616784`.
Every regular member and the destination archive bytes/hash were checked.
Receipt: VISION-DELTA-QUEUE-BACKUP-2026-10-17.json. No GitHub publication.

VC06 resolved image-delta queue/publication/recovery FOCUSED-PASS, 2026-10-17.
Source `vc06-delta-queue-source-v6`; CPU v4 has identical runtime/tests.
Report: VISION-DELTA-QUEUE-2026-10-17.json. ContextCoordinator.submit accepts
resolved InputHistory with coordinator-owned ImageArtifacts. It validates the
mixed source/profile/capacity, pins new image bytes before intent/queue, and
combines source/history/artifact ownership in one ExitStack through durable
publication. Owner/pool mismatch, invalid geometry/count, stale revision and
wrong namespace reject without forward work or a new intent. Initial scope is
local owner plus greedy; other image-controller combinations remain unqualified.

Generation descriptor schema 9 records full input spans and consumed-cell counts.
Legacy schemas remain covered. Committed validation compares complete image
identities against canonical history and receipts. Text replay uses the validated
input-span count, not span dictionary count. Completed requests recover without
an artifact owner/producer or new work. CPU fault cases cover expiry/cancellation,
failed intent writes and rejected-publication retry; no real disk-full claim.

Real Q4 `vc06-delta-queue-gpu-v2`: root 1,097 cells; actual namespaced fork;
A/B suffixes 84 cells plus two outputs each, Red/Blue. Native forward total is
1,269. Close worker, delete three managed embeddings, reopen without a producer,
then recover/replay both operations with zero additional forward work. Two text
followups through append_user answer Blue/Red and evaluate 32 new tokens each,
64 total: 30 question/separator tokens plus two outputs. The serving path adds
a required newline; the old raw core fixture used 29 inputs, a different history.
Production framing was unchanged. Two new uncached native references each
evaluate all 1,215 cells and match the cold final vectors exactly. Four root/
initial vectors match retained independent references. All six vectors have
maximum error zero. Two initial full controllers match retained API records
with stream_key rebound; cold controllers match the canonical greedy equation.
Parent disk payload is unchanged. Both COW workers and both new references exit
zero/absent; zero new encoder calls, zero native validated embedding bytes in
the new worker. Maximum active requests per GPU is one.

Focused 12, broad CPU 834 executions / 806 unique IDs, and G0 51/51 pass; zero
final failures/errors/skips. A separate CPU pad-only descriptor mutant is
detected by one expected assertion failure, not registered G5 qualification.
Retained failures include missing interfaces, a new fixture's nonexistent
pool.evict call (corrected to remove/PoolFull), and the GPU harness's incorrect
31-token expectation. No registered test, equation, tolerance or native source
changed in this slice.

Remaining VC06: prepare uploaded image suffixes on the selected worker and
connect public ask/append-user/HTTP/CLI controls to this resolved queue path.
All-checkpoint-evicted image serving reconstruction also remains. VC07-VC09,
Q8, split GPUs and original G1-G5 qualification remain open. General images
and chat stay OFF; private LAN Git only.

Previous core-delta checkpoint follows.

VC06 core typed image-delta ingestion FOCUSED-PASS, 2026-10-17. Final source
`vc06-delta-source-v5`; report VISION-INPUT-DELTA-2026-10-17.json. InputHistory
concatenates canonical spans without becoming iterable as tokens. New
BranchingModel.feed_inputs appends leased inputs to an existing mixed snapshot;
run_greedy_request also accepts a typed delta and artifact owner. Both consume
only new cells, bind the full resulting history/positions, and publish an actual
mixed child. Only new images require embedding leases, held through publication.
Actual text updates the controller; image rows do not. The new feed detaches
controller state once per batch, including when a saved policy contains the
full-vocabulary allowed-token list. Legacy text behavior remains covered.

Real Q4 `vc06-delta-gpu-v3`: a 1,097-cell/two-image P receives an 84-cell suffix
on each A/B continuation (49 image rows plus35 text/control cells). The suffixes
have identical pad-token projections/grids but different image bytes. A answers
Red, B Blue. Each has2 consumed outputs against limit8. Subsequent29-token text
questions answer Blue/Red, also2 outputs. Four independently initialized raw
native reference processes use independent CPU positions, no snapshots/caches.
Every generated frontier is checked in this bounded fixture. All34 comparisons
are exact:14 fresh repeats,14 API/fresh,2 whole-request/audit-API,2 cold/fresh
restores and2 cold/uninterrupted-API continuations. Parent GPU byte audits agree.

Each hot image feed evaluates84 cells, with36 actual COW pages and75,497,472
copied bytes (72 MiB). These are measured native deltas, not peak RAM/VRAM or a
speed claim. A new native worker restores both 1,183-cell output checkpoints
after all three managed embeddings are deleted:0 forward tokens per strict
restore,148,986,020 native loaded bytes each,0 validated embedding bytes. Each
following request evaluates only29 suffix+2 output tokens. Controllers match
the uninterrupted API run. Four references,two COW workers and three encoders
all exit zero and are verified absent; the Python campaign driver survives
the worker transition. Archived raw reference SVE fixtures are outside the
managed cache and are not read by strict restore.

Focused10,broad CPU822 executions /794 unique IDs,G0 51/51 pass; zero final
failures/errors/skips. A separate pad-flattening CPU mutant produces the one
expected assertion failure, proving the same-pad/different-image test detects
it. This is not registered G5 mutation qualification. Initial GPU numerical
checks passed before a faulty new assertion compared generated answers as
supplied inputs; the corrected assertion compares P||delta only. Earlier source
and failed result are retained. No equation, registered test or tolerance changed.

Verified private archive:
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-input-delta-v1/evidence.tar.gz`,
450,217,721 bytes /424 members, SHA-256
`6cba22c6d26adf7ca154d2d261cc8bb6b40a3603d4ae5b38551e12865df103f0`.
Every regular member and destination archive bytes/hash were checked. Receipt:
VISION-INPUT-DELTA-BACKUP-2026-10-17.json. No GitHub publication.

Remaining VC06: coordinator preparation/intents/recovery/descriptors, text
ask/append-user, HTTP and CLI must admit these typed suffixes. Existing clients
still accept images only in initial contexts. All-checkpoint-evicted image
serving reconstruction also remains. VC07 controllers,VC08 combined failures,
VC09 target/performance,Q8 and split GPUs remain open. General image capability
and chat stay OFF; original G1-G5 remain unqualified.

Previous client/server checkpoint follows.

Verified CLI/server evidence backup: private box-git
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-cli-v1/evidence.tar.gz`,
426,137,823 bytes / 245 members, SHA-256
`e122c274bbaf551959fff63d332761d748ad83a90bc33e17f4e37cf964e78cbd`.
Every regular archive member was checked; destination bytes/hash match. Receipt:
VISION-CLI-BACKUP-2026-10-17.json. No GitHub publication.

VC06 authenticated upload/CLI/process-separated serving restore FOCUSED-PASS,
2026-10-17. Executed GPU source `vc06-upload-source-v9`; broad CPU source v7
has identical production/tests. Report: VISION-CLI-2026-10-17.json. POST /cow/images
accepts bounded raw bytes with namespace and full client SHA-256; authorization,
framing, namespace and shared-pool admission precede body reading. Actual bytes
and image validity are checked before upload publication. No caller paths/URLs
are server inputs. Startup accepts an administrator-pinned --vision-config;
restore-only startup still constructs the mixed renderer without a producer.

CLI upload-image and context are available; prepare/context accept repeatable
--image or ordered --parts-file. The client validates local input structure and
file bounds, uploads bytes and journals immutable image IDs. Existing operation
IDs cannot be rebound by changing a local image. Completed journal retries need
neither a local file nor new forward work. See docs/context-cow/vision-cli.md.

Real Q4 `vc06-cli-gpu-v2` executes eight actual CLI subprocesses through
authenticated HTTP. Two images prepare1,097 cells; forked questions answer
Red/Blue with26 suffix+2 output tokens each. Both server Python and native
inference exit before a new server starts without producer configuration. Both
managed embeddings are deleted. Existing-answer replay succeeds; a third fork
answers Red using only28 new forward tokens and146,792,252 native loaded bytes.
Four full prefix/final vectors match retained independent uncached references
exactly; three full controllers match the prior uninterrupted API run with only
stream_key rebound to each operation. Parent payload is unchanged. Both Python
servers and both encoders exit zero; both native processes are verified absent.
Individual native exit codes were not retained by this server-level probe.
Maximum active requests per GPU is one.

Focused23 pass; broad CPU812 executions /784 unique IDs pass; G0 51/51. No final
failures/errors/skips. Earlier failures are retained: absent interfaces; fixture
property/metadata/signature errors; omitted pinned grammar dependency path; and
a probe assumption that nonstreaming CLI receipts use stdout instead of their
existing stderr format. The collector also initially miscounted eight commands
as nine; it now verifies their exact sequence without changing measurements.

This is bounded greedy client delivery, not complete VC06. New image-bearing
suffixes and all-checkpoints-evicted image serving reconstruction remain to be
implemented. Real-GPU lost-ack injection, image controllers (VC07), combined
failure/pressure (VC08), target/performance (VC09), Q8 and split GPUs remain open.
Four retained-reference vectors are not a new every-token oracle campaign;
answers stop naturally at2 versus limit8. General health images stays OFF, no
image GUI controls, chat OFF. Original G1-G5 remain unqualified.

Previous typed-client checkpoint follows.

Verified typed-client evidence backup: private box-git
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-text-flow-v1/evidence.tar.gz`,
429,875,287 bytes / 233 members, SHA-256
`4875d00f2cdbac77b7706323d4d2f528a6b8c5ff75d2ff64b572ffd8b412a4ae`.
See VISION-TEXT-FLOW-BACKUP-2026-10-17.json. Every regular archived member was
sequentially checked; destination bytes/hash match. No GitHub publication.

VC06 typed text-adapter/workspace continuation FOCUSED-PASS,2026-10-17. Source
`vc06-text-source-v10`; report VISION-TEXT-FLOW-2026-10-17.json. Mixed prepare,
answer, context-only ask, active resume, next user after EOS and unchanged
answer retry retain InputHistory. The mixed renderer stays distinct from legacy
text; legacy prompt encoder/renderer/server/frontend sources are unchanged.
Workspace history/graph use canonical cell offsets and extract only actual
generated text. image_inputs reports canonical placements separately, without
guessing per-message image ownership from display placeholders.

Final real Q4 `vc06-text-gpu-v2` prepares the same1,097-cell/two-image root,
forks questions through the text adapter and returns Red/Blue. After native
worker restart with no producer configured and both managed SVE files actually
deleted, a third fork returns Red using disk computation restore. It evaluates
only26 suffix+2 output tokens, loads146,792,252 native file bytes and validates
zero image embedding bytes. Four prefix/final comparisons to retained independent
uncached native references have zero error; all three full controller records
match the prior uninterrupted API run, rebinding only C's stream identity.
All four children (two encoders/two model workers) exit normally. Python stays
alive. This is not HTTP/CLI, new-Python restart or every-token qualification.

Focused13 pass; broad CPU789 executions /761 unique IDs pass; G0 51/51. No final
failures/errors/skips. Newly isolated malformed-provider tests found real adapter
gaps: without presentation, output after EOS or beyond max_steps could previously
be published. Both now fail before capture/publication; valid GPU output remains
exact. No malformed normal-GPU output was observed. Initial fixture setup leaked
CPU worker threads on constructor failure; its exact process was stopped, cleanup
registration fixed, and the terminal red rerun retained. The new fixture's own
post-EOS emission was also corrected to match native behavior, then preserved as
a separate deliberately malformed-provider regression.

Remaining: HTTP startup/upload/CLI wiring, image-bearing suffixes on existing
contexts, server all-checkpoints-evicted recovery, and VC07-VC09. Image capability
stays OFF, chat OFF,Q8 deferred; original G1-G5 remain unqualified.

Previous production-preparer checkpoint follows.

VC06 production encoder/preparer and original-upload admission FOCUSED-PASS,
2026-10-17. Executed source `vc06-worker-input-source-v13`; report
VISION-PRODUCTION-PREPARER-2026-10-17.json. New CowNativeVisionEncoder pins actual
executable/projector/model metadata, accounts staging in the shared pools,
validates complete protocol/SVE output and reaps the child on failure/cancel/
timeout. It has no independent embedding cache. CowVisionPreparer connects it
to the real normalizer/renderer and existing ImageArtifacts on the GPU worker.

Original uploads now have checksum-checked namespace grants and expiry. These
are artifact ownership metadata, not another history. An admission hook pins
authorized originals before an intent is written, through queueing, encoding
and durable publication. Changed/forged presentation or wrong namespace fails
before encoding. Queued inputs survive expiry/GC; cancellation releases them.
The coordinator's existing background expiry also collects unused upload grants;
canonical mixed history retains originals independently. Derived embeddings may
still expire. Original/grant capacity remains the explicit retained-input budget.

Real Q4 `vc06-production-preparer-gpu-v3` passed four full-vector comparisons
against two new uncached native references, plus an additional byte check of
the reused B root. Maximum error0. The new rendered two-image root has1,097
cells (1,073 image rows); first root evaluates1,097, identical second work ID
evaluates0 and invokes no encoder. Each question adds26 tokens and naturally
stops after2 output tokens (one color plus im_end), versus limit8. Answers are
Red/Blue; references choose identical tokens. Each request evaluates28 tokens;
the parent's saved payload remains unchanged. New worker recovers both root
receipts with0 total forward work. Two encoder and four model/reference children
exit normally. Python driver remains alive; this is not a new-Python restart.

Final focused40 pass; broad CPU704 executions /691 unique IDs pass; G0 51/51.
No final failures/errors/skips. Retained red evidence includes absent interfaces,
missing admission, fast-exit stderr overflow and dangling-grant-symlink repair;
fixes preserve assertions/tolerances. Earlier GPU runs passed numerically; final
v3 also includes matching question display annotations and symlink rejection.
Reservations are extents, not measured peak RSS/VRAM. No every-token oracle,
new full-controller equality, HTTP/CLI/workspace image delivery, Q8 or original
G1-G5 promotion. Actual serving image capability remains OFF, chat OFF.

Verified private archive:
`box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-production-preparer-v1/evidence.tar.gz`,
463,094,309 bytes /310 members,SHA-256
`30b1c18e1ff7144ee44602b2ca1d890f84d25d1dc77e4508f31af9c1d6d979d2`.
See VISION-PRODUCTION-PREPARER-BACKUP-2026-10-17.json. No GitHub publication.

Previous input-component checkpoint follows.

VC06 input/renderer and single-grid encoder components FOCUSED-PASS, 2026-10-17.
Source `vc06-preparer-source-v6`; native encoder build source v2 has identical
C++/header/probe files. Report: VISION-CLIENT-INPUTS-2026-10-17.json. The new
opt-in serve.cow_vision module validates PNG/JPEG bytes, decoded pixel limits,
animation and truncation, applies EXIF orientation deterministically, and binds
normalizer code/runtime/limits. Its mixed renderer accepts ordered text and
immutable image IDs, uses the existing literal protection, and substitutes only
verified template slots. Mixed renderer identity is separate from legacy text.
No legacy text rendering source or coordinator behavior changed in this ticket.

The actual encoder previously retained only the last image chunk from mtmd.
It now rejects multiple/absent image chunks before encoding; a compiled helper
mutant that silently keeps the last chunk is detected by all three adversarial
subtests. These chunk kinds are synthetic C++ fixtures, not a real multi-chunk
model. The CUDA encoder was rebuilt against pinned existing static libraries.
New ELF SHA-256:1594ba86fc2709034b769010413e8407cd85a261f26c7be5afd506bca808cb1d.
Four fresh encoder processes on llm-60 GPU0 reproduce the complete prior SVE
bytes exactly for 49-row and1,024-row images. Real Q4 tokenizer rendering passes
ordered/swapped/repeated placement and literal-marker cases; six no-image token
comparisons match the existing text encoder exactly. No new model inference or
logit comparisons ran in this component ticket.

Final focused Python15 and native selector3 pass. Broad CPU679 executions /
666 unique IDs pass, G0 51/51; zero final failures/errors/skips. Red identity
coverage caught an initial mixed/legacy renderer alias and the correction passed.
An initial build-discovery refusal (root target absent from compile_commands)
is retained; the successful build uses Ninja's actual compile/link commands.
CUDA only: HIP/SYCL/Windows encoder builds remain untested. Image capability
stays OFF. Production encoder/preparer wiring, upload ownership/leases,
CLI/authenticated HTTP/workspace delivery and VC07-VC09 remain outstanding.

Verified private evidence:
`box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-client-inputs-v1/evidence.tar.gz`,
98,374,040 bytes /231 members,SHA-256
`59a1ae3fcbd9379b89f734a73cd43c0264bc82ef1461c20149f42d486c2b505b`.
See VISION-CLIENT-INPUTS-BACKUP-2026-10-17.json. No GitHub publication.

Previous worker-root checkpoint follows.

VC06 worker-owned initial root preparation subphase FOCUSED-PASS, 2026-10-17.
Executed runtime source `vc06-root-source-v6`; broad CPU source v5 has identical
production files. Report: VISION-WORKER-ROOT-2026-10-17.json. New prepare_root
binds a detached bounded request and pinned preparer identity before queueing;
the selected model worker enters the trusted preparation context. Its CPU/file
leases and request reservation survive through durable publication. Failed-save
retry retains typed mixed inputs and publishes the original bytes without
encoding or model computation. Completed-operation replay needs neither
preparation nor a request reservation. No persisted history/checkpoint format
or legacy text signature changed.

Real Q4 fixed-fixture canary `vc06-root-gpu-v1`: the first root runs two actual
encoder processes, reproduces pinned 7x7/32x32 embeddings and evaluates 2,097
context cells. A different work/branch ID for the identical root performs zero
forward tokens and no further encoding. Both 64-token questions produce 16
outputs with exactly 80 forward tokens each. Four root/final vectors match
retained references at zero error; the collector additionally verifies both
root vectors against the uncached reference prefix bytes. Full controllers
match with the operation stream identity rebound. All four child processes
exit normally. Reopened native worker recovers both root receipts with zero
cumulative forward work and no preparer call; Python stays alive.

Focused tests 15/15; broad CPU 650 executions / 637 unique IDs; legacy text
HTTP 39; standalone token-prefix 6; G0 51/51. Final runs have no failures,
errors or skips. Retained red evidence includes missing interface, premature
lease release, typed-root recovery and malformed preparation receipts being
validated after computation; each was corrected without weakening assertions.
This is not the production upload/normalization/rendering path or complete
CLI/HTTP image delivery. Those remain the next VC06 work; image capability
stays OFF, chat OFF, Q8 deferred and original G1-G5 unqualified. The canary
is not a serving benchmark, every-frontier campaign or peak-memory profile.

Raw evidence verified on private box-git:
`/srv/data/git/private_context_cow.evidence/20261017-cow-vision-worker-root-v1/evidence.tar.gz`,
511,978,991 bytes / 168 members, SHA-256
`7930cbde5f93dd56b190d640b6435701ba1e883618190f0c5269635baa9e6158`.
See VISION-WORKER-ROOT-BACKUP-2026-10-17.json. No GitHub publication.

Previous retained-root coordinator checkpoint follows.

VC06 typed coordinator/token-adapter continuation subphase FOCUSED-PASS,
2026-10-17. Existing canonical image prefixes now survive source reads, exact
suffix admission, generation intents, committed-request validation, receipt
recovery and typed retry/rewind without flattening image rows. Mixed generation
descriptor schema eight binds the full source input kind/digest. Existing text
descriptor versions remain unchanged. This first serving integration accepts
greedy text continuations; raw uploads and image-root preparation remain open.

Real Q4 canary: the retained 2,097-cell/two-image prefix served A/B through the
coordinator and token adapter. Each question added 64 text tokens and generated
16 outputs, performing exactly 80 actual forward tokens. Both final full-vocab
vectors were byte-identical to retained independent medium references, maximum
error zero. Both full controller records agreed after binding the operation's
stream key. This canary reused prior references and checked two final vectors;
it does not establish new every-frontier or long-context qualification.

The first native worker exited. A new worker replayed both durable operations
without generation: cumulative native forward work remained zero. The Python
driver stayed alive; this is native-worker restart and coordinator reopening,
not a new Python-process experiment. Test-only guards enforced owner-thread
native IPC/close, with final counters read on that worker. Both processes exited
normally. The earlier numerically passing canary used idle driver-thread stats
queries and is retained as weaker ownership evidence.

CPU regressions passed 635 executions / 622 unique IDs; focused 55; existing text
HTTP 39; standalone token-prefix import/tests without API PYTHONPATH 6; G0 51/51.
Final runs have no failures/errors/skips. Nine new CPU methods cover mixed
requests, identity substitution, stale revisions, fork/retry, reopened lost-ack
recovery and descriptor corruption. A sampled-policy injection into the new
greedy descriptor first passed incorrectly; the reader now rejects it.

Expanded adapter tests exposed six pre-existing stub errors, reproduced on the
pre-change source. SyntheticCoordinator now delegates to the real _intent_locked
helper, with all existing assertions unchanged. A new fixture also initially
confused the schema-one display request with its schema-three consumed binding;
it now checks both correct fields. All failing attempts are retained.

Executed source: `vc06-coordinator-source-v7`; CPU production source matches
`vc06-coordinator-source-v5`. Native build remains `vc05-native-build-v1`.
See VISION-CLIENT-COORDINATOR-2026-10-17.json. Raw evidence is backed up and
verified at
`box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-client-coordinator-v1/evidence.tar.gz`:
1,362,945,367 bytes / 454 members. See VISION-CLIENT-COORDINATOR-BACKUP-2026-10-17.json.
CLI/HTTP image content, trusted encoder jobs/root admission, workspace/renderer
views, advanced image controllers and broader failure/8K/performance work remain.
Images stay disabled. No original G1-G5 promotion; Q8 deferred, chat OFF.

Previous image-binding prerequisite follows.

VC06 image-aware presentation-binding prerequisite FOCUSED-PASS, 2026-10-17.
This ticket is CPU/control-plane only; no new GPU or image CLI/HTTP claim.
Schema-three presentation bindings now retain the complete canonical mixed
input digest. Source/span counts measure consumed model cells, including image
rows. Generated output must contain actual text. InputHistory remains a detached
view of the same Store ancestry; its new segment reader refuses partial images.
Existing text descriptors keep schema one/two and their token digest format.

Eleven new tests cover root/answer/initial-question binding, image-identity
substitution despite identical pad IDs, lossy legacy-token binding rejection,
output/image separation, namespace/digest rejection, real Store publication and
reopening, segment boundaries and an invalid root seed. The seed test first
failed: a mixed root factory could silently omit a generation seed. Roots now
reject that request explicitly. The initial combined test command also named a
nonexistent test module; its import failure is retained, and corrected commands
name only actual modules. No tests, reference equations or tolerances were weakened.

Final broad regression: 607 executions / 594 unique IDs; focused: 37 passed;
G0: 51/51; no final failures/errors/skips. Separate old/new Python processes
produced byte-identical legacy root, greedy-turn and seeded-turn descriptors:
three bindings, 1,694 bytes, SHA-256
`1cf16fe134080df4b2f58a17711affc0fd042df1208f42ec7eb634005dfc81a0`.
Executed source: `vc06-binding-source-v4`, under the existing llm-60 artifact
base. See VISION-CLIENT-BINDINGS-2026-10-17.json.

Raw evidence is privately backed up and verified at
`box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-client-bindings-v1/evidence.tar.gz`:
136,388 bytes / 149 members. Checksum: VISION-CLIENT-BINDINGS-BACKUP-2026-10-17.json.
Next implement coordinator admission/retry with typed mixed histories, then
serialized encoder preparation and CLI/authenticated HTTP image requests.
Current coordinator/text adapter/workspace readers still reject mixed histories;
image capability stays disabled. No current-source GPU qualification, image
controller qualification or original G1-G5 promotion. Chat stays OFF; Q8 deferred.

Previous medium GPU checkpoint follows.

VC04/VC05 medium two-image Q4 subphase FOCUSED-PASS, 2026-10-17.
The final campaign passed 121 byte-identical full-vocabulary comparisons with
maximum error zero and three exact controller comparisons. It checked every
generated frontier, including the continuation after a four-token checkpoint
was restored in a new Python/native process. Both branches generated 16 tokens.
All seven inference workers exited normally. Four fresh encoder processes
reproduced both accepted payloads exactly before model execution.

The fixture contains 1,024 text/control tokens plus 1,073 image rows: 2,097
consumed cells, with 7x7 and 32x32 image grids. Observed native batches were
512/512/512/512/49. The large image crossed batch boundaries at cells 1,536 and
2,048 and a physical K-cache page boundary at 2,048. Native audits report a
four-cell QSA page and one occupied tail cell. Each 64-token suffix performed
exactly 64 forward cells, with 36 actual COW-page copies totaling 75,497,472
bytes; this counter excludes other state-copy costs. Parent audits read
244,894,164 bytes each and remained identical after siblings and grid switching.

Switching to a one-image state and back restored the two-image frontier with
zero prefix work. Actual suffix computation after the switch remained exact.
Disk restores also performed zero saved-prefix forward work, with embedding
copies removed and encoder/image/SVE access forbidden in the resume workers.
Observed restore times were 0.5113 s and 0.6685 s, excluding startup, with a
permitted warm filesystem cache. These are audit observations, not serving TPS.

Broad CPU regression: 596 executions / 583 unique IDs, no failures/errors/skips;
G0 51/51. New fixture/read-guard checks: 13 passed, including a retained red
missing-module test. The initial encoder fixture hit its minimum question-token
length assertion; longer real question text fixed preparation. No model failure
or tolerance adjustment was involved. An earlier 110-comparison GPU campaign
is retained as weaker evidence: its generated restart checked only final logits.
The final runner adds all intermediate restored-generation frontiers and direct
suffix COW/work counters. No production backend/native implementation changed.

Executed source: `vc04-medium-source-v5`; unchanged native build:
`vc05-native-build-v1`; final GPU campaign: `vc04-medium-gpu-v2`, under the
established llm-60 artifact base. See VISION-MEDIUM-2026-10-17.json.
Raw evidence is backed up and verified at
`box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-medium-v1/evidence.tar.gz`:
996,763,128 bytes, 812 members, SHA-256
`e0904a459c5639e89e8aa0c0942eba6511309237534309a52446e517c8e01b6d`.
See VISION-MEDIUM-BACKUP-2026-10-17.json. Code/results remain private LAN only.

Next integration is VC06's real CLI/authenticated HTTP image flow. Keep images
disabled in capability reporting until that path passes. Two-image all-evicted
reconstruction, swapped/repeated/EXIF fixtures, 8K qualification, advanced image
controllers and full failure/capacity/performance campaigns remain outstanding.
Q8 remains deferred, chat remains OFF, and original G1-G5 status is unchanged.

Previous tiny reconstruction milestone follows.

VC05 VC-015 tiny image reconstruction subphase passed its real Q4 campaign,
2026-10-17. After removing actual native checkpoint files and the final managed
embedding copy, new workers re-encoded the retained original image and explicitly
recomputed the model history. The campaign passed 58 byte-identical full-logit
comparisons against independently initialized matching-arrangement references.
Maximum error was zero. All four real encoder and eight inference processes
exited normally. The fixture remains one 7x7 image: a 177-cell prefix, two
21-token questions and eight outputs each; generated-boundary reconstruction
consumed the complete 202-cell history and generated another eight outputs.

`rebuild_materialization(snapshot, artifacts=..., reencode=...)` now supports
canonical mixed histories. It leases and validates artifacts before native work,
requires exact expected normalization/embedding identities, and reports actual
model work plus callback/source information. Receipts explicitly say
`source_kind=recomputed-history`, `prior_computation_preserved=False` and
`durable=False`. Rebuilding leaves canonical history, branch references and
controller records unchanged. Strict restore still fails without a checkpoint;
it never calls this operation implicitly. A deliberately altered re-encoding
was rejected before model work and without publishing an embedding.

Prefix reconstruction evaluated exactly 177 cells; generated-boundary
reconstruction evaluated exactly 202. The latter used one new full-history
batch and differed from the historical batch arrangement by 0.7458227127790451
maximum logit error. This retained observation is outside the accepted
matching-arrangement exactness promise. Its own two independent references
were byte-identical to reconstruction at every checked frontier.

Broad CPU regression: 588 executions / 575 unique IDs, no failures/errors/skips. Focused rebuild
and audit tests: 15 passed. G0: 51/51. The new campaign retained two harness
failures: a missing backend import and an audit hook that confused fresh scratch
writes with reads of old embeddings. The guard now distinguishes read/write
flags, with five focused regression tests. No numerical reference or tolerance
was changed. Executed source: `vc05-rebuild-source-v6`; unchanged native build:
`vc05-native-build-v1`, under the established llm-60 vision artifact base.
The combined-source strict restart regression also passed 62 exact frontier and
three controller comparisons, including prefix/generated-boundary new-process
restore with zero prefix work. All seven worker stages exited normally.
Machine-readable report: VISION-REBUILD-VC015-2026-10-17.json.

Private raw evidence is SHA-256 verified at
`box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-rebuild-v1/evidence.tar.gz`.
The 668,208,105-byte archive has 775 individually verified members. Its matching
destination checksum is in VISION-REBUILD-BACKUP-2026-10-17.json. No GitHub push.

Still outstanding: medium two-image/different-grid and native-batch/page-boundary
fixtures, 8K qualification, CLI/HTTP integration, advanced image controllers and
integrated failure/capacity/performance campaigns. Encoder/inference scheduling
is serialized by the trusted test harness; production scheduling is not qualified.
Q8 stays deferred, chat stays OFF, and original G1-G5 qualification is unchanged.

Previous durable-restart milestone follows.

VC05 VC-013/014 tiny image durable-resume subphase FOCUSED-PASS, 2026-10-17.
The final Q4 campaign on llm-60/GPU=[0] saved the image prefix and a boundary
after four consumed generated tokens, stopped Python and native processes, and
restored in new processes. It passed 62 byte-identical full-vocabulary logit
comparisons and three exact controller comparisons. Maximum logit error was zero.
Both strict restores performed zero prefix forward work. The store's only SVE
copy was removed; resume workers refused image/SVE reads and extra subprocesses,
and native embedding-read counters stayed zero.

The fixture is 128 text/control tokens plus 49 image rows (7x7), two different
21-token questions and eight generated tokens per question. Every generated
frontier was checked. This uses the existing native session serializer, compact
image keys and schema-four outer manifests binding full inputs, positions and
ordered execution receipts. Native vision protocol is now v3. Original retained
images/metadata and canonical Store schema-two histories remain authoritative.

The updated regression suite passed 573 executions / 560 unique IDs; G0 passed
51/51. The old/new text-only control passed 12 exact comparisons, including
disk restore followed by real suffix computation. The cold-position omission
mutant was detected at the next suffix frontier (maximum error 2.468079090118408),
although its copied saved frontier was exact. Three malformed native metadata
controls rejected without execution/device/state-counter changes.

The two strict restores took 0.4074 s and 0.5533 s, excluding engine/model
startup, and loaded actual native files of 122,765,516 and 123,392,304 bytes.
Filesystem cache warmth was permitted; no OS page-cache flush was performed.
These are two diagnostic observations, not a throughput or cold-storage benchmark.

A negative receipt test found that an incorrect consumed-count acknowledgment after native
load did not invalidate mixed execution. That path is fixed, its focused test
passes, and the complete tiny GPU campaign was rerun against the corrected source.
Source: `vc05-disk-source-v9`; native build: `vc05-native-build-v1`, under the
established llm-60 vision artifact base. See VISION-DURABLE-RESTART-2026-10-17.json.

Private evidence backup verified at
`box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-durable-restart-v1/evidence.tar.gz`.
The 1,589,210,285-byte archive has 804 verified members; its SHA-256 and matching
destination receipt are in VISION-DURABLE-RESTART-BACKUP-2026-10-17.json.

Retained failures include the original unsupported native image write and the
old manifest reader's schema/position rejection. The new harness initially
compared dynamic page-owner counts as immutable content: the two 194,554,724-byte
audits had identical complete hashes, while owners correctly changed from two
to one. It now records ownership separately and checks exact saved byte hashes.
A native rejection fixture also initially treated small CPU allocator changes
as GPU/state mutation; that finding is retained separately from numerical results.

VC-015 mixed-history reconstruction after all numerical checkpoints and embeddings
are evicted remains unimplemented. Medium/target image fixtures, different grids,
advanced image controllers, CLI/HTTP, integrated pressure/crash and performance
qualification remain outstanding. Greedy-only tiny restart does not complete
VC05, VC09 or cumulative G1-G5. Q8 remains deferred; chat remains OFF.

Previous canonical hot-API milestone follows.

VC03/VC04 canonical image API subphase FOCUSED-PASS, 2026-10-17. The Python
BranchingModel and StrataBackend now consume explicit canonical mixed spans,
publish image-aware execution receipts and restore hot snapshots only after
checking their input and position bindings. Existing schema-one text histories
retain their IDs and legacy receipt format. InputHistory is a detached read
view of Store ancestry, not another persisted history. Native flattened IDs
are an explicit transport projection and cannot identify an image prefix.

The new Q4/GPU=[0] campaign passed 42 byte-identical full-vocabulary comparisons
with maximum logit error zero: two independently initialized references per
question, API A/B suffix and eight-output frontiers, retry after four consumed
outputs, and the native resident greedy request. Five native processes exited
normally. Exact-root reuse and hot materialization added zero prefix forward
work. The 177-cell prefix contains 128 text/control tokens and 49 image rows;
each question adds 21 text tokens. The already measured SVE fixture was imported;
this campaign did not launch an image encoder or qualify a new preprocessing path.

Parent audits each read 194,554,724 actual bytes and remained identical. The
complete diagnostic sequence performed 268 forward cells (240 Prefill and 28
generated consumptions), 24 captures and 46 restores, with 1,736,441,856 copied
page bytes. These counts include per-token snapshots, frontier checks and replay;
they are not serving-speed measurements. Peak process RSS/VRAM was not sampled.

The current test union passed 606 executions / 558 unique IDs: the 553-test
regression run, 21 native-layout/protocol checks, and 32 focused checks after the
error-path fix. No failures/errors/skips in those final runs; G0 passed 51/51.
The old/new default text control passed six exact comparisons. A compiled
test-only mutant that omitted image-payload identity from the native digest
was detected by three of four independent byte-encoding cases.

Retained failures: initial missing mixed-history import; six API construction
errors before positional-contract overrides were connected; one negative test
showing a bad completed-work receipt did not invalidate the connection. That
last error path now invalidates mixed execution and the real GPU campaign was
rerun successfully. Two evidence-collector attempts failed on multiline unittest
output parsing; the corrected collector counts all test starts and requires a
complete zero-skip OK trailer. No model tests or tolerances were relaxed.

Report: VISION-CANONICAL-API-2026-10-17.json. Source on llm-60:
`vc04-api-source-v7`; native build: `vc04-api-native-build-v1`; final numerical
result: `vc04-api-gpu-v2/result.json`, all under the established vision artifact
base. COW binary SHA-256:
`f7125817e2deb19ab2f4347084af577af65cdadcb923d9e749745d295b68e05c`.

Private raw backup verified: `box-git:/srv/data/git/private_context_cow.evidence/20261017-cow-vision-canonical-api-v1/evidence.tar.gz`.
The 195,858,404-byte archive was verified member by member and after transfer;
see VISION-CANONICAL-API-BACKUP-2026-10-17.json. No GitHub publication.

Image disk/host serialization and process restart remain unimplemented. Advanced
image samplers/GBNF, additional image grids/order, native-batch crossing,
integrated capacity/failure cases and CLI/HTTP delivery remain outstanding.
The new profile is `identical-mixed-native-operators-v1`, with native vision
protocol v2; it does not reinterpret an old text checkpoint. No images capability
is enabled in serving. Q8, HIP/SYCL/Windows and multi-GPU vision are unqualified.
This is neither complete VC04 nor cumulative G1-G5 qualification. Chat stays OFF.

Previous native-only milestone follows.

VC04 native hot image snapshot subphase FOCUSED-PASS, 2026-10-17. BranchSession
now owns immutable image placement/digest metadata with each saved numerical
state and installs its M-RoPE table on activation. One image prefix can be
captured once and used for two different questions; returning from a text-only
branch reinstalls image positions before the next forward. Cold image file and
host-cache operations still reject explicitly. Canonical API binding is pending.

Q4/GPU=[0] on llm-60: 63 exact full-vocabulary comparisons, maximum error zero.
The seven-process campaign used one COW process and two independent fresh raw
references for each image question and the text control. It checked eight
consumed outputs per question, restore after four consumed outputs, replay,
text/image switching with actual continuation, and stale-handle rejection.
All four hot restores added zero native forward tokens through frontier reads.
The SUT performed exactly 453 forward cells: 425 Prefill and 28 generated-token
consumptions. This includes deliberately repeated suffixes and the text control;
the 177-cell image prefix itself was computed once in the COW process.

Four parent audits each read 194,554,724 bytes, including saved native state,
IDs, logits and image placement/digest metadata; all hashes stayed identical
after both siblings and subsequent switching. The prefix has 128 text/control
cells plus 49 image rows and ends in a partial four-cell logical QSA page.
The measured 528,482,304 copied page bytes span the complete diagnostic
sequence; they are not a per-request cost or a performance comparison.

The test-only mutant restored KV but omitted position activation. After a
text-to-image switch, its next suffix frontier differed by 2.468079090118408
maximum absolute logit error and the strengthened test rejected it. Reading
saved logits alone would miss this error; the earlier 54-comparison run is
retained with that coverage limitation. No reference equations or tolerances
changed. This detection does not imply the normal backend has that defect.

The rebuilt real-CUDA sparse-prefix regression passed 63 checks (no model
forward in that unit fixture). Old/new default text execution passed six exact
frontier comparisons with vision disabled. CPU regression: 535 executions /
522 unique IDs in 66.672 seconds, no failures/errors/skips; G0 51/51. The first
core-regression build helper failed before compilation on a receipt field name;
the corrected helper and original failure are retained. The initial real-GPU
RED failed at the old ingest-only driver's refusal to capture image state.

Reports: VISION-HOT-BRANCHES-VC04-2026-10-17.json and
VISION-HOT-BRANCHES-BACKUP-2026-10-17.json. They retain exact source/build
fingerprints, native counters, all frontiers, process exits and private backup
verification. Numerical validation is on one real PNG embedding and one grid.
Different-grid branches, multiple images, image rows crossing native batch
boundaries, full sibling-byte audits, image-aware controller/restart tests and
the canonical CLI/HTTP path remain. This is not complete VC04 or cumulative
G1-G5 qualification. All inference workers exited; chat stays OFF; Q8 deferred.

Earlier native ingestion checkpoint follows.

VC03 native image-ingestion subphase FOCUSED-PASS, 2026-10-17. The private
CUDA driver now validates full-digest SVE1 payloads, substitutes image rows in
fast Prefill and installs the independently checked M-RoPE position plan.
Q4/GPU=[0] on llm-60 passed 52 exact full-vocabulary frontier comparisons:
26 fresh-repeat and 26 COW-versus-fresh comparisons. A separate old/new native
text control passed six comparisons, including literal image-pad IDs and text
snapshot restore with zero added forward work. All positive maximum logit
errors were zero. This is native ingestion evidence, not image checkpoint reuse.

Each image case used 128 text/control cells plus 49 image rows (177 total).
The forced four-token suffix case stopped after one consumed EOS; the natural
left/right questions each used 21 suffix tokens and produced eight consumed
outputs. Their descriptions were unfinished at the imposed eight-token limit.
The six processes in each campaign initialized independently and imported no
checkpoints. A separate raw reference owns no BranchSession/conversation cache
and receives position bytes from the independent CPU oracle. It shares payload
admission and model kernels with the tested driver.

The deliberate GPU mutant skipped the actual position-table upload while
retaining apparently correct metadata. The numerical comparison detected it:
maximum absolute error 2.441615104675293. This is an ingestion mutant; the
required restored-KV/missing-position-binding mutant remains outstanding.
Corrupt payload admission failed before any native forward work. Unsupported
image capture/restore/park/write/load operations explicitly reject.

CPU: 18 focused methods passed; the expanded regression passed 535 executions
/ 522 unique IDs in 66.132 seconds, with no failures/errors/skips. G0 passed
51/51. Initial CPU RED was a missing-header setup error with zero completed
methods. Native RED demonstrated the old binary's missing image-ingest command,
not an engine crash. All successful campaign processes exited normally.

See VISION-NATIVE-INGEST-VC03-2026-10-17.json for source/build hashes, complete
test IDs, native work/timing/memory observations and raw-vector comparisons;
VISION-NATIVE-INGEST-BACKUP-2026-10-17.json records the private raw backup.
The full fingerprint audit rehashed 49 pinned files / 114,529,486,548 bytes.
The new CUDA binaries reuse verified pinned link inputs; this is not a fresh
whole-tree CUDA/HIP/SYCL build or a throughput qualification.

Remaining core work: canonical mixed-input backend/receipt binding, native
image snapshot keys and branch position activation, then strict disk restore
without embeddings/encoder. CLI/HTTP, image controllers and failure fixtures
can develop in separate branches against the shared contract; integrated GPU
acceptance waits for those dependencies. No new worker branches have started.
Images remain unadvertised in serving; VC04-VC09 and cumulative G1-G5 remain
unqualified. Chat stays OFF and Q8 remains deferred.

Earlier CPU-only checkpoint follows; its limitations describe that checkpoint.

VC03 / VC007 CPU position-layout subphase FOCUSED-PASS, 2026-10-17. Twelve
compiled C++ tests passed on llm-60, including 64 seeded mixed histories checked
against an independent Python position oracle. Coordinates and SHA-256 position
digests matched exactly. Tests cover rectangular grids, following-text cursors,
explicit row placement, literal pad IDs, metadata-only reconstruction, invalid
dimensions/placements and incomplete public image boundaries. The deliberate
wrong-cursor mutant produced 10 instead of 7 and was detected. This is not the
later restored-KV/wrong-M-RoPE GPU mutant.

Expanded regressions: 529 executions / 516 unique IDs, 65.440 seconds, zero
failures/errors/skips; G0 51/51. Initial RED was a missing-header compilation
failure in class setup: one error, zero methods completed. See
VISION-NATIVE-LAYOUT-VC03-2026-10-17.json. The normal CPU probe and all raw
logs/source overlays have a verified private backup of 89,476 bytes, SHA-256
e4686c9ff57f335c72ccd6b2e0141651df5006d7ab68776e13cb6d19c38bd696.

The new helper is not yet wired into the generated inference driver. No new GPU
forward, image-aware KV restore, model-logit comparison or speed result is
claimed. Full VC03 parity, VC04-VC09 integration and cumulative G1-G5 remain
unqualified. GPU is idle; chat remains OFF; Q8 remains deferred. After the
reported brief power interruption, llm-60 was reachable with 14 days' uptime
and the preceding commit matched private box-git. That was a continuity check,
not a power-loss durability experiment.

VC02 retained-input/re-encoding subphase FOCUSED-PASS, 2026-10-17. Three separate
Python workers exercised the real CUDA encoder artifact path on llm-60: encode
and retain; reopen from disk without starting an encoder; evict every embedding
copy, then re-encode the retained original in a fresh encoder process. Both
encoder processes and all three workers exited zero and were observed absent.
Complete byte readback compared 501,780 bytes / 125,440 float values exactly,
encoder max absolute error 0. One 224x224 PNG, 49 rows, width 2560. This is image
artifact recovery, not KV restore, model continuation or a model-logit test.

Thirteen focused artifact tests and the expanded union of 517 executions /
504 unique IDs passed, zero failures/errors/skips; G0 51/51. Tests cover capacity
refusal, publication failure/retry, owner restrictions, retained originals,
active admission versus GC, process restart, and rejected regeneration that
leaves history/branch unchanged. Deliberate mutants skipping the expected
regenerated digest and other processes' disk pins were both detected. See
VISION-ARTIFACT-RECOVERY-VC02-2026-10-17.json.

Verified private raw backup: 1,501,692 bytes, SHA-256
7fb8820a48c90c5e0079e4a28f3353265eabc7a3ff666774623fccf82776d35d.
See VISION-ARTIFACT-RECOVERY-BACKUP-2026-10-17.json. The expiry policy clock was
advanced by 1,801 seconds; this was not a wall-clock soak. Format/namespace checks
at the HTTP boundary, native image ingestion/M-RoPE, COW restart and the combined
vision qualification campaign remain outstanding. Images remain unadvertised.

VC02 shared-disk subphase FOCUSED-PASS, 2026-10-17: SVE embedding files now join
checkpoint manifests in one capacity/LRU/idle collector. The existing global
digest reservations protect active embedding reads/publications across pool
instances and processes; process death releases the pin. Five new tests failed
before the extension; all 31 focused disk/lease/idle checks passed afterward.
G0 passed 51/51. See VISION-SHARED-DISK-VC02-2026-10-17.json. This is filesystem
accounting and lease evidence, not power-loss or model-state qualification.

VC02 shared-RAM subphase FOCUSED-PASS, 2026-10-17: embeddings and checkpoints
now share one byte budget, LRU, reservations, coalesced loads and active leases.
Eight new tests failed before support was added; the 52-method focused pool
suite then passed. Expanded regression: 488 executions / 475 unique IDs,
63.961 seconds, zero failures/errors/skips; G0 51/51. These are CPU tests.
Three actual encoder payloads shared one 501,780-byte pool allocation; expiry
removed unpinned aliases, protected the active alias, then removed the final
copy after release and a further idle interval. No disk durability was claimed
for these embeddings. A mutant allowing unpublished-checkpoint eviction failed
the protection test as intended. See VISION-SHARED-RAM-VC02-2026-10-17.json.

Private raw backup verified by full readback: 68,159 bytes, SHA-256
e0c6c1e6cfedda72be4ed44ba772b0b474dc4f4b832e57279020c2064b4e3ff9.
See VISION-SHARED-RAM-BACKUP-2026-10-17.json. Canonical original-image admission,
shared disk accounting, re-encoding and native image execution remain pending.
The latest Python changes have CPU regression evidence, not a new GPU profile
qualification. Older text GPU numbers below remain bound to their own sources.

VC01 lifecycle extension FOCUSED-PASS, 2026-10-17: canonical branch moves,
idempotent retries, stale revisions, root-index reconstruction and history GC
now handle mixed inputs. Four new tests failed against the earlier token-only
lifecycle; all fifteen history tests plus thirteen payload tests passed after
the ancestry-only fix. The full combined union passed 414 executions / 401
unique IDs in 63.989 seconds; G0 51/51; zero failures/errors/skips. A mutant
omitting ancestry input-version validation was detected. Original registered
tests and numerical tolerances remain unchanged. See
VISION-HISTORY-LIFECYCLE-VC01-2026-10-17.json.

The new unit/failure logs, source overlays and scripts are backed up to private
box-git with complete readback, 104,299 bytes, SHA-256
191452e5c3fdfc8b84625ec1fc45322ea5c0ea86e6c4e8b9bd6973646aa4b43e.
See VISION-PARSER-LIFECYCLE-BACKUP-2026-10-17.json. These are CPU integration
results, not native image COW, restart or cumulative G1-G5 qualification.

VC02 payload-validation subphase FOCUSED-PASS, 2026-10-17: thirteen CPU tests
reject corrupt hashes, invalid/oversized grids, mismatched model widths,
non-finite values, extra/truncated records, mutable buffers and nonregular files.
The parser admitted all three real encoder outputs from VC00, each 501,780 bytes.
A checksum-skipping mutant was detected; G0 passed 51/51. This does not yet
implement embedding cache persistence, shared-pool eviction or re-encoding.
See VISION-EMBEDDING-PARSER-VC02-2026-10-17.json. No new GPU inference occurred.

VC01 mixed-input history subphase FOCUSED-PASS: eleven focused methods, G0 51,
and the 394-execution CPU union (381 unique IDs), zero failures/errors/skips.
The union includes the first nine new methods; the final two rejection tests
ran in the eleven-method focused pass. A test-only mutant that discards original
and embedding hashes was caught by the different-pixels identity assertion.
Schema 2 keeps ordered text/image spans in the same parent-linked store;
schema 1 IDs and text behavior are preserved. Caller mutations cannot alter
cached nested image metadata. See VISION-INPUT-HISTORY-VC01-2026-10-16.json.
This is history plumbing, not a completed VC01: authorized artifact deduplication,
native mixed-input receipts and backend ingestion remain outstanding.

Vision baseline VC00 FOCUSED-PASS, 2026-10-16, on llm-60 GPU=[0]. Fresh CUDA
encoder build from COW base 8ab0268d and clean llama.cpp 4c68013e produced three
byte-identical encodings of one 224x224 color fixture: 49 rows, 7x7 grid,
width 2560, 501,780 SVE1 bytes. Ordinary Q4 vision answered "Red" and stopped
after two outputs. All encoder/native processes exited zero and were observed
absent. This establishes the image primitive, not image-aware COW reuse or
numerical equivalence; no full-logit comparison was performed here.

G0 passed 51/51. The baseline CPU union passed 385 executions, representing
372 unique IDs: thirteen imported answer-retry methods execute twice. This
distinction was found while collecting IDs; no tests were changed or rerun to
alter their result. Full readback verified 49 model/pack/build files totaling
114,529,486,548 bytes, zero hash mismatches. Baseline orchestration failures
(incomplete export, reused CLI journal, CUDA compiler discovery and a shutdown
receipt bug) remain recorded beside their corrected results. See
VISION-BASELINE-VC00-2026-10-16.json.

Raw logs, scripts, image/embedding fixtures and the rebuilt encoder are backed
up directly from llm-60 to private box-git; 49,179,986 bytes, SHA-256
89418c36325243a333efe3542a8a0fabb1b217a2d40d7aa184c628df32a7ce9e,
verified by full destination readback. See VISION-BASELINE-HISTORY-BACKUP-2026-10-16.json.
No GitHub publication. Q8 remains deferred and the chat server remains OFF.

Audit/timing integration `0976dc7c`, 2026-10-16: the complete assembled CPU union
passed 385/385 and G0 51/51, zero failures/errors/skips, all command/wrapper exits
0/0. This combines the prior 352 tests, 22 independent-audit controls and 11
timing-reader controls. Production src/serve/tools are unchanged from executed
GPU source `1538b8b3`; the added audit/test files have a pinned nine-file overlay.
See CLI-AUDIT-TIMING-MERGED-CPU-2026-10-16.json. The preserved orchestration RED
failed before tests because its launcher assumed `-v` was the final argument;
the corrected launcher reuses the exact prior argument vector and new modules.

Publication timing attribution completed offline from the retained instrumented
Q4 v16 run. Underlying three-question/384-output campaign PASS; original report
wrapper FAIL remains recorded (wrong expected token event name). Corrected
reader and baseline comparison PASS, without repeating GPU work. Tokens, text,
canonical controllers/objects/manifests and semantic machine-result fields match.
Explicit timing/allocation measurement differences and independent-copy inode
changes are recorded. Separate root readback hashes all 24 files, 2,677,282,274
bytes including all native payloads from both stores, with zero mismatches.
See CLI-PUBLICATION-TIMING-Q4-2026-10-16.json and
CLI-PUBLICATION-FILE-READBACK-Q4-2026-10-16.json.

Prepare takes 0.510-0.524 s and writer publication 0.251-0.347 s. Nested inside
publication: payload write/durability 0.080-0.174 s, saved-state validation
0.143-0.147 s, branch move/receipt 0.0086-0.0089 s. No timings are summed across
nesting. Instrumentation adds overhead; this is bounded attribution, not a
new throughput claim. No integrity, fsync or consumed-state check was removed.
Private diagnostic/merged-CPU archive: 2,216,740 bytes, SHA-256
ad43903f26b72b0ea10661480a09cc06cc162ac067a2bf1459acb65c4f5589d2,
at private_context_cow.evidence/20261016-cow-publication-timing-cpu-merge-v1.

Independent audit of the integrated `1538b8b3` CLI flow PASS, 2026-10-16:
four fresh raw-native processes, no checkpoint imports, 58 complete finite
248,320-logit vector comparisons, maximum absolute error zero. Of these, 51
compare independent fresh repetitions; seven compare fresh results to six
distinct saved COW frontiers. They cover the root, sampled partial/continued/
restarted boundaries, READ stop and appended TEST completion under identical
operator schedules. All four children exited zero and are independently absent;
audit command/wrapper exits 0/0. Controller records are checked against canonical
history, including the intentional reseed. Sampler choice, grammar legality and
RNG arithmetic are not independently reimplemented by this forced-history audit.
See CLI-INTEGRATED-Q4-INDEPENDENT-NUMERICS-2026-10-16.json. The original flow
receipt's pending status is preserved; this companion supplies its later result.

The integrated source also passed an 8,087-token resident root with three
30-token questions and 128 outputs each: 110.3-111.6 generation-loop TPS,
54.6-55.1 whole-CLI TPS, 0.197-0.205-second client first token and
0.920-0.928-second last-token-to-durable interval. Per request, prefix forward
work, native file loads and integrity mismatches were zero; parent and sibling
checks passed. All 384 outputs reached the configured limit. Both owned process
PIDs are absent after zero exits. This is one bounded run, not three repetitions,
an 8K numerical-oracle audit or a quality benchmark. See
CLI-INTEGRATED-RESIDENT-8K-Q4-2026-10-16.json. Raw audit/resident backup:
173,244,689 bytes, SHA-256
576737686c2431b9dd48379640f84f01b89eac4ba45cfd295f5d7ee27a7762a5;
see CLI-INTEGRATED-AUDIT-RESIDENT-BACKUP-2026-10-16.json.

Integrated source `1538b8b3`, 2026-10-16: CPU union 352/352, G0 51/51 and
BranchWrite client conformance 19/19 PASS, zero failures/errors/skips, all
command/wrapper exits 0/0. The new Q4 profile binds the combined runtime,
including the canonical-controller reseed integrity fix, while preserving the
actual native/model identities. Its real-GPU CLI run completed all 13 commands
with status CLI_SEED_STOP_FLOW_PASS_NUMERICAL_AUDIT_PENDING. The sampled path
consumed 1 + 16 + 10 outputs, the final ten after restart ending at EOS; RNG
cursor 16 -> 26. READ stopped after five consumed tokens; the appended TEST
turn prefills 18 new input tokens and consumes 11 outputs. Exact saved-answer
retry before and after restart adds no native RPC. All four owned server/native
PIDs are absent after clean zero exits. See CLI-INTEGRATED-Q4-2026-10-16.json.

Native forward work is 35 tokens in process one (18 prefill + 17 outputs), then
44 in process two (18 new user-input tokens + 26 outputs), with zero integrity
mismatches. Process two loaded 237,591,748 native file bytes. These bounded
whole-process counters do not replace the still-pending independent numerical
audit. The old v16 results below remain separate; the guard is now integrated
and positive-path GPU-tested, not retroactively included in v16.

Private raw backup verified at
box-git:/srv/data/git/private_context_cow.evidence/20261016-cow-integrated-cli-q4-v1/evidence.tar.gz:
8,820,570 bytes, SHA-256
a651e34eacd02163256274825f63b5377916b2236aec4547f0a7e109b67b69b6.
Includes run logs, profiles, source identities/inventory, canonical records and
fingerprint RED/GREEN; excludes .state and full COW source export. Exact source
is retained in private Git. Q8 deferred; ordinary chat OFF; cumulative G1-G5
unqualified. Current launch/handoff map: CURRENT-HANDOFF.md.

Latest bounded Q4 results, 2026-10-16: the corrected external seed/STOP harness
completed all 13 CLI commands on frozen v16/profile-v4. Its status is
CLI_SEED_STOP_FLOW_PASS_NUMERICAL_AUDIT_PENDING. Sampled generation used actual
counts 1 + 16 + 10 (EOS after restart), with exact saved-answer replay before
and after restart, reseed cursor checks, sibling READ text-stop consumption,
and a new user/TEST grammar turn. Both Python/native process pairs exited zero
and were independently observed absent. Source, receipts and limitations are
in CLI-SEED-STOP-Q4-FLOW-2026-10-16.json. Earlier failed attempts remain intact.

The separate real CLI resident-prefix probe also passed: one 8,087-token code
root, three independent 30-token questions, 128 actual outputs each. Each ask
did zero old-prefix forward work, zero native checkpoint-file loading and had
zero integrity mismatches. Native root handle 0 remained available and was
restored for later questions; the root payload hash and inactive siblings
were unchanged. Generation-loop throughput was 109.5-111.6 TPS, full CLI calls
2.343-2.367 seconds (about 54 TPS), and client-observed first token 0.197-0.204
seconds. Mean token intervals were 8.94-9.07 ms. Initial root-load CLI duration
was 2.695 seconds, including tokenization/prefill/checkpoint work. This is one
run with three different questions, not three repetitions, a fresh-recompute
comparison or a quality benchmark. See CLI-RESIDENT-8K-Q4-2026-10-16.json.

The observer measured 0.926-0.954 seconds from last token to durable event.
Existing timers do not attribute that whole interval; device page-hash counters
must not be mistaken for host file-SHA time. No hashes or durability checks were
removed. The malformed-controller reseed validation finding remains under fix
in a separate worktree; it is absent from this frozen tested runtime. The fresh
numerical oracle needs an audit-only interleaved Verifier/Prefill driver to match
the READ-to-TEST schedule exactly; the older all-Prefill-first oracle cannot
qualify that path by changing its arrangement.

Verified private raw backup of both completed runs and preserved v3 failure:
box-git:/srv/data/git/private_context_cow.evidence/20261016-cow-cli-restart-resident-q4-v1/evidence.tar.gz
18,335,326 bytes, SHA-256
fac93ebaa29b5a6af79eb4a22fec366f54339386eaa4cf7043bc103bacaa5d87.
Source and receiver hashes match. Native .state payloads are excluded and remain
on llm-60; canonical records, manifests, profiles, source and logs are retained.

The separate v3 restart work audit passed its measured obligations: the new
native process restored 35 consumed tokens and evaluated only 10 new tokens,
with zero prefill tokens and 119,004,804 native checkpoint-file bytes loaded.
The terminal token was the actual EOS 248046; RNG draw cursor advanced 16 to
26 with the same stream key. Canonical ancestry/output span matched those ten
tokens, integrity mismatches were zero, and both Python/native process pairs
were independently observed absent after clean exits. The original workflow
probe remains FAIL because it incorrectly required all 16 requested tokens and
an active controller after restart; the grammar/STOP sibling was not reached.
This is not a fresh numerical audit. See CLI-SEED-RESTART-WORK-Q4-2026-10-16.json.

2026-10-16 latest executed CLI coding slice: BranchWrite private source
`74361a6` used actual machine-result CLI subprocesses through COW HTTP/server
and the real Q4 GPU worker on frozen combined v16. All eight cases completed:
four GBNF/combined proposals passed protected tests and feedback checks; four
baseline/example proposals were rejected for the missing framing LF without
applying them. Campaign status is MODEL_OUTCOMES_RECORDED, not a full task pass.
Command/wrapper and service/native shutdown exits were all zero; both recorded
processes were independently observed absent. Native prefill work again equals
1,058 unique prefix tokens + 628 feedback tokens, avoiding 1,058 repeated-prefix
tokens across eight prepare operations. No fresh numerical audit ran. See
BRANCHWRITE-CLI-Q4-CODING-2026-10-16.json for source/profile hashes and counters.

The reseed revision correction passed 338/338 CPU checks and G0 51/51. GPU
attempt v2 then executed reseed successfully but the harness tried to parse its
acknowledgment as stdout JSON instead of reading the CLI's durable stderr receipt.
It failed with JSONDecodeError, before restart/STOP coverage. Both processes
closed with exit zero. The failed attempt is preserved in gpu-cli-results-v2;
the test-only receipt-plumbing correction is in progress. No engine/logit failure
is inferred from this harness error.

Latest development checkpoint, 2026-10-16: the frozen combined seed/STOP,
revision-CAS and machine-result v13 source passed 337/337 CPU tests and G0
51/51, with zero skips and command/wrapper exits 0/0. Actual BranchWrite CLI
conformance found and corrected an assumption that every machine answer has
text, including non-generating preparation. Nineteen client conformance tests
then passed against that frozen source through actual HTTP and CLI subprocesses.
The first real Q4 GPU attempt succeeded through preparation, forks and one
sampled token, then failed because reseed did not accept the harness's
`--revision 1` argument. Command/wrapper exits were 1/1; service and native
shutdown exits were zero. Restart and STOP portions were not reached. The failed
attempt is retained under `seed-stop-combined-20261016-v1/gpu-cli-results-v1`
on llm-60. Revision-interface repair is in progress. No new numerical audit or
G1-G5 qualification follows from this attempt.

BranchWrite's first Q4 HTTP coding campaign completed eight real-model cases
against the earlier qualified COW runtime. Four GBNF/combined cases completed
proposal, authorized edit, protected test and returned-observation/report flow.
Four baseline/example cases proposed correct code by inspection but omitted
the required framing LF, so the strict parser rejected them without applying
the patch or running its post-edit tests. The campaign reported outcomes, not
a full pass; service/native exits and command/wrapper exits were all zero.
The assembled pilot subsequently passed 38 focused CPU checks. Its full
278-method suite against combined COW v13 produced 277 passes, one failure,
zero errors/skips. The retained failure is the old blanket JSON-import policy
assertion (`test_active_python_has_no_json_or_pickle`), which rejects the native
COW transport encoding permitted by BranchWrite v0.6. The handoff-only checker
rejects it too. Tests and reference equations were not changed to hide it.

The eight prepare requests resolved to four canonical snapshots. The terminal
native counters measured 1,686 prefill tokens = 1,058 unique prefix tokens +
628 feedback tokens, avoiding 1,058 repeated-prefix tokens across distinct work
IDs. There were 388 generated tokens, 308 grammar selections, zero sampling
calls and zero integrity mismatches. No native checkpoint file loads occurred.
Prefixes were only 225-304 tokens: this demonstrates reuse, not a latency win.
The tiny constrained proposals measured roughly 94-95 native text TPS; no
sustained, long-context or Q8 throughput claim follows from them. Numerical
frontier error was not measured in this coding campaign. Full source/model/
profile pins, outcomes, byte counters and limitations are in
BRANCHWRITE-Q4-CODING-PILOT-2026-10-16.json. The verified private raw archive is
9,465,024 bytes and excludes the 2,044,828,368 bytes of retained native state.

The accidental GitHub branch publication was withdrawn after verifying an exact
private backup. Retained remote objects cannot be proven erased. The incident
and containment are recorded in PRIVATE-PUSH-INCIDENT-2026-10-16.md; root now
performs all Git pushes against explicitly checked private destinations.

Earlier source-bound records follow.

2026-10-16 current combined CPU qualification: `e35bd0ee` passed 259/259
tests, including the six newly integrated grammar-harness cases, with zero
failures/errors/skips; G0 passed 51/51. The preceding exact `df029505` code
overlay passed 253/253. The current full result is recorded in
CLI-GRAMMAR-HARNESS-MERGED-CPU-2026-10-16.json.
Both command/wrapper exit pairs are 0/0. The two old prepared-presentation
spies now forward and assert the required checkpoint metadata and durable
receipt binding. Five additional contract tests include metadata stripping,
restart, legacy-receipt compatibility and omitted optional logical metadata.
Production checkpoint validation and registered gate assertions were unchanged.
Earlier failing runs remain in Git and the raw evidence. See
CLI-GRAMMAR-MERGED-CPU-2026-10-16.json and
CHECKPOINT-RECEIPT-CONTRACT-2026-10-16.md.

The isolated Q4 CLI grammar workflow also passed: 22 prefix tokens, READ
generation split into one token plus 12 (including EOS), and independent TEST
generation of 11 tokens (including EOS). All eight commands had their expected
outcomes, including an active grammar-state change rejected before native work.
Canonical heads and sibling state were preserved. Native counters recorded 46
forward tokens, exactly 22 prefix plus 24 outputs, and one prefix prefill chunk.
Python/native shutdown and campaign command/wrapper exits were all zero; both
recorded processes were independently observed absent afterward. The separate
matching-profile numerical audit now passes: 38 exact full-frontier comparisons,
maximum error zero, and full controller agreement at the three saved grammar
boundaries. Four fresh raw references (READ twice, TEST twice) used no checkpoint
imports or BranchSession and independently checked every generated token against
the grammar-legal greedy choice. All four processes exited zero and were observed
absent; audit command/wrapper exits are 0/0. Earlier auditor padding/timing defects
and their failures remain retained. This qualifies the bounded earlier workflow,
not seed/stops, grammar restart, G1 or cumulative G4. See
CLI-GRAMMAR-Q4-PIPELINE-2026-10-16.json and CLI-GRAMMAR-NUMERICS-2026-10-16.json.

Seed/reseed and text-stop controls are being implemented in isolated worktrees,
with seed first in the integration order. The frozen seed v11 candidate passed
11/11 focused CPU tests, including one standalone CLI/HTTP flow. Historical
answer replay checks the complete original receipt and unchanged branch,
catalog and work counters. This candidate is not integrated: review identified
cold reseed and changed-policy continuation recovery paths requiring additional
tests, and composable execution descriptor schema 7 is still being wired.
The expanded seed candidate subsequently passed 26 focused CPU methods, but its
285-test regression run failed (three failures, three errors) on legacy fork and
adoption presentation lookup. Provenance correction is in progress. Text-stop
CLI/prompt checks passed 4/4 and related CPU regressions passed 86/86, including
a repaired fresh-turn retry bug. Seed/stop composition remains unfinished.
Neither feature has new GPU qualification. See
CLI-SEED-FOCUSED-CPU-2026-10-16.json. Private box-git only; chat remains OFF.

2026-10-16 current integration: named grammar controls are merged at `63a3d30f`
from private worker `de7f445b`. CLI `--grammar-state` selects a server-owned
registry definition; parser progress stays in the canonical branch controller.
Worker qualification has nine canonical coordinator/GrammarEngine passes,
45 HTTP/CLI/retry/text-adapter passes, and G0 51/51 across separately recorded
stages. The full merged CPU union executed 242 tests: 240 passed and the same
two prepared-presentation assertions failed; zero errors/skips. G0 passed 51/51
with --no-write. Actual CLI grammar GPU flow remains pending.
See docs/context-cow/state-gbnf-wiring-cpu-20261016.json. No GPU grammar PASS
is inferred from CPU fixtures.

The bounded G4 CLI numerical audit passed on its earlier frozen workflow source:
47 exact full-frontier comparisons, maximum error zero, matching tokens and
controllers, three trajectories, six fresh independent oracle processes. All
oracle processes exited and command/wrapper receipts are 0/0. The raw oracle
uses Prefill and Verifier without BranchSession or checkpoint imports, with
the actual 181-token prefill chunk and generation segments [8] or [8,8].
See CLI-WORKFLOW-NUMERICS-2026-10-16.json. This is not full registered G4 or
qualification of the later retry/grammar merge.

Changed-retry lost-acknowledgment recovery is integrated at `eff2d2b9`:
two new tests red before the fix and green afterward; combined regression
197/199 with the two unchanged-base metadata assertion failures, G0 51/51.
The new retry harness passed 11 CPU tests. Its first GPU launch refused an
invalid serialized profile before inference; a build-metadata field had changed
after the profile digest was computed. A new immutable profile passed actual
serialized readback and child-bootstrap checks. The second retry GPU attempt
passed all 14 CLI commands, including exact replay after process restart and
changed-policy answer/continuation retries. Saved replay made no native RPC or
forward work; changed requests evaluated eight outputs each and no prefix tokens.
Both Python/native pairs exited zero. This is pipeline evidence without an
independent numerical oracle, on the pre-grammar source. See
CLI-RETRY-Q4-PIPELINE-2026-10-16.json. Chat stays OFF, private box-git only.

Historical results below are retained; current entries above supersede older
statements that grammar controls are absent or the bounded G4 audit is unrun.

2026-10-16 retry integration: code from worker `2b7d72f4` is merged at `6093d2d4`,
with its receipt update at `cfcf8b5b`. Nine source/test files matched the worker's
frozen v13 stage byte-for-byte before merge; four shared files were combined
deliberately to preserve G4 operation-ID guards and routes. The combined source
ran 188 CPU tests: 186 pass, two unchanged-base prepared-presentation failures,
zero errors/skips. G0 passed 51/51. See CLI-COMBINED-CPU-2026-10-16.json and
CLI-ANSWER-RETRY-CPU-2026-10-16.json. Initial combined-launch attempts omitted
the pinned grammar dependency, then reused an old CLI journal; their failed
receipts remain recorded. The final run uses identical source, llguidance 1.9.1
and a fresh run-owned client journal. No assertion or metadata was weakened.
The three workflow-harness files are integrated at `90a9322c`; their corrected
29-test CPU and 14-command GPU evidence predates this retry merge. New GPU retry
and separate numerical audits are pending. Grammar CLI wiring is now active in
its separate worktree. Ordinary chat stays OFF; private box-git only.

2026-10-16 G4 CLI GPU workflow: FOCUSED PASS, numerical audit pending. Fourteen
actual CLI commands completed on llm-60 with Q4: 181 prepared prompt tokens,
two eight-token candidate answers, selection/adoption, and eight-token continuation.
Native work totals 205 forward tokens; no prefix replay or model work for G4
evaluation/selection/adoption. Python and native processes exited zero and were
confirmed absent. See G4-CLI-Q4-WORKFLOW-2026-10-16.json for exact scope and pins.
A harness shutdown-receipt credential redaction defect was fixed test-first.
The corrected harness passed 29 combined CPU tests and a separate 14-stage GPU
repeat; both process IDs exited zero and are absent. Original raw evidence
remains private and unchanged. No numerical PASS is inferred.
Grammar registry Phase A is integrated at 212616e4, with 26/26 grammar tests and
G0 51/51. Retry and grammar CLI wiring remain incomplete. Chat stays OFF.
This supersedes the earlier unrun workflow note; cumulative G1-G5 remains unqualified.

2026-10-16 CLI checkpoint: G4 evaluation/inspection/selection/adoption is integrated
at 5f6c6ae7, from private verified worker commit 28ae4690. Twenty new CPU tests
passed. The broader executed suite is FAIL: 125 run, 123 pass, two unchanged-base
prepared-presentation exact-kwargs failures; both reproduced on exact 5143 source.
G0 passed 51/51 with unchanged locked references. See G4-CLI-CPU-2026-10-16.json.
No G4 native/GPU or cumulative-gate PASS is claimed. A separate harness candidate
passed eight owned CPU tests including actual CLI subprocesses, but its production
GPU runner is unrun and its source is not integrated yet. Retry code remains
unintegrated with failing CPU cases (receipt binding, policy-change/source/CAS
paths). General GBNF CLI controls are absent; immutable registry work is active.
The ordinary chat server stays OFF. All checked-in code remains private only.
Current implementation and gaps: docs/context-cow/CLI_FEATURE_STATUS_20261016.md.
These facts supersede older text below saying G4 CLI commands are still missing.
2026-10-16: Adaptive-P bounded Q4/Q8 qualification is FOCUSED-PASS on source
`747d5d4b`. Q4 API 128/64/8 and Q4/Q8 HTTP/CLI 1024/64/16 passed: 88 native
Adaptive-P selections, 98 independently reread complete finite vector pairs,
zero error. Four retained API canonical objects matched full reference controllers.
Three explicit API strict restores did zero prefix forward work; CLI resume rows
separately report zero prefill and forward work equal to generated outputs.
Temperature, target and decay changed between generations without resetting
saved feedback. See `ADAPTIVE-P-QUALIFICATION-2026-10-16.json`. CPU 745/745 and
G0 51/51 passed; all 58 overlaid files match Git. Native ELF `c674659d` was reused
only after compiled inputs were proven identical.

Additional Q4 combined-filter 128/64/8 and resident 8192/512/128 campaigns passed.
DRY, Min-P, Top-K, Top-P, Typical and DynaTemp preceded Adaptive-P in the combined
case. The expanded collector independently compared 420 complete finite raw
vector pairs, plus eight timed final-frontier hashes; all agree exactly, and
canonical controllers match. One warmup plus three measured runs per branch:

| Median | Branch A | Branch B |
|---|---:|---:|
| Generation, tokens/second | 91.806 | 91.947 |
| Complete request, seconds | 1.9608 | 1.9602 |
| First consumed output, milliseconds | 406.5 | 409.2 |
| Median inter-output time, milliseconds | 10.92 | 10.82 |

Each timed request prefills 512 suffix tokens and consumes 128 outputs while
reusing 8,192 saved tokens, with no prefix replay or checkpoint disk read. COW,
integrity and canonical publication remain enabled. Startup, full audit reads
and full per-answer durable checkpoint writes are outside request timing.
See `ADAPTIVE-P-Q4-EXPANDED-2026-10-16.json` and the
[measurement guide](../../../docs/context-cow/measurements/adaptive-p-20261016/README.md).
Q8 Adaptive-P throughput remains unmeasured; these are not answer-quality tests.

Collector failures are retained: compact controller summaries were compared to
full reference objects before the corrected collector ran. These were reporting
assertion defects, not inference failures. Earlier GPU preview-count rejection
is retained separately and was fixed before all current PASS campaigns.

G0 remains PASS, 51/51. Original cumulative G1-G5 remain NOT_QUALIFIED. Static
registered-method inventory is 84/85: G1 27/27, G2 19/19, G3 16/16, G4 11/11,
G5 11/12. G5-011 remains absent. Rough supported-prototype implementation
estimates are G1 ~95%, G2 ~90%, G3 ~90%, G4 ~90%, G5 ~70%; these are engineering
judgments, not measured certification percentages. Cross-arrangement equivalence
remains paused. General grammar-state CLI and evaluate/adopt CLI remain missing.
The user prioritized G4 CLI integration next, ahead of the longer G3 campaign.
A worker is implementing it in a separate worktree; it is not integrated yet.
The intermediate goal is a robust CLI that calls the server, including any
required HTTP routes. Another isolated task is designing exact-answer retry:
unchanged settings replay the saved answer; changed sampler settings create a
new operation from the original pre-answer state. Retry is not a rewind alias.
Complete crash/controller/pressure, randomized/leak/resource, current sanitizer,
soak and upgrade/rollback qualification remain outstanding. No GPU job remains
from these campaigns. Chat stays off; no GitHub/upstream publication. Raw
Adaptive-P backup is receiver-verified on private box-git: 1,150,033,920 bytes,
912 raw vectors, archive SHA c33abbc3e72088bbd17ad95b29a02e42d68d36557606fb07295e73732a4e9601
(see ADAPTIVE-P-BACKUP-INDEX-2026-10-16.json). Compact reports and the verified
figure are on this PC. The full archived source has 997 files: 995 unchanged
code/test files covered by the CPU manifest and two auxiliary G0 evidence JSONs.
The 58-file Git comparison covers changed overlays, not the entire source tree.

Historical checkpoints follow; current results above supersede their RUNNING,
UNRUN and earlier failure-only status without deleting retained evidence.

2026-10-16 Mirostat2 bounded real Q4/Q8 restart qualification PASS.
Source781004f1 matched all46 executed overlay files. Q4 API128/64/8 and
Q4/Q8 HTTP/CLI1024/64/16 completed with106 exact full-vector comparisons,
zero maximum logit error and matching tokens/controllers. Collector independently
reread98 raw candidate/reference pairs. Three strict restores performed zero
saved-prefix forward tokens; native counters recorded88 Mirostat selections.
All native/Python campaign children exited0. HTTP continuation changed T.80
→.75,tau4→3.5,eta.05→.08 without resetting mu. CPU688/G051 remain passing.
See MIROSTAT2-QUALIFICATION-2026-10-16.json and MIROSTAT2-SOURCE-VERIFICATION-
2026-10-16.json. This supersedes earlier GPU_UNRUN/build-only statements below.

2026-10-16 linear Mirostat qualification is now FOCUSED-PASS on source de26ad5a:
Q4 API128/64/8 and8192/512/128; Q8 HTTP/CLI1024/64/16. All processes exited0,
458 full-vector comparisons had zero error, 1464 native Mirostat selections,
six strict restores had zero saved-prefix forward work. CPU690/G051 passed.
All47 frozen overlay files match Git. See MIROSTAT2-LINEAR-QUALIFICATION-
2026-10-16.json and MIROSTAT2-LINEAR-SOURCE-VERIFICATION-2026-10-16.json.

Matched Q4 Mirostat8K timing: one warmup plus three measured repeats per branch,
128 outputs each. Generation A/B32.14/32.16 to78.84/78.69 TPS; whole request
4.549/4.554 to2.186/2.200 seconds. Each request includes512 suffix prefill tokens;
the saved8192 prefix is reused, not recomputed. No timed checkpoint disk read.
Host selection21.48 to2.91 ms/output; model compute remained about7.76 ms.
Tokens/frontiers match before/after. This is resident Python COW API timing;
startup, independent oracle and full durable checkpoint writes are outside it.
See MIROSTAT2-LINEAR-MATCHED-TIMING-2026-10-16.json. Q8 throughput is unmeasured.

Current Adaptive-P retry source747d5d4b fixes the two-preview adapter boundary.
Full745 CPU tests and G051 passed; all58 frozen files equal Git. Native C++
inputs and existing ELF c674659d are byte-identical, verified separately;
only the Python adapter and its test changed. Q4 tiny128/64/8 retry
gpu-adaptive-preview-q4-tiny-v2 is RUNNING on llm-60; no pass claimed.
Native receipt and consumed-state publication still require exactly one draw.
See ADAPTIVE-P-PREVIEW-INTEGRATED-CPU-2026-10-16.json. Earlier failure retained.

Earlier combined Adaptive-P source dde0f52f includes the linear Mirostat fix,
policy/CLI settings, host controllers/backend and native V7. CPU744 and G051
pass, with all58 overlay files equal to Git. New native SHA c674659d, build
e0c3b4e6. However its first Q4 GPU128/64/8 campaign FAILed in prepare before
sampling: host expects one preview random value but actual controller supplies
two. Reference A/B passed; all children exited. Fix is in progress in isolated
work/adaptive-p-controller-20261016. Only one preview must be consumed, with
cursor/feedback committed after native ACK. See ADAPTIVE-P-INTEGRATED-CPU-
2026-10-16.json. No Adaptive-P GPU PASS or throughput claim.

Private branches: work/sampler-integration-20261016 (combined work),
work/mirostat2-linear-20261016 (qualified de26 code/evidence82c24a76),
work/adaptive-p-controller-20261016 and work/adaptive-p-native-20261016.
No GPU job remains active from these campaigns; root must inspect before launch.
Linear raw backup is receiver-verified on private box-git:1565614080 bytes,1420 raw vectors (including the matched baseline); archive SHA d27b4fd4e95f54e9776b1fe83e37c273b298df0f1d520f34b4bf226d6d62e079. See MIROSTAT2-LINEAR-BACKUP-2026-10-16.json. Models/checkpoint-state files excluded.
Original G1-G5 unqualified; general state-dependent GBNF and evaluate/adopt CLI
remain missing. Chat server stays off. No GitHub/upstream publication.

2026-10-16 Mirostat2 integration checkpoint: combined source passed688 CPU
tests and G0 51/51, no failures/errors/skips/xfails, frozen source unchanged.
CLI --mirostat/--mirostat-tau/--mirostat-eta, token/text continuation inheritance,
V6 adapter, independent reference and consume-bound feedback are connected.
Active mode2 requires positive temperature and other probability truncators off;
DRY remains available. New requests default Min-P to0 for explicit mode2;
partial continuations inherit omitted settings. Mu initializes2*tau, survives
mode2 parameter changes, clears on disable and initializes anew on re-enable.
Schema4 persists after disabling feedback/XTC. Feedback/RNG commit only after
selected-token consumption; no pending proposal can become a saved controller.

Native V6 final build-v4 compile/link PASS, engine runtime UNRUN at this
checkpoint. ELF SHAd0689fea92962109e19d3a74e3f0c78ed9e422915f718d4c5502b1c15d0f581e;
build SHAe809cf3f79e64a732bee15569ed6a5d029c734a08b1d4a64e5501f82804068d2.
Pinned numerical CUDA objects unchanged. New actual-command CPU test reproduced
and fixed disabled DRY wrongly requiring history; active truncated history
still rejects. Earlier valid23-reference/5-native/667-precontroller tests do
not substitute for the combined688 result or any future GPU qualification.

Retained review failures: schema4 downgrade on disable, rejection of prior
stateless schema4, V6 rejecting its own non-Mirostat continuations, oversized
JSON receipt integers, missing reference probability/logprob fields, and the
native disabled-DRY history bug. Root added progressed-feedback fork/JSON-restart
and abandoned-proposal checks. See MIROSTAT2-INTEGRATED-CPU-2026-10-16.json.
Next: pin committed combined source/build/profile and run tiny Q4 restart,
then Q4/Q8 HTTP/CLI campaigns. No Mirostat GPU PASS or speed claim yet.

XTC bounded GPU and8K timing results remain valid on preceding0d7 source.
First new XTC backup is scope-deficient: it selected old V4/564 artifacts and
omitted raw vectors. Bytes passed readback, but scope did not. A corrected
v2 package is now receiver/member verified:1021562880B,2406 members, including
all840 raw frontiers, correct629 CPU record and nativeV5 ELF. Archive SHA
90a70b690733ab2e44f2334cd63bdbc99afb357b79e713526c1b56b63570f42f.
See XTC-BACKUP-2026-10-16.json; v1 is retained as scope-deficient.
Adaptive-P integration and general GBNF/evaluate-adopt CLI remain outstanding.
Original cumulative G1-G5 unqualified; chat off; private PC/box-git only.

2026-10-16 current: XTC bounded Q4/Q8 HTTP/CLI restart qualification PASS.
Committed source0d7efac9 matches all36 executed overlay files. CPU629 and
G0 51 passed with zero failures/skips; 106 full-vector comparisons had zero
error, matching tokens/controllers. The collector independently reread98 raw
candidate/reference pairs; remaining comparisons include durable frontiers.
Three explicit strict restores evaluated zero saved-prefix tokens. Native
counters record88 selections,52 activation draws,5 activations and7 removals.
All campaign Python/native children exited0. See XTC-QUALIFICATION-2026-10-16.json
and XTC-SOURCE-VERIFICATION-2026-10-16.json. This supersedes the CPU-only
qualification status below, without removing retained development failures.

Q4 XTC 8192-prefix/512-suffix/128-output resident campaign also PASS:
390 preceding full-vector comparisons plus8 timed final checks, zero error,
exact tokens/controllers, no timed prefix replay or disk load. One warmup and
three measured repetitions per branch. Median generation A/B95.71/95.15TPS;
request1.909/1.913s; first consumed output406.9/408.4ms; median inter-consumed
10.47/10.46ms. Direct complete Python COW API, hashes/COW/publication retained;
no HTTP, startup or per-answer full durable checkpoint write inside timing.
This differs in sampler policy/output from the earlier92TPS combined run,
so it is not a controlled overhead percentage. See XTC-Q4-TIMING-8K-2026-10-16.json.

Mirostat2 remains isolated integration work: reference/policy23 and native
selector5 CPU tests pass; nativeV6 compile/link passed but runtime UNRUN.
Controller feedback commit integration is underway. No Mirostat CLI/GPU PASS.
Adaptive-P remains a CPU helper, integration unstarted. General state-dependent
GBNF and evaluate/adopt CLI commands remain missing. Latest XTC raw backup
is being prepared; existing proposal/V4 backup does not cover this campaign.
Original cumulative G1-G5 unqualified; chat stays off; private only.

Historical development checkpoints follow; later receipts above supersede their UNRUN statuses.

2026-10-16 XTC integration: complete private source passed629 combined CPU
tests and G0 51/51, zero failures/errors/skips/xfails, frozen source unchanged.
CLI --xtc-probability/--xtc-threshold, token/text settings inheritance,
schema3→4 generation-boundary upgrades, nativeV5 adapter and independent
Python reference dispatch are connected. GPU/restart/speed validation remains
UNRUN at this checkpoint. Do not equate wired options with qualified serving.
See XTC-INTEGRATED-CPU-2026-10-16.json for exact IDs and source hashes.

NativeV5 CUDA-targeted driver build v7 passed compile/link only; executable
SHA195f8e4281dae0f07ed00d657ca0f9b8a3eefa49f1795d935b5a82eb18999efc,
build receiptSHA582f1f3a2a83ab3be5809dea71e9f27a7b47fcfa478e83e78c8f3d6dfc70740f.
It reuses pinned numerical objects and adds the host sampler command. Ready
pinsV5; older selector commands remain available. V5 receipts expose checked
stage counts,total_weight and activation/draw accounting. Profile preparation
must bind the current source/build before any GPU run. HIP/SYCL unbuilt.

Preserved failures: routing RED missing XTC settings/schema upgrades; first
routing GREEN failed because its new fixture lacked a retained checkpoint,
corrected fixture then10/10 PASS; observer RED lacked reference dispatcher
and dropped CLI XTC overrides; receipt RED admitted floatTopK and invalid stage
counts, now corrected. Independent reference DRY/effective-zero bug reproduced
with valid second draw and fixed. The worker modified source-green-v4 in place;
its old receipt is not a frozen-source proof. A labeled reconstruction preserves
the former test bytes; final source-green-v5 was independently rerun and pinned.
Current root immutable stage xtc-integrated-v2/source passed629 tests; v2 removes one trailing blank line from the reference helper and reran the full suite/G0.
Earlier native-v3/v5 matching-ELF report was incorrect: receipts show distinct
32f572b/4ff8e70; finalv7 is195f8e4, newly compiled and linked. No stale build PASS.

Prior proposal/V4-selection raw backup completed with full member/readback:
box-git:/srv/data/git/private_context_cow.evidence/20261016-entropy-selection-proposal-v1/evidence.tar
88821760B,5905 members,SHA8066a1f309b9b31001d59bc7999318c8a909f0053d17b06187e0154e085776b6.
See PROPOSAL-SELECTION-BACKUP-2026-10-16.json. New XTC raw data still needs backup.
Original cumulative G1-G5 remain unqualified. Chat stays off; private only.

2026-10-16 latest integration checkpoint: consume-bound schema4 proposal
foundation passed585 combined CPU tests and G0 51/51, zero failures/skips,
source unchanged during execution. New proposals remain private until native
selected-token consumption acknowledges success. Canonical next_draw is passed
explicitly to the backend; accepted draw_count advances it exactly once.
Greedy draws0, positive-temperature proposals draw1 or2. Full-controller
hashing occurs at restore/configure; token-loop binding hashes only cached
base identity, epoch and cursor. CPU regressions catch the earlier per-token
full hashing/copying and missing draw_start. This adds plumbing, not public
XTC or GPU V5 support. Current ordinary schema1/2/3 paths remain available.

Unchanged native V4 individual-policy selection now passed on both Q4 and Q8:
22 comparisons each across8 cases, zero wrong tokens, no forward/prefill work,
exact parent/frontier bytes, clean native/process exits. This is selector-only,
not an additional continuation or speed qualification. First Q4 audit failed
because profile initialization cleared CTT_NATIVE_TRACE; corrected regression
uses the real helper, focused CPU7/7, and new GPU attempts pass. Preserved RED
and failed attempts remain evidence. See PROPOSAL-FOUNDATION-AND-SELECTION-
2026-10-16.json; original cumulative G1-G5 remain unqualified.

The1K/8K raw timing backup is complete and independently read back:
box-git:/srv/data/git/private_context_cow.evidence/20261016-entropy-timing-v1/evidence.tar
1353400320B,2432 members,SHA1420806c81e665ee3b7af74132e0b5b56cef2517e8ed5e3b7b2637cefe36f1dd.
ENTROPY-TIMING-BACKUP-2026-10-16.json retains the complete-stream/member proof.
Passing selection/proposal raw records need their own incremental backup.
XTC native CPU/build work is separate BUILT_NOT_EXECUTED; policy/reference and
backend/CLI integration are in progress. Chat remains off; private only.

2026-10-16 latest: Q4 combined Typical+DynaTemp+DRY passed the 8K
resident/restart campaign: 8192 prefix,512 suffix,128 outputs per branch.
Three measured repetitions after one warmup per branch. Median generation
92.39/91.90TPS (A/B), request1.941/1.954s, first consumed output399.3/400.2ms,
median inter-consumed10.81/10.90ms. All four process-separated stages and
command/wrapper exits passed; every native/Python child exited. Preceding audit
390 full-vector comparisons and eight timed final-frontier checks had zero
error; tokens/controllers matched. Timed calls had no prefix replay or extra
disk loads. Source9737850c and profile remain unchanged.

At1K/64/128, the same combination measured103.04/103.45TPS. The8K result is
about10-11% lower, with a larger question and different generated answers;
this is context/workload scaling, not an isolated sampler-overhead measurement.
See ENTROPY-Q4-TIMING-{1K,8K}-2026-10-16.json. No per-answer full durable
checkpoint write, startup, HTTP or per-token audit read is inside these timers.
The first8K attempt failed preflight before model load on a short fixture;
corrected fixture/builder provenance and failure records remain on llm-60.

Current engineering maturity estimates, not measured certification percentages:
G0 100%; G1 about90%; G2 about90%; G3 about90%; G4 about90%; G5 about70%.
Only G0 is formally PASS (51/51). Original cumulative G1-G5 are unqualified.
Static named-method inventory remains84/85: G1 27/27,G2 19/19,G3 16/16,
G4 11/11,G5 11/12. This is presence, not executed current-version passes.
The accepted matching-profile/batch-arrangement prototype contract does not
resolve original cross-arrangement G1 equivalence.

Remaining: broader controller/grammar restart combinations and original G1
numerical qualification; all crash publication stages and sustained pressure;
current-version randomized COW/leak/resource qualification; requalify G4's
11-case workflow with current engine/eviction/controller changes; G5-011
registered mutant method, full matrix,1000-program campaign, long soak,
current sanitizer and upgrade/rollback qualification. Actual Q4 ENOSPC on
checkpoint and canonical volumes, postcommit lost-ack restart and CUDA
allocation-error recovery already have focused passing evidence below.

The user accepts a below2TPS change at roughly100TPS in exchange for these
controls: no tuning campaign for that small difference. Continue correctness
and sampler integration. XTC schema4/nativev5 are isolated drafts; Mirostat2
and Adaptive-P remain unintegrated. Individual-preset selection audit is ready
but GPU-unrun. Normal chat stays off; private PC/box-git only.
New1K/8K raw timing evidence is not covered by the older entropy raw archive;
compact summaries are retained here, incremental raw backup remains pending.
Earlier entries below are historical.
2026-10-16 final bounded entropy result: combined Typical+DynaTemp+DRY
FOCUSED-PASS on Q4 and Q8, llm-60 GPU0. CPU564/564, G051/51; no final
failures/errors/skips/xfails. Q4 API128/64/8 and Q4/Q8 HTTP/CLI1024/64/16
process-separated campaigns passed 106 full-vector comparisons, maximum
logit error0, exact tokens/controllers. Both serving runs changed Typical/Dyna
settings after restart and recovered retry receipts. Three explicit strict
restore receipts evaluated zero saved tokens. Every stage/native process
exited cleanly. This is the combined configuration's bounded result;
standalone-preset GPU selection, throughput and long-context coverage remain
outstanding. XTC/Mirostat2/Adaptive-P are not serving-integrated.

Executed overlay source is byte-identical to Git9737850c (19 files). Final
evidence: ENTROPY-QUALIFICATION-2026-10-16.json,
ENTROPY-SOURCE-VERIFICATION-2026-10-16.json, ENTROPY-BACKUP-2026-10-16.json.
Private raw archive:520,960,000B,11984 members, all read back and verified,
box-git:/srv/data/git/private_context_cow.evidence/20261016-entropy-v1/evidence.tar.
SHA7b7425e5f8d1cc130be783bf07b83e198bf7d4fdb1a090fe206c3f5dd7bc6e3d.
No checkpoint payload/model archive. HIP/SYCL unrun, cumulative G1-G5
unqualified. Chat stays off; private only. Earlier entries are historical.

2026-10-16 subsequent integration: native v4, controller recovery and audit
observer are combined. CPU564/564 and G051/51 passed, no skips. Q4 real-GPU
API128/64/8 and HTTP/CLI1024/64/16 restart campaigns passed 68 full-vector
comparisons with zero error and exact tokens/controllers. Typical, DynaTemp
and DRY were enabled together; CLI continuation changed Typical/Dyna settings
without resetting other controller progress. All stage/native processes exited
cleanly. Q8 is running; no Q8 result is claimed here. Standalone presets and
new sampler performance remain unqualified. See SAMPLER-Q4-PROGRESS-2026-10-16.json.

Native ELF SHA621227440f4fc701095b274f7f15acdfdfbcee7806c45bd88b6531668de0e64d;
build receipt SHAfc6dc0eeee4d931f5ef0e0dca92f8cc7ffe715383164dbc3c147a58317f8c4ac.
Frozen execution source: llm-60 sampler-extensions-20261016-v1/entropy-integrated-v3/source
under /home/dflanag3/spatial-artifacts. New optional settings use v4 only when
active at positive base temperature; disabled/greedy paths retain old commands.
XTC/Mirostat2/Adaptive-P serving integration is outstanding. Earlier checkpoints
below describe their own frozen source, not this combined result.

2026-10-16 sampler integration checkpoint: Typical/DynaTemp shared policy,
controller, backend protocol, CLI and serving changes pass 547 CPU tests,
zero failures/errors/skips/xfails; frozen source hashes unchanged. G0 passed
51/51. This is CPU evidence only. Native v4 helper/builder integration is on
its own worktree; its CUDA runtime and the new Q4/Q8 inference campaigns have
not been executed. XTC, Mirostat2 and Adaptive-P remain standalone helpers,
not integrated serving capabilities. Original cumulative G1-G5 is unqualified.

Source-only worktree: context-cow-sampler-integration, branch
work/sampler-integration-20261016. Executed combined source on llm-60:
/home/dflanag3/spatial-artifacts/sampler-extensions-20261016-v1/entropy-combined-green-v2/source.
SAMPLER-INTEGRATION-2026-10-16.json records every CPU test ID, source hashes,
successful receipts and retained failures. The first broad attempt lost its
isolated journal environment in an administrative execv launcher; five old
CLI tests collided with prior operation IDs. The corrected launcher passed
538 tests; the subsequent combined source passed 547. No test assertions or
tolerances changed. A new ready-handshake regression also exposed and fixed
the previously missing v4 capability registration.

Middle-child independently recovered the committed-history bundle into a
fresh mirror and passed git fsck --full. Backup directory:
/home/dflanag3/context-cow-backups/windows-cleanup-20261016 (0700).
Duplicate tracked files were removed from six inactive working views via
sparse checkout; all dirty/untracked source hashes and Git statuses remained
unchanged. This recovered 2,941,227,008 bytes. Uncommitted new sampler work is
not covered by that historical Git bundle. Source-archive transfers have
separate SHA-verified removal receipts in context-cow-artifacts/cleanup-20261016.
Private only; chat server remains off.

2026-10-16 latest: DRY + temperature/Min-P/Top-K/Top-P FOCUSED-PASS on Q4
and Q8, llm-60 GPU0. Source5864d386 plus the separately hashed repetition
observer. CPU524/524 and G051/51; no final failures/errors/skips/xfails.
Q4 128/64/8 API restart and Q4/Q8 1024/64/16 HTTP/CLI restart passed:
106 full-vector checks, zero error, exact tokens/controllers. Three explicit
strict-restore receipts report zero forward tokens; both HTTP restart runs
performed only the12 new generated-token evaluations, zero prefix/suffix replay.
Both changed DRY strength/lookback on continuation without resetting other
settings or progress. Parent bytes remained unchanged.

Natural short answers invoked DRY without finding repeats. Separate Q4/Q8
real-native repetition fixtures changed one candidate score on each of three
choices (preset, greedy and single-legal-token support); all selections matched
the independent reference. Raw logits and parent bytes stayed unchanged;
selection did zero forward computation. These are score-copy/selection checks,
not extra fresh-model full-vector comparisons. No DRY throughput claim yet.
See DRY-QUALIFICATION-2026-10-16.json and docs/context-cow/DRY_SAMPLING.md.

Private raw backup:487,690,240B,9546 members, completely streamed back and
verified; archiveSHA bae7d9d13fd87c81d2239b4fc0323a9c84df771202736859200f3c2dffe95df7.
box-git:/srv/data/git/private_context_cow.evidence/20261016-dry-v1/evidence.tar.
No derived checkpoint payloads/model files are archived. Original cumulative
G1-G5 remain unqualified, HIP/SYCL unrun, chat stays off, private only.

User authorized parallel sampler development. Five isolated branches now exist
for Typical, DynaTemp, XTC, Mirostat2 and Adaptive-P. Pure helpers/tests are the
current work; none of these five is integrated or GPU-qualified. See
plans/SAMPLER-EXTENSIONS-2026-10-16.md for ownership, exact presets and order.

2026-10-16 final generation-settings result: Q4 and Q8 FOCUSED-PASS on
source commit 462ab815. Both HTTP/CLI restart campaigns and seven-policy
resident sweeps passed, with exact tokens/controllers and zero full-vector
logit error. Each serving campaign checked 38 frontiers. Strict restoration
evaluated zero saved-prefix tokens. Both settings-change restart cases passed.
CPU477/477, observer10/10 and G051/51 passed without skips. This is bounded
1024-prefix/64-suffix coverage, not cumulative G1-G5 qualification.

Three 512-output resident speed calls per model measured Q4
105.97/105.63/105.24 TPS and Q8 58.31/70.29/60.91 TPS at T0/.4/1.0.
These are single trials with one capture per call; only the leading audited
tokens/frontier were checked independently. They exclude startup and per-answer
durable disk saves, and do not qualify long contexts. Normal chat stays off.
DRY is the next requested feature and is not supported by this frozen result.
See GENERATION-SETTINGS-QUALIFICATION-2026-10-16.json for executed evidence.

2026-10-16 latest: configurable per-generation temperature/Min-P/Top-K/Top-P.
Q4 FOCUSED-PASS; Q8 is running. Current PC checkout `context-cow-sampler-serving`,
branch `work/sampler-serving-20261016`, base `55cdfa9a`. CPU477/477, focused
observer10/10, G051/51, no final failures/skips. Native v2 CUDA ELF built and
executed on llm-60/GPU0. Q4 HTTP/CLI: 1024P/64 suffix/16 outputs, restart after4
and change settings; 38 full-frontier checks, error0. Seven settings from one
resident Question matched fresh references exactly, including full controllers;
no prefix forward work or additional disk loads. Four-token settings-change
restart passed. Q4 speed smoke produced512 outputs each at T0/.4/1.0:
105.97/105.63/105.24 generation TPS, one capture/call, no prefix recomputation.
Only leading audited tokens/frontier checked in speed rows; not full512 oracle.

See GENERATION-SETTINGS-PROGRESS-2026-10-16.json and the generation-settings/CLI
guides. Raw evidence: llm-60 `/home/dflanag3/spatial-artifacts/sampler-serving-20261016-v1/`.
Failed harness attempts remain retained; none rewritten. Original gate tests,
reference equations and numerical tolerances unchanged. G1-G5 remain unqualified.
Production collector retired30,086,880,672B of old tmpfs checkpoint payloads;
canonical hashes unchanged, manifests/logs/frontiers retained. Chat stays off;
private PC/box-git only. Older entries below describe their frozen source.

2026-10-16 latest: Min-P FOCUSED-PASS on private branch
`work/minp-integration-20261016`, base `1a94ac67`. Q4 and Q8 passed plain
Min-P and REVIEW GBNF + Min-P on llm-60/GPU 0, FP16 KV. Preset:
temperature 0.70, min_p 0.05, top_k 0, top_p 1.0, repetition penalty 1.0.
Successful scopes: Q4 128/64/8; both models 1024/64/up-to-16 outputs.
There were 226 audited full-vector comparisons and 32 timed final-vector checks,
all exact; tokens/full controllers/history matched. All 15 strict restores
performed zero forward-token work. Parent bytes remained unchanged. Native
sampling calls and logical input byte counters checked for 628 choices/52 rows.
CPU 403/403, observer 4/4, G0 51/51, no final failures/skips/xfails.

Resident generation medians: Q4 plain 117.28/117.36 TPS, GBNF 115.11/111.46;
Q8 plain 91.46/90.53 TPS, GBNF 82.33/65.81. Complete short requests took
0.492–0.604 seconds. GBNF B ended at six outputs; other medium branches reached
the 16-token cap. These are short 1K fixtures, not long-context or matched
overhead measurements. The first truncated tiny fixture ended after one token;
its failed result and exact observer source are retained. No numerical
tolerance was changed. Plain-resume EOS binding was fixed after a failing test.

See MIN-P-QUALIFICATION-2026-10-16.json, ../../../docs/context-cow/MIN_P_SAMPLING.md
and MIN_P_RESULTS_20261016.md there. This supports the Python branching API and
audit CLI; ordinary serving/CLI sampler integration remains outstanding.
Long-context Min-P, real-GPU idle expiry, broad fault/controller coverage and
original cumulative G1–G5 remain unqualified. Cross-arrangement equivalence
remains an accepted prototype limitation. Chat stays off; private only.
Earlier entries below describe their respective frozen sources.

Private raw backup verified by complete streamed readback: 618,618,880-byte
archive at box-git:/srv/data/git/private_context_cow.evidence/20261016-min-p-v1/evidence.tar,
SHA-256 590e79a65d6b17a52bd83125985c2cc688d5c9ec10ee82cc19aea212ad597bab.
All 4,949 members verified, no extraction. Frozen sources, final ELF/build
receipts, reference vectors, failures, raw measurements and campaign helpers
are included. Derived `.state` payloads remain on llm-60 and are excluded from
this archive. See MIN-P-BACKUP-2026-10-16.json.

2026-10-16 latest: Q8 greedy spot FOCUSED-PASS on the preceding frozen source,
firstGPUattempt,7231P/512+488suffix/32outputs;18checkedvectors/error0 and exact
tokens/fullcontrollers; allprocessesterminal. Generation82.11/82.47TPS,
workflow0.985/0.979s,firstconsumed~0.46s. No64K/fullQ8certification claim.
See GRAMMAR-Q8-SPOT-QUALIFICATION-2026-10-16.json and docGRAMMAR_Q8_SPOT_20261016.

Optional RAM/disk idleexpiry integrated: combinedCPU363/G051 PASS,0skips,
20new focusedcontrols (realthreads/files, syntheticmodel); realGPUexpiry/replay
UNRUN. User test/build setting1800s via --checkpoint-idle-seconds, defaultNone;
canonical history stays, activeleases/dirtycopiesprotected. Fullsource/testIDs
in IDLE-EXPIRY-QUALIFICATION-2026-10-16.json. Additional8old buildfiles removed,
283038000B, afterstat/hash/open-processchecks; currentprofileclosurekept.
Oldcachecleanup265317737620B/165stores with canonicalhashesunchanged. Free~230GiB.
Q8/idle rawprivate archives independently streamed/readbackverified; receiptJSONs
beside qualifications. Chatstaysoff. NoGitHubpublication, originalG1-G5unqualified.

User now authorized Min-P-only and GBNF combination. Pythonfullvocabreference11
CPUtests and nativehelper4CPUtests pass; controller/driver/build/integration
inprogress, NO realGPU-MinP pass. Workers/taskpaths in CURRENT-HANDOFF;
declared contract ../plans/min-p-v1.md. Fullsupport, MinPbeforetemperature,
hostbranchHMACu53cursor, greedy unchanged; no silent top64 substitution.

2026-10-16 native grammar selection: FOCUSED-PASS on private branch
work/grammar-native-select-20261016 in context-cow-grammar-native-select,
baseb139911e. Q4 short greedy GBNF generation102.51-105.18TPS; whole request
medians0.339-0.524s for10-29tokens,7231prefix. C++ worker checks full finite
frontier and selects legal raw argmax with lowest-ID ties; transient grammar
mask31,040B replaces per-token993,280B frontier files/Python scan. Hashes retained.
CPU320/320,G051/51;63 native-vs-host token choices exact;24 completed-action
plus5 restart final-vector comparisons error0, exact tokens/controllers. Both
strict restores0forward. All owned processes terminal. No long-output/context,
Q8, ordinary-serving grammar or cumulativeG1-G5 qualification; validation tax
against a matched native-only control remains unmeasured. See qualification JSON
and ../../../docs/context-cow/GRAMMAR_NATIVE_SELECTION_20261016.md. Chat off,
private only. Prior measurements below are historical.

Raw archive223324160B SHAc14ddd7225fbf14d607133ce4e99653d6ba6117be295271070ab5f820df03f05
on private box-git;4412 members independently streamed/read back,0extracted.
See GRAMMAR-NATIVE-SELECTION-BACKUP-2026-10-16.json. Final ELF, raw63 audit
vectors/masks, source/build receipts, failure records and inspected charts backed.
Current derived .state files retained only llm-60; originals/preceding speed
roots retained. Global model/hash policy and shared inference venv unchanged.

2026-10-16 request-owned grammar controller: FOCUSED-PASS on private branch
work/grammar-speed-20261016 in context-cow-grammar-speed, basef9e979f4.
Measured dominant cost: per-token controller copy/validation. Q4 constrained
generation medians11.49-13.09TPS ->23.14-30.45TPS across four short actions.
READ controller43.03ms/token ->0.044ms/token; full validation at boundaries.
No native kernels, hashes, controller format or sampler changed. CPU304/304,
G051/51, no failures/skips/xfails. Baseline/candidate40 plus restart5 final-vector
comparisons all error0, exact tokens/controllers. Both strict restores0forward.
Final frontiers sampled; no new independent full-history oracle/G1-G5 claim.
Host selection now dominates; native-speed grammar parity not established.
See GRAMMAR-SPEED-QUALIFICATION-2026-10-16.json and
../../../docs/context-cow/GRAMMAR_SPEED_20261016.md. Jobs terminal, chat off,
Q8 deferred, private only. Earlier measurements below are historical.

New raw archive109373440B SHA6b2812e72ad49b3d1e2a31ed630ec0074e030250d9019a5194f47a6536de0944
on private box-git,5097 members independently streamed/read back with no extraction.
See GRAMMAR-SPEED-BACKUP-2026-10-16.json. Derived .state files excluded; current
restart checkpoints remain llm-60. Obsolete old-v1/v2 numerical eviction freed
923894265B without canonical changes; final-v3/original three roots retained.

2026-10-16 static Grammar-First is FOCUSED-PASS on private branch
work/grammar-first-20261016 in context-cow-grammar-first. Combined CPU297/297
(41 grammar/controller/probe cases), G051/51, no failures/skips/xfails in final
runs. Real Q4 CUDA with the 7,231-token code prefix completed READ/EDIT/TEST/
FINISH actions:13/29/11/10 consumed outputs including EOS. New Python/native
processes strictly restored both P and a four-generated-token READ checkpoint
with zero forward work. Resumed controller/tokens and five final full-logit
comparisons were exact, maxerror0. Both process pairs exited0 and are absent.
No tools executed. This compares uninterrupted/restarted matching operators;
it does not qualify an independent full-history grammar oracle or G1-G5.

The selected-token native command was missing its execution receipt. An isolated
driver build now emits actual position/count/chunks after successful consumption
and advertises consumed-selected-receipt-v1. Old binaries are rejected before
grammar work. Backend model/tokenizer identity is checked, not just vocab length.
The first missing-receipt failure and heartbeat-path collision are retained;
corrected one-command GPU campaign v3 passes. CPU child-import launcher failures
are retained; complete source-path propagation fixed them without test changes.

Static GBNF only; grammar schema2 is greedy-only. Branch A entering TEST while
B keeps EDIT parser/repetition progress is tested. Definitions are identified by
hash; matchers are derived independently from canonical scope tokens. Host owns
authorization/semantics/tool execution and durable workflow results. New path
measured11.1-12.7 generation TPS for these short actions, with full-logit reads
and Python mask/controller processing; native-speed grammar parity is not claimed.
Default native greedy serving is unchanged; no Q8 or serving-grammar integration
was qualified here. See GRAMMAR-FIRST-QUALIFICATION-2026-10-16.json and
../../../docs/context-cow/GRAMMAR_FIRST.md. Chat stays off; private only.

Separately, private e13e6678 records the actual evicted-prefix CLI campaign:
CPU13, three8-output answers, four uncached fresh references,25 vector comparisons
at error0; A recomputes7231+512+8 with one notice, B only488+8, retry0work.
Private archive60293120B SHA6d58ef47813a76b8827dfe2a10a235eacf1882b50c319a292def942f09408e19
was independently streamed back and verified (543 members), with no extraction.

Requested Min-P profile temp0.70/min_p0.05/top_k0/top_p1 is NOT implemented or
qualified in this grammar path. Inspected CUDA sampler.cu sampled_k caps an
off/wide top-k at64, so that native setting cannot yet be called full-vocabulary
Min-P alone. Source finding and requested profile are retained separately from
the completed greedy-GBNF results.

2026-10-16 Q4 complete CLI three-tree campaign is FOCUSED-PASS. Actual unchanged
CLI -> COW HTTP -> native backend: 32 generations, all 128 outputs (4,096 total),
three root source bundles (7,231/7,845/8,087 tokens), two questions each. Independent
fresh references pass 818 full-vector comparisons at error 0: 780 fresh repeats,
six candidate saved prefixes, 32 candidate finals. All tokens, greedy controller
records and canonical histories match; source prefix bytes unchanged; no prefix
forward work. Logical retry retains the previous future. Two clean HTTP/native
lifecycles and 12 fresh processes exit 0; all 16 PIDs absent. Combined harness
CPU22 and G0-51 pass, no skips. This supersedes the pending longer-CLI statement
in the earlier smoke entry below, not original cumulative gate requirements.

Alternating-tree medians (18 requests): TTFT 0.785 s, steady arrivals 117.44 TPS,
per-request median gap 8.51 ms/p95 gap 8.55 ms, request-to-durable 2.865 s. Native
reuse (three, tree2/A) TTFT 0.406 s/117.28 TPS/2.534 s durable; process-restart
disk (three A questions) TTFT 1.337 s/115.23 TPS/3.453 s durable. Different
fixture groups are not a storage-tier-only experiment. Native preparation
share ~5.2%; full hashes
remain enabled. This is not total validation overhead. Observer overhead median
-.075% across three pairs does not exceed the8% reporting threshold; no speedup
claim from that small negative value. Last-token-to-durable is about one second.

Internal RAM-pool peak accounting4,170,959,892B and disk maxfile accounting
3,302,817,655B exclude model storage and are not physical RSS/VRAM peaks. Chart
and full scope: docs/context-cow/Q4_CLI_THREE_TREES_20261016.md. Exact receipts:
Q4-CLI-THREE-TREES-{PRIMARY,QUALIFIED}-2026-10-16.json. Compact private archive
194,344,960B, SHAd9baaa04ca96ae6b22818a7e3716e8c679021615aa61ca218ff3d72e78ca6efa,
1,010 members independently read back/hash-verified; no extraction, model or
native.state payloads. Original checkpoints/full reference arrays remain on
llm-60. No cleanup/next campaign scheduled. Q8 deferred; chat off; private only.

Next test several clients while prior consumed state persists in the background,
with one active GPU computation and explicit durable receipts. Then extend
complete-client pressure/crash/disconnect coverage before longer repeats. Original
G1-G5 remains unqualified; normal ordinary-cache disagreement remains separate.

2026-10-16 actual CLI smoke is FOCUSED-PASS on the integrated Q4 profile:
7,231 saved prefix tokens, 512 new question tokens and eight consumed outputs.
Forward=520/prefill=512 proves no saved-prefix computation. Tokens, canonical
history, full greedy controller, saved-prefix and final frontiers match the
independent uncached reference; 12 full-vector comparisons, max error 0.
Original prefix bytes unchanged; local completed-operation journal retry
returns the same receipt. HTTP/native and two oracle PIDs exited/are absent.
The 2.346-second CLI process interval is a short whole-request sample, not TPS.
See Q4-CLI-TREE-SMOKE-PRIMARY-2026-10-16.json and its reproducibility directory.
The revision-zero and missing read-lease-argument harness failures are retained;
neither is a model mismatch. Fresh G0 rerun 51/51, command/wrapper 0/0.
Three-tree TTFT/TPOT, longer requests and event-observer GPU validation remain
pending. No cumulative G1-G5 promotion; Q8 deferred, chat off, private only.

2026-10-16 Q4 automatic CUDA allocation-failure recovery is FOCUSED-PASS,
including independent numerical/source audits. The same HTTP service now
preserves the original error, closes the poisoned native child before starting
a distinct replacement, waits for healthy state, and serves a new operation.
The failed operation is not automatically retried or acknowledged as durable.
A separately forked branch also resumes after a clean HTTP/native restart.

Two real-GPU fixtures passed: 128+4 consumed tokens and 7,995+4 (7,999) consumed
tokens. Each subsequent continuation consumes eight outputs with forward=8,
prefill=0, one durable branch revision, exact independent-reference tokens and
full greedy controller, and zero final-logit error. Original canonical records,
branch head, manifest and full payload bytes remain unchanged. Tiny lifecycle
elapsed 65.441 seconds; target 68.805 seconds, including startup, deliberate
pressure and shutdown, not throughput measurements. Pressure helpers held and
released 11,379,146,752 / 11,228,151,808 bytes; one actual cuMemCreate OOM 2 per
fixture. Old children exit -9 after poisoning; replacements and independent
restart children exit 0. Both HTTP services and helpers exit 0, all six owned
PIDs absent per fixture. All campaign and independent-audit wrappers exit 0/0.

Target independent audit checks 18 fresh/preserved vector pairs plus both
resumed final frontiers (20 full-vector comparisons), max error 0. Tiny has its
prior 18-pair fixture audit plus a separate two-frontier recovery audit. This
checks final resumed frontiers and every returned token/controller/history;
it does not assert every restored intermediate logit or arbitrary arrangements.
Target source payload is 327,985,908 bytes. Each target continuation loads
326,992,628 native bytes, copies 75,497,472 and device-hashes 1,736,441,856 bytes,
with zero integrity mismatches. These are work counters, not peak-memory claims.

Reviewed production fix and strict harness are integrated on feat/model-free-fleet
through 62b4e466; API hashes exactly match the frozen GPU-tested candidate:
coordinator bb6a1f8d, backend d692e003, native 4bd5d715, profile a7d53c45,
execution fed7e7d5. Combined checks pass focus81, HTTP141 and G0 51, zero
failures/errors/skips/xfails. Actual source import paths/hashes and unchanged
source manifests are retained. See Q4-CUDA-RECOVERY-{TINY,8K}-PRIMARY and
Q4-CUDA-RECOVERY-INTEGRATED-{FOCUS,HTTP,G0}-2026-10-16.json.

Preserved setup failures: first tiny attempt stopped before fault injection
because a browser-history helper required presentation metadata; corrected
runner reads leased canonical Store state and uses existing plain token forks.
The first integrated HTTP source package omitted strata_tokenizer and stopped
before discovery; the new package includes tracked Python dependencies and
passes unchanged tests. Earlier faulty durable-event guards remain in their
historical stages. No backend, registered assertion or tolerance was weakened.

The old baseline FAIL-RECOVERY remains valid for its prior source/profile.
Q4 only; Q8 deferred; chat server off; private PC/box-git only. Raw recovery
evidence is backed up to private box-git: 86,947,840-byte archive, independent
readback verifies all 765 regular members (86,138,771 bytes), transfer/readback
command/wrapper exits 0/0. See Q4-CUDA-RECOVERY-BACKUP-PRIMARY-2026-10-16.json.
Numerical .state and model files are excluded; retained originals stay on
llm-60. Cumulative G1-G5 remains unqualified. Remaining work includes wider crash/controller/pressure coverage
and current-version end-to-end speed/client qualification; goal stays active.

After verified backup, only the completed tiny/target child checkpoint manifests
and their unique payloads were evicted: 450,928,640 allocated bytes freed.
All 40 checked canonical files and both original prefix manifests/payloads are
unchanged. Raw vectors and executed audits remain; complete child-payload
re-audits now require recreating those derived states. No inference job is live;
chat remains off. See Q4-CUDA-RECOVERY-COMPLETED-CHILD-EVICTION-2026-10-16.json.

Next practical ticket: use the existing CLI/HTTP workload tooling to requalify
several independent codebase trees on the integrated Q4 profile, one active
request, with fork/retry, RAM/disk switching, client TTFT/TPOT and durable-ack
latency. Inspect run_cow_multi_client.py's presentation-bound fixture needs
before reusing it; the token-only recovery fixture is not a browser namespace.
Keep numerical checks independent and preserve the greedy/profile scope. Do
not restart chat, run Q8, or publish publicly. Recheck physical disk headroom
before scheduling new checkpoint-producing runs.
2026-10-16 worker-recovery candidate now has a fresh, source-bound Q4 fixture
and independent numerical references. Coherent frozen runtime/profile v3
selects candidate coordinator bb6a1f8d and backend d692e003; profile SHA
 a7d53c45ebd7a1aa841ee10a7f5ef55472d5c761be928551a176b94f7d3f1755,
execution ID fed7e7d5e4b2405fc75e6d300deef7576fe4a0a8ddec88841331144568ada450.
Actual selected-closure and imported-path checks pass. Model contract, weights,
execution settings and hardware match the base exactly; native binary remains
4bd5d715. Model checks reuse 15 receipts with zero model bytes hashed. This
profile is not broad numerical/G1 qualification. V1's stale selected-closure
binding and V2's read-only-copy setup failure remain recorded; neither ran
inference. No old checkpoint is retagged or imported into fixture preparation.

The new GPU producer prefills 128 tokens using the native batched path, consumes
four greedy outputs, saves an active 132-token checkpoint (122,511,368 bytes),
and exits native 0. Two separate uncached oracle processes each compute the
same base and 12 generated tokens, exit 0 and agree at all 12 generated
frontiers. Prepared base/P4 frontiers also match. Primary read-only audit checks
18 full-vector pairs, all byte-identical, max error 0, including the saved
payload's frontier tail; exact canonical inputs and stored controller export
are verified. The reference helper also compares the full greedy controller.
All three native PIDs are absent. Reference emits 12 uninterrupted outputs;
producer/recovery boundaries are 4+8 under the same native operator sequence.
No arbitrary batch-arrangement equivalence claim. See
Q4-RECOVERY-CANDIDATE-TINY-REFERENCE-2026-10-16.json. This does not yet test
restoration or allocation-failure recovery on the candidate profile.

Current candidate bytes also pass 141 synthetic HTTP/control tests, command/
wrapper 0/0, imported API hashes checked and Python sources unchanged. Initial
HTTP test packaging omitted a browser helper and template; later one child
lacked inherited PYTHONPATH. Those setup failures are retained; tests are
unchanged. The producer's first reference attempt failed before oracle startup
on a tokenizer-constructor call; V2 uses verified Tokenizer.from_gguf and its
actual no-model preflight passes. Corrected reference command/wrapper are 0/0.
See Q4-RECOVERY-CANDIDATE-HTTP141-2026-10-16.json and reproducible scripts.

The strict same-service allocation-recovery runner is under separate review,
not GPU-executed. It must prove original error delivery, observed old-child
exit, a healthy replacement under the unchanged HTTP PID, one durable branch
move after eight consumed outputs, and a separate branch after clean restart.
Tiny must pass before expanding to the 7,995+4 consumed target fixture. Root
owns GPU launch; chat stays off and no GPU job is currently live. Q8 remains
deferred. Cumulative G1-G5 remains unqualified; goal remains active.

After verified compact backup, only the completed old-profile OOM test's child
numerical checkpoint/manifest was evicted (328,204,288 allocated bytes freed).
All 15 audited canonical files and original prefix checkpoint remain unchanged.
See CUDA-OOM-COMPLETED-CHILD-EVICTED-2026-10-16.json. New raw fixture/reference
and HTTP evidence is retained on llm-60 under q4-cuda-recovery-20261016-v1;
its 43,304,960-byte private archive now passes independent readback: all 465
regular files and 42,832,940 member bytes verified, transfer/readback exits 0/0.
See Q4-RECOVERY-CANDIDATE-BACKUP-PRIMARY-2026-10-16.json. Code/summaries are
privately committed; no GitHub or upstream publication is authorized.

2026-10-16 actual Q4 CUDA allocation-failure baseline is FAIL-RECOVERY.
The no-model preflight passes after separating the HTTP source pin from the
profile-selected API source closure. Native cuMemCreate reports actual CUDA
OOM 2 during private-tail preparation: one SUT driver/OOM failure, zero forward
or prefill work, zero new capture and no failed-operation durable receipt or
branch move. The original 7,999-token source and 327,985,908-byte checkpoint
remain unchanged. Helper allocates/releases 11,228,151,808 bytes (5,354 handles),
exits 0. The baseline adapter hides the native cause as an invalid token event
and retains a poisoned worker: a new same-service operation also fails.
Explicit fresh service/native restart succeeds with eight consumed outputs,
forward 8/prefill 0, loaded 326,992,628 bytes, copied 75,497,472 bytes and hashed
1,736,441,856 device bytes with zero integrity mismatches. First native exit is
-9, clean restart native exit 0; both service exits 0, command/wrapper 1/1.
All five owned PIDs are absent; GPU idle and chat server remains off.
No fresh numerical oracle or live GPU parent audit after poisoning ran;
numerical maximum is null. Whole experiment is 47.282 seconds, not a speed
benchmark. Independent read-only audit passes without turning the failing
recovery result into PASS. See CUDA-OOM-Q4-PRIMARY/QUALIFICATION-2026-10-16.json.

Worker replacement candidate is private commit 11cf9976 on
work/luna-native-terminal-error, separate from main. Primary review reproduced
three CPU cleanup failures, corrected ownership through malformed-profile and
trace failures, and retained any unproven child for final shutdown. Fresh
frozen sources record actual imported paths/hashes and identical full source
manifests before/after execution: focused 63/63 and G0 51/51 pass, exits 0/0.
The earlier worker 59-test claim cannot qualify current bytes: its staged
source was overwritten; the subsequent 60-test run failed. Historical logs
remain and the proposal explicitly withdraws that qualification. The final
candidate is GPU-UNQUALIFIED and not integrated. Main API/native/profile bytes
remain unchanged. Next: derive a new candidate API execution profile and create
a fresh compatible prefix, then exercise automatic same-service replacement
and independent continuation checks. Never relabel the old checkpoint.

The 17,111,040-byte compact baseline/CPU archive is on private box-git under
20261016-q4-cuda-oom-baseline-cpu-replacement-v1. Independent readback verifies
all 588 regular members, 16,490,885 bytes, no links or extraction. Transfer and
readback wrappers are 0/0. Scope excludes model/numerical state payloads and
complete historical stages; original artifacts remain on llm-60. See
CUDA-OOM-Q4-BACKUP-PRIMARY-2026-10-16.json. Q4 only, Q8 deferred, private only.
G0 remains PASS; cumulative G1-G5 remains unqualified. Goal stays active.

The earlier preparation/helper archive (133,120 bytes, 47 members) also passes
independent readback. Its sender wrapper exited 1 after publication because a
final local cat used a CRLF-contaminated path; successful readback does not
change that exit. New baseline backup and readback both exit 0/0. The original
GPU attempt stopped before model startup on the incorrect HTTP-closure guard;
the later CPU v4 attempt stopped on a new test syntax error. Corrected frozen
v5 CPU16 and actual no-model preflight pass before GPU attempt 2. Those setup
failures are retained and do not count as backend/numerical failures.
2026-10-16 canonical branch-reference ENOSPC/retry is now FOCUSED-PASS on Q4.
The adaptive filler first passes a real model-free ext4 control with zero
available bytes and unchanged canonical file hashes; CPU controls pass 20/20.
GPU attempt 2 then rejects a 2,421-byte reference write with actual errno 28,
emits one original-cause error and no durable acknowledgment, retains old
reference/source bytes, and retries the same prepared checkpoint without any
native trace work or duplicate move. A following eight-output request succeeds.
Independent read-only full-payload/canonical/controller audit passes: 7,999
saved prefix tokens, 16+8 outputs, 24 forward tokens, zero prefix prefill,
654,403,112 loaded-file bytes, 150,994,944 copied bytes and zero integrity
mismatches. HTTP/native and command/wrapper exits are all 0; both PIDs absent,
mounts/loop removed. G0 reruns 51/51. No fresh numerical oracle ran (max null);
27.45 seconds is whole experimental elapsed time, not throughput. The first
attempt and audit-shape correction remain recorded. See
CANONICAL-ENOSPC-Q4-PRIMARY/QUALIFICATION-2026-10-16.json. Production/profile
bytes remain unchanged. Actual GPU allocation-error recovery is next; broader
crash/pressure/controller campaigns and cumulative G1-G5 remain outstanding.
Both compact evidence archives are receiver-verified and independently read
back (217 files each). The completed image and two derived child checkpoints
were then evicted, freeing 719,978,496 allocated bytes; 66 canonical metadata
files and the original source checkpoint remain hash-verified. See
CANONICAL-ENOSPC-PRIVATE-BACKUP/BACKUP-PRIMARY and COMPLETED-CACHE-EVICTED.

2026-10-16 canonical-volume attempt 1 is FAIL-HARNESS-PRE-RELEASE, not a
backend ENOSPC result. The corrected dependency preflight passes, then Q4
generates 16 consumed outputs and saves a valid 328,403,764-byte candidate.
The filler receives kernel ENOSPC, but after fsync the filesystem still reports
417,792 available bytes. The strict zero-available guard aborts before releasing
the branch-reference writer. There is no release marker or writer-error event.
The old branch/reference and source full bytes remain unchanged. Independent
read-only export/audit verifies the candidate, all original bytes, no filler or
stage files, HTTP/native exits 0 and both PIDs absent. Command/wrapper are 1/1,
mount cleanup is 0; native work is 16 forward tokens and zero prefix prefill.
Numerical max error is null (no fresh oracle). See
CANONICAL-ENOSPC-ATTEMPT1-PRIMARY-2026-10-16.json. G0 reruns 51/51. The 19 CPU
harness controls passed but did not model ext4 allocation reservations; the
next correction must pass a model-free real-ext4 filler check before another
GPU run. Preserve the zero-available requirement. Initial code is integrated
as cc66e9ea; production API, engine and profile are unchanged.

The actual CUDA pressure helper now builds standalone against CUDA 13.2;
binary a3d2690d, build command/wrapper 0/0. This is compile-only: no helper
execution, CUDA initialization, allocation failure or serving recovery result.

2026-10-16 next recovery ticket: canonical branch-reference ENOSPC, not another
checkpoint-payload exhaustion run. Source is isolated on
`work/luna-q4-canonical-enospc` at `context-cow-q4-canonical-enospc-luna`.
A new 64 MiB ext4 fault image and independent 9,974,693-byte metadata copy are
prepared on llm-60 under `q4-canonical-enospc-20261016-v1`; checkpoints stay on a
separate host volume. Input source payload is a hash-verified immutable hardlink,
not a copied model. Root owns launch/mount/GPU; CPU RED and construction of the
new driver are in progress. No canonical-volume GPU test has run yet. Pool
budgets remain 96 GiB RAM/128 GiB disk. See CANONICAL-ENOSPC-PREPARATION.

Independent source/build-input review identifies an actual serving recovery
risk to exercise next: the native generate loop emits a terminal error and
continues, but the Python greedy iterator treats that as an invalid token and
poisons its pipe. The coordinator retains that worker. Whether CUDA OOM permits
same-process restoration remains unexecuted. Existing direct native/G3 pressure
fixtures do not qualify this HTTP greedy route. See CUDA-ALLOCATION-SOURCE-REVIEW.
Do not claim automatic worker recovery or modify malformed-response fail-closed
checks without separate focused evidence. No backend/profile change is made.

2026-10-16 real Q4 checkpoint-volume ENOSPC/retry is FOCUSED-PASS. Corrected
harness driver `2a68537e` (integrated `7c91abea`) completes in 29.469 seconds;
command/wrapper and HTTP/native exits are all 0. Kernel errno 28 rejects a
331,328,756-byte checkpoint. Client receives exactly one original-cause error
and no durable/complete acknowledgment. The old branch stays unchanged; after
freeing the owned filler, the same operation publishes the exact prepared
payload with no additional native trace work. A following request saves eight
more outputs. Independent read-only byte/canonical/controller audit passes:
7,999-token saved prefix, 128 failed-save outputs plus 8 following, native
forward work 136, prefix prefill 0, integrity mismatches 0. Original and both
new complete payloads are hashed; native loaded-file bytes total 657,328,104.
This is recovery evidence, not a resident-only throughput measurement.

Actual result: llm-60:/home/dflanag3/spatial-artifacts/q4-enospc-harness-20261016-v1/
gpu-q4-enospc-v3/probe-result/result.json. Primary audit is ENOSPC-Q4-PRIMARY-
2026-10-16.json (SHA 84f52fa3). Private mount/loop are removed, all inference
PIDs absent. The completed disposable image was then evicted after verified
private backup, freeing 1,564,143,616 allocated bytes. All 73 canonical files,
exported manifests and the original source checkpoint remain unchanged; the
test image itself is no longer restorable. See ENOSPC-COMPLETED-IMAGE-EVICTED.
CPU harness 16/16 (final strengthened suite) and G0 51/51 pass, no skips.
Private backups and supplements are receiver-verified and independently read
back member-by-member; see ENOSPC-PRIVATE-BACKUP and ENOSPC-*-BACKUP-PRIMARY.
No fresh numerical oracle ran (max error null); canonical-history-volume ENOSPC, actual inference OOM, other crash
stages and cumulative G1-G5 remain outstanding. Q8 deferred, chat off. Failed
attempts remain recorded below; their statuses are not the latest outcome.

2026-10-16 ENOSPC attempts remain FAIL, not a backend finding. The missing
output parent is fixed in launcher v4. The next attempt reaches real Q4
execution (128 forwards, no prefix prefill), then the harness calls an undefined
`_atomic_json` after filling its private volume and before releasing the writer.
Failure-result serialization also hits that helper, leaving no result.json.
Both wrapper/command exits are 1. Cleanup unmounts/detaches successfully; an
independent read-only remount verifies the full source payload/manifest/object,
no filler or stage files, and both inference PIDs absent. See ENOSPC-Q4-HARNESS-
FAILURES-2026-10-16.json. Repair and a new frozen run are required. No native/API,
profile, tolerance or registered assertion changed. Q8 deferred, chat off.

Current source inventory finds 84 of 85 named acceptance methods: G1 27/27,
G2 19/19, G3 16/16, G4 11/11, G5 11/12. G5-011's registered mutant-campaign
method is absent, despite separate mutant evidence. This is static code
presence only; it establishes neither discovery nor current gate qualification.
See GATE-SOURCE-INVENTORY-2026-10-16.json. Earlier entries below are historical.

2026-10-16 real Q4 postcommit crash/lost-ack is FOCUSED-PASS at `cc9a1da5`
(worker `12782006`). Store CAS and full checkpoint are observed before any
durable/complete client event; SIGKILL ends the owned HTTP/native group.
New processes replay the exact operation receipt without native commands or a
second branch move. A following request restores the saved computation and
consumes four outputs with zero prefix prefill. Raw forward counts are 17 before
crash (warmup 1 + target 16) and 4 after restart. The checkpoint is 328,409,912
bytes; all source/parent/target/following bytes and token ancestry are audited.
The first saved boundary contains 8,000 tokens. This run has no fresh numerical
oracle, peak-memory qualification or isolated performance comparison.
The original native child was initially observed as exited/zombie, with its
exact wait status unavailable; primary readback later finds all four PIDs absent.
Restarted HTTP/native both exit 0, runner exits 0/0. Fifteen harness CPU methods,
actual dependency preflight and G0 51 pass. See Q4-POSTCOMMIT-RESTART and
POSTCOMMIT-Q4-PRIMARY; the failed first attempt remains below. Actual COW ENOSPC,
other crash stages, CUDA allocation failure and full controllers remain open.

2026-10-16 bounded host allocator checks pass 2/2: only the tracer-owned child's
RLIMIT_AS is constrained, mmap returns observed ENOMEM, and its subsequent
64 MiB allocation succeeds after exact limit restoration. The unlimited control
has no failed allocations. Both child/tracer cases exit 0. This is not global
RAM pressure, CUDA OOM or full-service recovery; see HOST-ALLOCATION.
The first actual Q4 postcommit harness attempt fails after one successful
warmup output, before the target request/crash, on an uninitialized Store local.
Native exit is 0 and both PIDs are absent; the HTTP exit receipt was discarded
by that harness version and remains unknown. See POSTCOMMIT-Q4-PRECHECK-FAILURE.

2026-10-16 lost-ack CPU regression is integrated at `9c40ad97` (worker
`4868c182`). A real Store.move commits while its durable future remains pending;
the client disconnects, HTTP/coordinator objects are recreated, and the same
answer POST recovers the original receipt with no additional synthetic model
work or branch revision. Changed arguments under the same ID retain the existing
explicit HTTP 400 rejection. Focused 1, separate serving 141 and G0 51 pass with
no skips. The primary reread verifies raw exits/results and all 12 recorded
runtime dependencies against current main. Three setup errors are retained;
none was a backend behavioral RED. This is one-process CPU object recreation,
not the still-unexecuted real Q4 process-kill campaign. See POSTCOMMIT-RESTART.

2026-10-16 infrastructure checkpoint: a private 64 MiB loopback ext4 filesystem
actually reaches kernel ENOSPC as uid 1000, preserves a retained canary and
accepts a verified 1 MiB write after space is freed. Both runner exits are 0;
the private mount and loop attachment are removed. The backing file is retained.
This qualifies only the bounded filesystem-full test mechanism: no COW writer,
model or GPU ran. See PRIVATE-EXT4-ENOSPC-CAPABILITY-2026-10-16.json. Actual COW
ENOSPC recovery and postcommit crash/lost-ack tests are still outstanding.

Q4 real checkpoint-write failure and same-operation retry are FOCUSED-PASS
(2026-10-16, llm-60 GPU0). A real kernel RLIMIT_FSIZE error rejects a
331,334,904-byte payload. The connected client receives one error with errno
27; no partial payload/manifest or false durable acknowledgment is published.
Parent/source bytes and old branch heads remain unchanged. After restoring the
owned service's limit, retry publishes the exact prepared payload with no new
native trace work and one revision advance. A following request consumes eight
more outputs. Total forward work is 137 (warmup 1, failed request 128, following
8), prefill work 0; both processes exit 0. Total native serialized reads are
657,334,252 bytes across the initial warmup and following request, so this is
not a pure resident-cache comparison. No new numerical oracle ran. See
PUBLICATION-Q4-KERNEL-FAULT-PRIMARY and PUBLICATION-Q4-QUALIFICATION.

HTTP errors now distinguish backend writes from socket failures, and the
durable future supplies one terminal response. The duplicate-error regression
first fails twice among 28 CPU executions, then all 28 pass. The complete
serving verifier passes 141, G0 passes 51; suite counts overlap. Original
cancellation assertions are unchanged. An attempted valid TCP half-close
extension passes its two new cases but regresses an existing cancellation
test; that candidate is rejected and privately retained as `1da14c37`.
Half-closed clients remain unsupported. Real ENOSPC, further crash/lost-ACK
campaigns and general controllers remain open. Q8 stays deferred, chat off,
new work private. The compact recovery archive is receiver-verified and
independently reread: all 3,023 members across six artifact roots, 55,511,040
archive bytes. Full checkpoint payloads are excluded. The rejected first backup
attempt remains preserved; see PUBLICATION-RECOVERY-PRIVATE-BACKUP-2026-10-16.json.

Latest Q4 actual-CLI workload is FOCUSED-PASS at `c5dbeefc`: one 7,231-token
codebase prefix, three independent 30-token questions, and 320/317/330 outputs
ending at EOS. The requested output ceiling was 5,000, not the actual count.
All three reuse native root handle 0, with zero checkpoint file-load bytes and
zero repeated prefix computation. Auxiliary recurrent state can still be
host-resident; this is not a permanent GPU-residency lock. Whole CLI request
times are 3.9163/3.8699/4.1234 seconds, about 80-82 output TPS including question
prefill and durable completion, excluding initial model/prefix startup. Ten
focused CPU tests and G0 51 pass. No independent numerical oracle ran for this
workload; numerical error is unmeasured. See RESIDENT-QUESTIONS evidence.
The separate 8,110,080-byte compact private archive has 187 receiver-verified
members, independently rehashed/reread by the primary agent. Full checkpoint
and vector payloads are excluded. See RESIDENT-QUESTIONS-PRIVATE-BACKUP.

Update 2026-10-16: serving history selection is corrected at `6192d79d`.
It prefers the selected branch and latest receipt within its captured revision;
explicit fork ancestry and ambiguous legacy histories remain constrained.
Focused checks pass 41 executions, the serving verifier 141, and G0 51 (these
suites overlap). A subsequent real Q4 attempt passes history reading but fails
before injection on harness child discovery. The corrected harness now checks
every Linux thread's child list and passes a real thread/subprocess RED/GREEN,
12 methods. See REVISIT-AND-PROCESS-DISCOVERY-CPU-2026-10-16.json.
Both early attempts have native work/load bytes 0 and clean process exits.
The subsequent HTTP error corrections and real writer/retry pass are recorded
above; retained failures refer to their original source versions.

The earlier Q4 publication-fault attempt is FAIL before injection: reading
the earlier CLI branch returns HTTP 409 after two resume operations revisit
the same canonical snapshot with different presentation receipts. Native work
and checkpoint file loads are zero; neither EFBIG nor retry was exercised.
Both service/native processes exited 0. This exposed a serving-history
projection bug at that recorded source, not numerical corruption. See
PUBLICATION-Q4-PRECHECK-FAILURE-2026-10-15.json. Branch/revision-specific receipt
selection and the later HTTP error response are now fixed, as recorded above.
Q8 remains deferred; chat stays off and all new work stays private.

Nine completed cancellation-test checkpoint payloads (3,097,342,392 bytes)
were evicted after terminal audits, full SHA checks and pool locks. Canonical
histories, controllers, references, manifests and compact evidence remain.
Full payloads were deliberately excluded from the compact backup; replay is
needed to recreate those numerical copies. See COMPLETED-CANCEL-DERIVED-EVICTION.

Physical-prefix allocation from private candidate `5abf68ce` is integrated as
`420a60b7`; Q8 target evidence is integrated as `fc9c11bc`. The source has bounded
native CUDA and model evidence for physical-prefix allocation.
The 32K-capacity/4097-token fixture maps 14,680,064 rather than 73,400,320 bytes;
it retains full virtual capacity and fresh checking of every allocated sealed
byte, including tail padding. Ten native test programs and G0 51 pass. Five
initial fixture failures from accessing future unmapped capacity are retained;
the revised fixtures seed/read the entire actually mapped physical extent and
retain consumed-state, corruption and injected-copy-failure checks.

Current-API Q4 tiny, 1K and 8K plus Q8 tiny and 8K pass exact resident/disk restart
checks: 15 branch-continuation comparisons, 30 prefix/final full-vector pairs,
zero numerical error, exact tokens/tested greedy controllers and zero reused
prefix work. Q8 8K produced 128 tokens
per continuation at 36.16-37.59 generation TPS; those single observations exclude
startup, suffix ingestion, capture and durable publication. Its measured native
computation/frontier-copy time is 25.49-26.56 ms per output, versus 0.685-0.701 ms
write preparation. Removing preparation alone cannot explain older 60-75 TPS
observations on different fixtures. The user accepts 30+ TPS as a useful baseline.

The unchanged eager backend also passes the same current-API Q4 8K fixture.
The repeated paired Q4 speed comparison now passes. Six measured A/B requests
per arm (after one warm-up pair) give median generation 74.48 -> 114.87 TPS,
first-token wait 0.700 -> 0.309 seconds, capture 0.919 -> 0.544 seconds and
submit-to-durable 3.817 -> 2.411 seconds. All 16 requests including warm-ups
match expected IDs, tested greedy controllers and final vectors; a primary
reread checks all saved histories, final vectors, payload/manifest hashes,
zero resident prefix work and native exits. The ordering is old then new,
not randomized; this Q4 comparison does not establish a Q8 speedup.
See LAZY-PREFIX-Q4-PAIRED-2026-10-15.json.

Retained harness failures: v1 failed on a missing
lazy Python import before inference; v2 completed its first old-backend request
but failed because a textual VMM diagnostic was treated as a numeric counter.
V3 rejected integer in-process GPU metric keys after comparing them to string
keys. V4 passes after 11 focused CPU tests and actual runtime preflight; the
relocated implementation tests also pass 11/11. G0 reruns 51/51 on unchanged
logical/reference source. These harness corrections do not weaken production
checks or numerical tolerances. Actual pool-pressure/recovery on the newly
integrated native candidate passes both Q4 and Q8 8192/512/128. Four files totaling
682,730,154 bytes are evicted by the production pool; canonical histories,
controllers, refs and old receipts survive. Strict rejection preserves the full
native stats dictionary. Explicit reconstruction evaluates 8,832 saved tokens,
then 512 suffix plus 128 outputs, matching two independent full vectors exactly.
See LAZY-PREFIX-POOL-PRESSURE-{Q4,Q8}-8K-2026-10-15.json. Both processes/native
workers and independent oracles exited zero; measured campaign elapsed times
are 72.21 seconds Q4 and 277.27 seconds Q8, not serving latency. Broader crash,
capacity and controller qualification remains open. The original intermittent
stats inequality remains unresolved; these passing strict controls do not
diagnose its cause.
No original G1–G5 status changes. The candidate's original arena and reserved
integrity scratch remain allocated; mapped KV bytes are not whole VRAM usage.
See CURRENT-HANDOFF.md for exact worktree, commit and remote run locations.

Integrated source/evidence checkpoint `54443b66` is verified on private box-git.
The compact lazy-prefix archive is receiver-verified and independently rehashed:
96,549,112 bytes / 1,251 payload members. It retains source/build/failure metadata,
results and selected vectors; it deliberately excludes full numerical states,
compiled outputs and per-token streams. See LAZY-PREFIX-PRIVATE-BACKUP evidence.
Both new pressure summaries are also committed and verified privately at
`d22633eb`. Their separate 22,676,140-byte compact archive has 140 receiver-verified
payload members; archive/manifest/receiver hashes were independently rechecked.
See LAZY-PREFIX-PRESSURE-PRIVATE-BACKUP-2026-10-15.json.

Sparse-backend cancellation/recovery is now FOCUSED-PASS on both Q4 and Q8,
8192/512/128, at integration `bf3124c4` (private worker `55eefd1`). Three consumed
outputs are cancelled without a committed snapshot/receipt/reference move;
subsequent independent A/B requests each complete 128 outputs. Four final full
vector pairs have max error 0, exact IDs/tested greedy controllers, preserved
parent bytes and suffix-plus-output forward work with no old-prefix replay.
Both final Python/native exits are zero. Final CPU controls pass 10/10; two
validator-bypass mutants are detected; G0 reruns 51/51 on unchanged reference
source. Source closure, helper provenance and negative-fixture failures are
retained. The first Q4 startup attempt's numeric native exit is UNKNOWN.
See SPARSE-CANCEL-QUALIFICATION and Q4/Q8 primary audit summaries.

The cancellation compact backup is receiver-verified and independently re-read:
15,339,074 bytes, 344 payload members, archive SHA
`9b7fe68e542ddd35dd047cb59c9b47b5ddff19aa994ebf889676500fed88237e`.
It excludes all nine checkpoint states and is not a complete Store backup.
See SPARSE-CANCEL-PRIVATE-BACKUP-2026-10-15.json. This campaign reuses checked
previous independent uncached reference vectors and compares final recovery
frontiers, not every generated frontier. No original gate status changes.
The actual Q4 CLI/service check on this engine is now FOCUSED-PASS: 13 commands,
7,231-token codebase root, different 512/488-token questions and four actual
128-output calls. Fork/ask/continue/rewind/restart preserve canonical stdout,
ancestry and tested controllers; restarted A matches the uninterrupted A token
IDs and canonical snapshot exactly. Zero prefix prefill on restart; all native/
service/Python exits are 0. Elapsed 78.52 seconds includes two engine startups.
The 2.52-3.33 second generation-command timings include client startup, source
activation, prefill/capture/publication and are not generation-only TPS.
Both A resumes load 323,649,780 serialized bytes; the run is not a pure RAM-only
reuse test. No fresh numerical oracle or retry-request qualification is added.
See SPARSE-CLI-Q4 and SPARSE-CLI-QUALIFICATION. All 243 delivery files and 17
profile-bound API files are verified. The 8,657,461-byte compact private backup
has 1,080 independently re-read payload members, excluding four .state files;
see SPARSE-CLI-PRIVATE-BACKUP. Earlier staging/audit mistakes are retained.

User requested Q4-only quick checks; Q8 is deferred and no Q8 job is queued.
No explicit residency lock is wanted. Next verify same-root automatic residency
with a list of questions, and real payload-write rejection/publication retry.
Crash-stage, disk-full, sustained pressure and broader controllers remain open.
Chat remains off; no GitHub publication.

The rolling CUDA SHA source is integrated as `6aa93b85`, preserving the exact
tested source hash `4bd9f147`. Its new native executable passes the tiny Q4
resident/fresh-process disk-reuse check with recovery coordinator `f6f81749`:
three exact token/controller/prefix-final comparisons, zero numerical error and
zero reused-prefix work. See CUDA-HASH-Q4-RECOVERY-TINY-2026-10-15.json.

The subsequent real Q4 coordinator fork/retry test also passes on `6891e725`
with that native executable. After all numerical files were deleted, fork and
two idempotent branch moves did no native work or numerical file creation.
The following request explicitly recomputed 140 prefix tokens, appended four
and generated eight; two sampled full vectors and tokens/controllers match the
independent reference exactly. The source history/ref and old receipt survived.
See COORDINATOR-BRANCH-ACTIONS-Q4-TINY-2026-10-15.json. Namespace actions remain
CPU-only. This is not an original gate upgrade or a whole-request speed result.

The combined capacity implementation is now integrated through `21924f2b`:
inactive branch-root/tip numerical copies are evictable while canonical history
and active read/save leases remain protected. Process-shared byte/digest
reservations and manifest-first publication protect in-flight saves. The exact
17-file API matches the tested candidate byte for byte. Combined main-source
checks pass 258/258, serving 141/141 and G0 51/51, with no skips. The initial G0
bundle omitted its unchanged reference file; the complete v2 bundle passed.
See CAPACITY-MAIN-INTEGRATION-2026-10-15.json.

Actual pool-pressure GPU runs pass twice on Q4 and once on Q8: four numerical
files totaling 245,129,355 bytes were evicted through DiskCheckpointPool.reserve,
not manual unlink. Canonical records, references, controllers and the previous
operation receipt survived. Fork/retry performed no native work; the following
request explicitly rebuilt 140 saved tokens, appended 4 and generated 8. Each run
has two exact 248320-logit vector comparisons and identical tokens/tested greedy
controller. See POOL-PRESSURE-Q4-TINY-R1-2026-10-15.json,
POOL-PRESSURE-Q4-TINY-R2-2026-10-15.json and
POOL-PRESSURE-Q8-TINY-2026-10-15.json. These tiny fixtures do not establish larger
context performance or cumulative gate qualification.

The earlier Q4 v2 run remains FAIL: an incomplete checkpoint was correctly
rejected, but the harness observed unequal full native stats dictionaries.
That version did not retain the differing values. Diagnostic-only changes now
retain full snapshots; both Q4 repeats and Q8 pass the unchanged strict checks.
A separate 64-sample native stats/empty-release probe observed no changes and
zero compute/restore work. Heap usage is a possible gauge-related explanation,
not an established cause. The intermittent observation remains unresolved;
no assertion or tolerance was relaxed. The initial v1 argparse launcher failure
and diagnostic CPU fixture failures are preserved separately.

The size-parameterized harness is integrated as `fcec8b8b`, with 29/29 focused
CPU checks after recorded RED. It accepts and forwards explicit fixture sizes,
rejects nonpositive values before startup, and preserves actual early stopping.
The larger fixtures now pass: Q4 1024/64/16, Q4 8192/512/128 and Q8
8192/512/128. Both target runs produced all 128 outputs. Each target evicted
682,730,154 numerical bytes, retained canonical state, then explicitly recomputed
8,832 history tokens and consumed 512 suffix tokens plus 128 generated tokens.
Two independent full-vector comparisons per run have zero error; tokens and
tested greedy controller match. All Python/native/reference processes exited
zero. See POOL-PRESSURE-Q4-1K-2026-10-15.json and
POOL-PRESSURE-{Q4,Q8}-8K-2026-10-15.json. Generation-phase observations were
about 73.4 TPS Q4 and 31.7 TPS Q8; these exclude reconstruction, capture and
durable publication and are not performance medians. None of the six subsequent
complete pressure runs reproduced the original stats inequality.
Production inference pools in
the campaign remained 96 GiB RAM / 128 GiB disk; the separate forced-eviction
fixture deliberately used its measured checkpoint byte extent as its budget.

The CPU capacity and tiny-pressure raw archives are receiver-verified and
independently rehashed on box-git; see CAPACITY-CPU-PRIVATE-BACKUP-2026-10-15.json
and POOL-PRESSURE-PRIVATE-BACKUP-2026-10-15.json. They include retained failures.
The later main integration, size-fixture, empty-stats diagnostic, three sized
GPU runs and cleanup records now have a compact receiver-verified backup:
CAPACITY-SIZED-PRIVATE-BACKUP-2026-10-15.json. It retains selected vectors and
reports, not full native checkpoint payloads or complete decode streams.

The user authorized discarding obsolete resolved diagnostic KV payloads while
keeping concise results. Two executed cleanups removed 18 archived copies and
46 old pathnames sharing 16 physical files. The latter were old cancellation
and 64K test stores; their diagnosed harness AttributeError and successful rerun
reports remain. Inode-aware measured free-space gains total about 32.9 GiB;
about 34.1 GiB remained after the Q8 target run. No model, source/build, current
store, canonical record, report or unresolved failure case was removed.
See TEST-KV-CLEANUP-R1/R2-2026-10-15.json. The first batch is recoverable from
verified box-git archives; no complete backup is claimed for the discarded
second batch. Historical audits remain point-in-time observations: removed
payloads are no longer available at their old local paths.
New successful runs retain compact summaries/fingerprints and selected vectors;
they need not preserve every KV state or every per-token dump indefinitely.
Hash executable/profiles and both reuse runs are receiver-verified on private
box-git; see NATIVE-HASH-PRIVATE-BACKUP-2026-10-15.json. The later branch-action
GPU raw run is now receiver-verified; see
CANONICAL-ACTIONS-PRIVATE-BACKUP-2026-10-15.json. Chat server stays off.

Real Q4 missing-materialization reconstruction now passes the tiny fixture on
the recovery coordinator `f6f81749`: after deleting four checkpoint files, the
new process recomputed the retained 140-token history, appended four tokens and
generated eight. Two independently checked full 248320-logit vectors had zero
error; tokens and the tested greedy controller matched. Strict restore and an
incomplete present checkpoint rejected without forward work. This deliberately
recomputed the prefix; it is not restoration of deleted computation. See
REBUILD-Q4-TINY-2026-10-15.json. The earlier harness rejection was an overly
narrow expected-error classifier, preserved with its failure evidence; the
backend's error was correct. No production check or tolerance was relaxed.

The isolated rolling CUDA SHA implementation retains full-byte per-step checks.
On six samples per configuration, GPU event time for a 2.5 GiB comparison fell
from 5.396432 to 5.331824 ms (1.197%). This is a hash-stage microbenchmark;
whole-request TPS improvement remains unmeasured. Independent CPU digests,
six GPU test methods and 4986 native checks passed. The fixed-tile follow-up
was slower and remains unmerged. See CUDA-HASH-ROLLING-MICROBENCH-2026-10-15.json.
Its separately built native executable has a primary-audited tiny Q4 root-reuse
PASS: three exact comparisons, unchanged parent and zero resident/disk prefix
work. See CUDA-HASH-Q4-TINY-2026-10-15.json. Actual imported
coordinator was the earlier `2e0e0fd3`, not the requested recovery coordinator.
That run cannot qualify the combined recovery/native changes. CUDA only;
HIP remains unbuilt and the SYCL engine lacks this COW digest path.

Canonical-only fork/retry changes from private commit `15f9bce6` are now
integrated as `c58ba87e`, with coordinator SHA `6891e725` unchanged from testing.
Their combined CPU211, serving141 and G0 51 runs passed, including a subprocess
regression for a discovered nested file-lock deadlock. The bounded real-GPU
branch-action result is now indexed above. Disk anchors remain protected.
The completed recovery CPU raw archive is receiver-verified on private box-git;
see REBUILD-CPU-PRIVATE-BACKUP-2026-10-15.json. Later reconstruction/canonical-action
raw runs, including retained failures, are receiver-verified in the archive
indexed by RECONSTRUCTION-CANONICAL-PRIVATE-BACKUP-2026-10-15.json.
Original gates remain unchanged.

The user-facing rewind button is now **Retry here**, including accessibility
labels and the beginner guide. Existing API/CLI operation names remain`rewind`.
Retry selects the saved point; generation still requires send/continue. The
existing Chromium graph fixture passes9/9 and the rendered DOM has the new
accessible label. The chat server remains off; no live deployment is claimed.
See RETRY-UI-LABEL-2026-10-15.json.

Recovery source92ba9cc2 now passes202 combined CPU implementation/client methods,
141 HTTP/serving methods and G0 51, with no failures/errors/skips/xfails. Primary
audit verified exact IDs, source hashes and numeric command/wrapper exits0/0.
Ordinary queued append can explicitly rebuild a truly absent numerical source
from canonical history on its owning worker. It reports the full prefix work
and does not claim to preserve the lost computation. Present corruption still
rejects; strict restore still requires a checkpoint. A reproduced unread-Future
traceback leak is fixed and covered by a failing-before/passing-after weakref
test. See REBUILD-COMBINED-CPU-2026-10-15.json for the CPU run and the newer
REBUILD-Q4-TINY-2026-10-15.json for bounded GPU reconstruction. Branch root/tip disk anchors
remain protected, and fork/rewind after numerical eviction remains outstanding.

Combined source9eafc96e passes182 CPU implementation/client methods,141
HTTP/serving methods and G0 51, with no final failures/errors/skips/xfails.
Primary audit checked exact verbose test IDs, numeric exits and raw log hashes.
This combines failed-save lifecycle, pool-close storage release, receipt
validation and recovery after numerical checkpoint eviction. An original
acknowledgment can be recovered without numerical files; strict restore still
requires the saved computation. Legacy unannotated receipts retain their old
checked-file recovery path. See NATIVE-SPEED-COMBINED-CPU-2026-10-15.json and
COMMITTED-RECEIPT-EVICTION-CPU-2026-10-15.json. Main and worker commits are
backed up to private box-git; no GitHub publication.

Bounded real-GPU root reuse now PASS on earlier frozen runtime cc850d/df2b:
Q4 128/4/8, Q4 1024/64/16 and Q8 128/4/8. Distinct operations reused the same
canonical root, including a fresh Python/native process loading from disk.
Resident and disk reuse evaluated zero prefix tokens; all9 comparisons had
exact tokens, complete tested greedy controllers and zero error in prefix/final
full248320-logit vectors. Root payload bytes remained unchanged. Primary review
rechecked retained vector files, counters, hashes and exits. Suffix/intermediate
generated frontiers were not compared in these probes. These are bounded
correctness observations, not throughput benchmarks or qualification of newer
control-plane source. See ROOT-REUSE-Q4-Q8-BOUNDED-2026-10-15.json.

Combined9eaf source now passes the Q4 real-GPU8192 prefix /512 suffix /128
output target: three exact comparisons, both questions generated128, unchanged
parent and zero saved-prefix work on resident and fresh-process disk reuse.
Generation wall throughput was74.1-75.3 tokens/s; the complete audited requests
were29.6-31.0 output tokens/s, including capture, durable saving and post-save
audit inspection. These are single observations, not benchmark medians. See
ROOT-REUSE-Q4-8K-2026-10-15.json for separate denominators and scope. Q8 also
passes8192/512/128 on the combined source: three exact comparisons,128 outputs
per question, zero saved-prefix work and unchanged parent. Generation wall
throughput31.2-31.9 tokens/s; full audited requests15.2-17.0 output tokens/s,
including suffix processing, capture, saving and post-save inspection. Disk
root activation loaded332,013,048 bytes without prefix computation. All final
Python/native/reference and runner exits are0. See
ROOT-REUSE-Q8-8K-2026-10-15.json. Both runs are terminal; GPU idle at last check,
chat server off. These are bounded correctness runs with single timing samples,
not a new general performance qualification. The next capacity ticket
is explicit reconstruction when a source's optional materializations are truly
absent. Current branch root/tip anchors remain protected from disk LRU until
that path is qualified. Canonical history remains authoritative; a rebuild must
report prefix work and cannot claim to preserve the lost computation.

All five completed root-reuse GPU fixtures plus receipt/combined CPU evidence
are now backed up privately in a5,042,851,840-byte archive. Receiver checked
every manifested member; primary rehashed final archive and receipt on box-git.
See ROOT-REUSE-GPU-PRIVATE-BACKUP-2026-10-15.json. Source originals remain.

Read-only timing attribution identifies repeated native integrity comparisons
as a material cost: whole-request seal-compare counters around0.64-0.66s per128
outputs, nested in preparation rather than additive. The generation and fresh
oracle timers cover different work, so no matched-baseline overhead percentage
is claimed. Keep validation; investigate reducing verified work without dropping
promises. See ROOT-REUSE-TIMING-2026-10-15.json for scopes and counters. This later
small timing audit is outside the large archive above.

Failed-publication LRU/retry wiring is integrated with the root restoration
reservation fix. Frozen source352a55ba passes154 CPU/control methods,141
HTTP/serving methods and G0 51, no failures/errors/skips/xfails; primary audit
checked exact IDs and numeric exit receipts. See
FAILED-PUBLICATION-INTEGRATED-CPU-2026-10-15.json. Failed derived bytes no longer
receive indefinite pins or a branch reservation. Retry uses still-resident
bytes without inference, or reports unavailable/stale. Original disk errno
survives. Visible manifests alone do not establish acknowledged durability.
This is CPU/synthetic failure evidence, not actual disk-full/GPU fault testing.

The earlier Q4 duplicate-root GPU probe used frozen coordinator cc850d and the
qualified601677 execution profile. Its completed results are indexed above;
the later publication changes have separate source qualification.

Reviewed root reuse, durable client request journaling and failed-RAM LRU pool
primitives are integrated locally. Root reuse separates operation IDs from the
existing canonical prefix identity, checks model/profile/controller/frontier and
schedule, prefers a resident native image, and admits cold bytes through the RAM
pool. Integration review found a missing restore-scratch lifetime: three new
CPU controls failed before the fix, then 22 focused methods and G0 51 passed
without failures/skips. See ROOT-RESTORE-RESERVATION-CPU-2026-10-15.json.
The frozen pre-scratch-fix integration passed131 implementation methods plus
G0 51, with no failures/errors/skips; primary audit checked exact IDs, terminal
counts and all numeric exit receipts. See ROOT-REUSE-INTEGRATED-CPU-2026-10-15.json.
The later scratch fix has the separate22-method run above. New real-GPU reuse
checks are being prepared; prior model results have not been relabelled.

The CLI journal stores exact request bodies, including submitted prompts/code,
and the original operation ID/revision before a POST. Explicit retry-request
replays those bytes without fetching a newer head. Its separate Linux review
passed 19 methods. Actual Windows-over-SSH lost-ACK smoke now passes: two exact
POSTs, one commit, original revision retained, Unicode stdout exact and no API
key in the journal. See CLI-JOURNAL-WINDOWS-2026-10-15.json; synthetic HTTP only.
Existing v3
client ZIP remains frozen and does not include this journal yet. Failed-save RAM
pool entries can now become ordinary evictable LRU entries with separate failed
eviction metrics. Coordinator failure/retry wiring now has the CPU qualification
above; real-GPU failure injection remains outstanding.

The newer private v5 client package does include journaling/retry-request and
current guides. All archived local Markdown links, manifest hashes, ZIP CRC and
extracted Windows help pass; receiver SHA matches on private box-git. V4's
broken README fragment/source-only links were reproduced and corrected in the
packager; the failed archive remains evidence. See CLI-PACKAGE-V5-2026-10-15.json
and CLI-PACKAGE-LINKS-2026-10-15.json. No inference was run from the client ZIP.

Disk-LRU collection and coordinator wiring now pass81 combined CPU regression
methods and G0 51, zero final failures/errors/skips. Publication reserves and
protects its exact payload digest; validated disk reads/publication update MRU.
A test reproduced collection deleting an unmanifested in-flight payload before
the wiring fix; that red result remains retained. Source anchors remain protected
until cache-miss rebuild is integrated. That earlier disk-LRU qualification used
the old pinned retry behavior, superseded by the current integration above.
No new GPU/numerical pass is claimed. See DISK-LRU-INTEGRATION-CPU-2026-10-15.json.

Explicit cache-miss reconstruction has10 new CPU methods passing, plus17 related
restore/operator regressions and G0 51; no failures/skips in those final runs.
It reports full-history forward work and a new native batch schedule, leaves
canonical history/controller/branches intact, and does not weaken strict restore.
This is an unwired CPU-qualified API addition, not a real-model/serving pass.
See EXPLICIT-REBUILD-CPU-2026-10-15.json, including retained red/setup failures.

PUB-001 filesystem preflight PASS, CPU only: the existing production payload
writer hit real kernel EFBIG at a1MiB file-size limit while attempting3MiB.
The previous destination remained byte-identical and no staging files remained.
This is one experiment, not a unittest/GPU/gate pass; no numerical comparison.
See PUBLICATION-KERNEL-PREFLIGHT-2026-10-15.json. The GPU fault campaign has not
run. Source review identified that cold checkpoint loading also writes a large
Python scratch file; a publication-specific test must warm the source first and
prove computation/capture completed before the failure. Existing Q4/Q8 successful
save/restart evidence remains unchanged. Recovery policy choices are under user
review was resolved by the user: explicit errors, normal LRU for eligible RAM
and disk copies, canonical history retention, recomputation after cache misses,
and explicit durable boundaries. Independent CPU/harness work continues.

Q8 original-A/B numerical audit PASS: all768 output IDs, 12 saved-frontier
comparisons and three independent A repeats exact; maximum error0. Nine fresh
native references, command/wrapper exits0/0. Raw machine result retained in
Q8-CLIENT-PRESSURE-NUMERICAL-2026-10-15.json, SHA256
fbf6998db18c8ddb91b6de6c96531ef388bdb132ae6d2e11d112088fbf29be52.

Q4 disk-restored revisit numerical PASS: all256 IDs, root/A128/resumedA256
full-logit vectors byte-identical, complete greedy controller exact, source
canonical metadata unchanged, zero prefix prefill during revisit. Actual fresh
reference and service use different generation-call segmentation (256 versus
128+128); request_boundaries_match=false remains explicit. This is evidence
about this measured trajectory, not a same-call-boundary or arbitrary-partition
qualification. Command/wrapper exits0/0. Raw result
Q4-REVISIT-NUMERICAL-2026-10-15.json SHA256
12c9fb797c4877db0e52a6b54ca72abf09bd1488f502a2eb4e5524ead231ce19.
Combined CPU123 passes; original G1-G5 statuses remain separate.

Q8 real HTTP recovery PASS in its own copied Store: two native processes
2409979/2411248 and services2409963/2411242 exited0, command/wrapper0/0, all
PIDs gone. Both128-token continuations identical with forward128/prefill0,
326,992,628 native bytes loaded each; source payload/manifest unchanged. Actual
disconnect cancelled before publication, retry trace unchanged, post-restart
followup succeeds. Elapsed188.203s including two startups. This is lifecycle
evidence, not a numerical audit or publication-won/lost-ACK/power-loss test.
Q8-CLIENT-RECOVERY-2026-10-15.json SHA256
d4c7cfa3b1042398f44d8bc16cda119e83419e33841b2ae6fae96f3ab2e4ba44.

Measured server-arrival-to-durable-publication request results are now graphed:
figures/2026-10-15-browser-durable-latency/. Q4 median33.20 output tokens/s,
Q8 median28.35 including question prefill, capture and publication; generation
medians74.63/62.29. Six distinct128-output questions per model, one observation
each; no TTFT/TPOT, repeated benchmark or matched ordinary-serving overhead claim.
Terminal-only friend use now has a stdlib client and walkthrough. Bounded real
Q4 and Q8 CLI campaigns both PASS: system-role7231-token file root, independent
512/488-token questions, four128-output calls including two continuations from
the same A128 saved boundary separated by a clean process restart. Restart
tokens and resulting snapshot identities exact, canonical stdout decoding exact,
zero prefix prefill for continuations, source checkpoint bytes unchanged.
Each restored continuation loaded323,649,780 native bytes. Four native and four
HTTP processes across the two campaigns exited0 with graceful shutdown; runner
exits0/0. No fresh-logit oracle comparison is performed by this CLI campaign.
Q4/Q8-CLI-REAL-2026-10-15.json retain actual calls, timings and fingerprints.
Q8 question calls4.799/4.376s and restored continuation5.876s include client
startup and durable completion; no TTFT/TPOT or repeated benchmark claim.
The separate browser root fixture uses a user-role attachment, so identical
7231-token counts do not establish identical browser and CLI input histories.

The private client ZIP is built from clean source712b7519 and verified on disk:
281,171 bytes, SHA256187661a3c7cd81c2c605776bb3d9eb1f5ef44ac3c37b7ba5cf9de315c15df557.
It contains19 manifested client/doc/compact-evidence files plus the manifest,
no engine/model/credentials. CRC, member SHA checks, extracted Windows
`--help` and all main guide links passed. A0600/0700 copy is independently
hash-verified on private box-git. CLI-PACKAGE-2026-10-15.json indexes paths and scope.
Subsequent actual Windows-over-SSH check found a client display limitation:
redirected stdout/stderr usedcp1252 and Japanese history text made the CLI exit2.
The durable server operations succeeded. Original ZIP is retained, not the final
friend package. UTF8 stream configuration, a failing regression and a new
versioned ZIP are being prepared; an environment override is diagnostic only.
The stdio fix now passes its failing cp1252 subprocess regression, focused9
CLI tests, integrated30 controls and G0 51. Actual Windows-over-SSH verification
then passed12/12 commands and14/14 assertions under the default environment,
including the formerly failing Japanese history. Fixed client SHA256
8b6ed68280aed798a099c05062184ff1070a7b676aeb60b4cab9a25bd309ab8e.
This Windows test uses actual HTTP/Store with synthetic computation, not GPU
inference. Service2434126 exited0; its listener/session and all owned tunnels
are gone. Prior Q4/Q8 native results retain sourceC8f; the only later client
change configures stdio, with no request/backend/profile change. See
CLI-UTF8-CPU-2026-10-15.json and CLI-WINDOWS-{SSH,CLEANUP}-2026-10-15.json.
The user selected connecting the friend to the existing server first; independent
GPU installation is deferred. CLI-SERVER.md records the current llm-60 recipe,
one-worker lock, separate trial Store, leader-only shutdown and physical disk limit.
Final corrected private client artifact is context-cow-cli-private-draft-v3.zip,
285,118 bytes, SHA2561b4fb0948c2da39cc92587ff31a2bbe6fcfb2af7632b6d4286881f3bae0926cb,
from clean source5ac6de3d, independently hash-verified on private box-git. All20
manifested files, CRC, extracted Windows entrypoint and five main guide links
pass. Earlier v2 caught a missing root-README server link; it remains retained.
CLI-PACKAGE-FINAL-2026-10-15.json records scope. Services/tunnels are off; no
ordinary chat restart and no GitHub publication. Friend runs client only.

New independent-client harness passes its focused14 Linux CPU tests and G0 51.
The first integrated launch omitted a test file and failed discovery; the
corrected staging retained that failure and passed unchanged assertions.
This uses synthetic computation, not GPU concurrency evidence. Source review
found a health/profile-rejection process cleanup gap in the recovery helper;
the cleanup fix is integrated. Focused29 CPU cases and G0 51 pass without skips;
CLI-AND-HELPER-CPU-2026-10-15.json records exact scope and failing controls.
The review caught and corrected an initial group-wide graceful SIGINT: graceful
shutdown now signals only the HTTP leader, while forced cleanup targets its
owned process group. Both real CLI campaigns then closed native workers cleanly.

Subsequent real Q4 three-client run PASS on llm-60 GPU0 with normal96/128GiB
pools, three distinct source roots, three simultaneous HTTP submissions and128
outputs each. Actual status sample count446, with281 samples showing
active plus queued overlap; observed max_active_per_gpu={'0':1}. Each request
evaluated exactly128 output tokens and0 prefix tokens, native integrity mismatch
counter0. Exact canonical source parent/lineage and full greedy controller
transitions verified; all source branch histories/checkpoint files unchanged.
No logits/oracle comparison is performed by this concurrency test. Three wall
latencies5.249/12.765/8.995s include queueing and disk restore; they are not isolated
generation TPS. Service2418427/native2418433 exited0, runner0/0, elapsed51.641s.
Q4-MULTI-CLIENT-2026-10-15.json indexes the complete260,611-byte raw result.

Real Q4 HTTP recovery now PASS in a separate copy of the frozen pressure Store:
two new service/native processes restore the saved A256 boundary and each
continue 128 tokens with forward128/prefill0 and identical output IDs. A real
socket disconnect after the first consumed text token canceled before durable
publication; its branch remained unchanged, retry remained operation-bound,
and a later request after service restart succeeded. Source checkpoint manifest
and payload hashes unchanged; both native/server exits0. Combined CPU117 passes.
See Q4-CLIENT-RECOVERY-2026-10-15.json and CLIENT-RECOVERY-SUMMARY-2026-10-15.json.
This lifecycle harness does not compare logits; publication-won/lost-ACK and
power-loss cases were not exercised by this GPU run.

Q8 real client pressure flow now PASS18 at q8-three-context-pressure-v2:
three roots, six A/B answers, rewind and oldest-A resume, six positive RAM
evictions and one disk reload. The request-bound reload audit passes with
128 forward / 0 prefill on the resumed branch. Browser/server/native exits
zero. Generation-only observed rates are about 60-64 TPS for the six 128-token
answers; this excludes suffix prefill/capture/durability, is not a repeated
benchmark. Numerical results for the six A/B answers are recorded above.

The first Q8 attempt failed before any workflow checks at relative /health
fetch because it did not wait for the application document. The new browser
readiness guard passes five new CPU cases (combined107), three actual fresh
Chromium navigation checks with synthetic inference, and the real Q8 retest.
Original failure and clean engine shutdown are retained. See
BROWSER-READINESS-Q8-CLIENT-2026-10-15.json and
Q8-CLIENT-PRESSURE-RELOAD-2026-10-15.json.

Latest real Q4 pressure client: PASS 18 checks with the corrected coordinator,
three source roots, six A/B answers and oldest-A resume. Six positive-freed-byte
RAM evictions and one disk preload occurred at the separately labelled 9 GiB
test cap. The request-bound trace audit confirms that the evicted oldest-A
source was loaded, acquired and used for 128 new outputs with forward=128 and
prefill=0, followed by durable completion. All browser/server/native/runner exits
zero. First A requests now load zero saved bytes. See
Q4-CLIENT-PRESSURE-RELOAD-2026-10-15.json. Its A/B numerical audit now PASS:
768 tokens, 12 saved-frontier comparisons exact, three independent A repeats;
see Q4-CLIENT-PRESSURE-NUMERICAL-2026-10-15.json. Numerical max error is zero;
the oldest-A resumed frontier is covered by the separate audit above, not v2.

Prior baseline Q4 browser numerical audit PASS: all 768 original A/B tokens,
six root-reference and six durable-final frontier comparisons exact (max error
0), plus three independent A repeats. Nine fresh native references evaluated
74,943 tokens. Suffix-end/intermediate frontiers were not retained; numerical
comparison of the revisit was not included. Raw compact result:
Q4-CLIENT-THREE-CONTEXTS-NUMERICAL-2026-10-15.json. Corrected auditor plus the
ownership integration now have 102 passing CPU checks, no failures/skips.

Latest CPU integration: cold serialized model-cache aliases now require shared-pool
ownership during execution and are removed before the pool pin is released.
Successful root creation also records the active root, avoiding the first ask's
unnecessary release. Combined Linux CPU checks PASS 93/93, no failures/skips;
G0 PASS 51/51. See COLD-CACHE-OWNERSHIP-CPU-2026-10-15.json. These changes now
have a real pressure client result above; numerical qualification remains
separate from these CPU tests and recorded for the corrected source above.

The pressure evidence auditor passes eight CPU cases and correctly rejects the
actual normal-pool Q4 run because it contains no eviction/reload. Actual capture
reservation is approximately 8.135 GB, not the approximately 0.33 GB saved file
size. A separately labelled 9 GiB pressure pool was exercised; 1.75/3 GiB would
reject capture. Normal production limits remain 96 GiB RAM / 128 GiB disk.

Corrected numerical-auditor real metadata preflight validates all nine captured
requests/operations and nine manifests plus three distinct root annotations.
It is PREPARED_NOT_NUMERICALLY_QUALIFIED; no fresh reference ran in that preflight.

## Current work: real-client pipeline readiness

Latest Q4 three-context client run PASS: 18 checks, all six A/B answers,
per-context root fork/rewind, and oldest-A revisit. Browser/server/native and
command/wrapper exits were zero. The 65.72-second run includes model startup;
it is not a repeated speed measurement. Root sizes were 7,231/7,845/8,087.
The earlier three runs failed harness synchronization or zero-suffix validation
and remain retained. Canonical saved points were present in their stores.
Fresh-reference numerical qualification is pending: its first CPU preflight
failed a report-schema join before any GPU reference launched.

The combined integrated CPU suite now passes 77 tests, zero failures/skips;
CLIENT-PIPELINE-INTEGRATED-CPU-2026-10-15.json records all executed IDs and
source hashes. These synthetic controls do not qualify real-model gates.

Current-profile Q4 browser smoke PASS: 7 checks, one 8,814-token root,
456/512-token questions and 128 outputs each. A/B forward work was exactly
584/640 tokens. Fork isolation and UI rewind retained the prior tip. Browser,
server, native and command/wrapper exits were zero. This is client-flow
evidence; numerical comparison and eviction recovery are not qualified by it.
See Q4-CLIENT-SINGLE-SMOKE-2026-10-15.json. Its full raw store/browser evidence
is receiver-verified on private box-git in the 1,089,843,200-byte supplemental
archive recorded there.

The combined staged API passed 53 Linux CPU controls and G0 51/51, zero
failures/skips in those runs (CLIENT-PIPELINE-CPU-2026-10-15.json). A subsequent
three-context Q4 UI run failed the check requiring one previous saved point
for the rewound-away tip; offline diagnosis is in progress. Its server/native
exits were zero. No three-context PASS is claimed. Source roots were
7,231/7,845/8,087 tokens, with A/B suffixes 512/488, 461/448 and 478/464.

The proposed first-root residency correction is held outside this runtime:
its three new controls pass, but an existing spill-trace test expects a disk
load after removing only the shared-pool entry while the model cache remains.
That combined candidate ran 56 tests with 55 passing and 1 failing, zero
skips; G0 passed. Its source and evidence remain in the isolated Linux
optimized-v1 stage; it has not entered the real-GPU client campaign.

Root-residency regression: 3 Linux CPU tests executed, 2 PASS and 1 FAIL,
zero skips. The first ask discards its just-created resident root. The sibling
and different-root controls pass. Production is unchanged pending the actual
client baseline; ROOT-RESIDENCY-RED-2026-10-15.json records the defect and prior
harness failures. No GPU performance or numerical result is inferred.

The current Q8 COW primitive also passed the tiny 128/4/8 fixture with 32
full-frontier comparisons at zero error, every generated boundary checked,
unchanged saved-parent bytes, early iterator cancellation and numeric-zero
exits. Q8-NATIVE-TINY-128-RESULT-2026-10-15.json is the executed receipt.
This is the same token fixture that exposed the ordinary-cache A/return-A
disagreement, but uses its own matching-schedule reference. It does not qualify
canonical publication or cross-arrangement equivalence.

The separate Q8 post-question audit passed both complete suffix frontiers
exactly, with zero prefix work, exactly 8,335 batched tokens per question,
unchanged parent bytes/32 metadata files and numeric-zero exits. See
Q8-SUFFIX-FRONTIER-2026-10-15.md. Its two comparisons supplement, not rewrite,
the original long campaign's 13 sampled comparisons.

The full long-campaign/timing raw backup is receiver-verified on private
box-git: 26,651,985,920 archive bytes, 390 scoped files plus manifest, SHA
d4e3a9a3ed4d6fcde0a52487ba271aa1789c8f9a7fda14fdc533ee92f4800f3a.
Q8-LONG-PRIVATE-BACKUP-2026-10-15.json records the successful second attempt
and preserved first-attempt hardlink packaging failure. No data was deleted.

The ordinary-serving control built, passed 15 CPU harness tests and a tiny
startup/reuse/cleanup smoke. Its initial A and return-A greedy outputs differ
(8 versus 5 tokens, first difference at index zero). This is an unresolved
ordinary-cache observation, not numerical qualification or a COW failure.
The larger control run is held for diagnosis; relative overhead is unmeasured.

The user's revised order puts actual-client integration and bounded, deliberate
end-to-end pressure/recovery tests before the longer fault campaign. An early
friend-testing draft requires fork/rewind/switch/eviction/restart coverage and
no known corruption or falsely acknowledged durable saves inside the supported
boundary. Serving-path readiness review is underway; chat stays off/private.

Current-source Q8 64K/8,335/2,048 correctness PASS: both branches produced all
2,048 tokens; all 4,096 output IDs and 13 sampled frontier comparisons matched
independent references exactly. Prepare/resume Python and native exits were
zero. Prefix load restored 65,536 consumed tokens with zero prefix computation;
A's generated checkpoint resumed 2,044 tokens. Parent bytes and canonical
controllers stayed equal. See COMBINED-Q8-64K-2048-2026-10-15.md and its audit.
Original cumulative G2 is still unqualified.

Both Q8 timing arms finished with numeric-zero native and command/wrapper
exits. Each has six measured requests plus two excluded warmups. Resident A/B
medians: 57.47/45.06 streaming TPS, 48.44/39.37 durable request TPS,
3.42/3.24 seconds TTFT. Disk A/B: 57.56/45.22 streaming TPS, 43.12/36.56
durable TPS, 8.02/7.55 seconds TTFT. Every request produced 2,048 tokens;
each disk load evaluated zero saved-prefix tokens. Fresh GPU hashes remain
enabled. Repeated durable saves may deduplicate existing payloads. These
are same-host CLI, warm-filesystem timings, not HTTP or cold-storage tests.
No archive IO or heavy builds overlapped timing. Full raw backup is complete;
the ordinary-serving control remains numerically unqualified as noted above.

## Earlier observations (superseded by the terminal results above)

Current long run has completed prepare and resume with numeric native exits
zero. Generated-boundary restart produced 2,044 remaining A tokens; the 64K
checkpoint load evaluated zero prefix tokens and loaded 1,829,608,952 native
bytes. It is now running independent fresh references. No terminal numerical
or speed result yet. Follow the existing q8-code64k-shutdown-v1 campaign.

Raw V2 Q4 timings plus both Q8 8K attempts are privately receiver-verified:
634 members, 8,089,784,320 archive bytes, SHA
e56ce620f605ea32e10c0372d9b4ba09886d75dab270695dd61fbbc65c9fa604.
The live 64K campaign is excluded; no files were deleted. See
Q4V2-Q8-8K-PRIVATE-BACKUP-2026-10-15.json. Backup IO has finished before any
future Q8 latency measurements.

Integrated CPU checks PASS: all 15 new shutdown/client/summary regressions and
official G0 51/51, with zero failures/errors/skips and command/wrapper 0/0.
All 17 API module pins matched; imported modules resolved to the staged tree.
Two incomplete G0 staging attempts are preserved as setup failures, not model
failures. See INTEGRATED-HARNESS-G0-2026-10-15.json for exact executed IDs.

Corrected Q4 timing is complete: all four arms passed with explicit native
exit zero, six measured requests per arm and two excluded warmups. Resident
steady TPS changed 66.04 -> 74.85; durable seconds 3.820 -> 3.611. Disk steady
TPS changed 65.68 -> 74.94; durable seconds 5.013 -> 4.884, but first-token wait
increased 2.077 -> 2.155 seconds. Fresh hashing coverage is unchanged. See
figures/2026-10-15-q4-seal-stream-v2/README.md and its measurement JSON/plots.
These compare two COW profiles; the 8% stock-overhead target remains unmeasured.

Corrected Q8 8K restart campaign PASS: 13 exact comparisons, both branches
produced 128 outputs, generated-checkpoint resume produced the remaining 124,
and both Python/native process pairs exited zero. Prefix restore loaded
332,013,048 bytes with zero prefix forward/prefill work. Greedy controllers,
histories and consumed positions matched, and saved parent bytes stayed equal.
See COMBINED-Q8-CODE8K-CORRECTED-2026-10-15.json; original cumulative G2 remains
unqualified. The earlier exit-unqualified result stays separate.

Current long-context test is live on llm-60 GPU0: tmux q8-code64k-shutdown-v1,
case .../case-q8-code64k8335-2048-shutdown-v1, same Q8 profile and corrected
harness. Input is 65,536 saved-prefix + 8,335 question tokens per branch, with
up to 2,048 outputs. Prepare has published A/B; reference agreement and restart
qualification are not yet established. Disk was about 99.8 GB available at
the last worker observation, above the 10 GiB floor. No speed claim from audits.

Q8 actual-code campaign finished its numerical checks: 13 full-frontier byte
comparisons, max error zero, command/wrapper 0/0, separate prepare/resume Python
processes. Native exit codes remain unknown under this harness; a corrected
external harness and repeat are pending. See
COMBINED-Q8-CODE8K-NUMERICAL-2026-10-15.json for exact scope and fingerprints.
Corrected V2 matched timing has begun; its first old-resident arm records native
exit zero and command/wrapper 0/0. Remaining arms are not inferred complete.

Actual-code Q4 cases and preliminary V1 timings are now privately backed up:
622 members, 8,089,436,160 bytes, receiver-verified SHA
0fa371423d26a6d6debdc853656b9ead2baa62e7323563b8c9f3f3a1c726acf0.
The raw reports are unchanged and their missing numeric native exits explicitly
documented. Q8/V2 timing remain outside this archive. See
Q4-REALCODE-8K128-PRIVATE-BACKUP-2026-10-15.json. No files were deleted.

Correction from direct harness review: `resident_resume.py` records observed
native exit but does not persist its numeric code; `StrataBackend.close()` does
not itself reject a nonzero return code. Therefore numeric native exit zero is
unproven for the old/new actual-code Q4 cases and the current Q8 code campaign.
Their numerical/restart evidence is retained, but earlier statements implying
numeric native zero for those cases were too strong. This does not change the
separate `pool_campaign.py` / `native_request_probe.py` records that explicitly
use numeric shutdown receipts. A restart-harness-only fix and Q8 rerun are next;
do not edit the frozen/live source or infer shutdown success from closed=true.

The timing client now requires successful numeric native exits, and its pure
stdlib summarizer rejects missing/nonzero exit evidence too. Portable tests:
six client checks plus four summarizer checks passed on llm-60 after recorded
RED failures. See CLIENT-STREAM-NATIVE-EXIT-2026-10-15.json. External v2 timing
still waits for the current Q8 qualification to release the GPU.

Q8 current-v3 actual-code campaign is live on llm-60 in tmux q8-code8k-v3,
case .../cow-seal-stream-candidate-20261015-v1/case-q8-code8k128-v1. It uses
8,192 prefix tokens, 527-token A/B questions and up to 128 outputs each.
The new fixture is built from verified real source/template provenance, SHA
d0d99d70f4d200df69fb4c1a9acba1aa4a0dbcd1ad97f8034bfda12390a2fb3d.
The corrected launcher explicitly invokes bash before run-command.sh; the first
attempt omitted bash and exited before creating a run or doing inference.
No Q8 result is inferred from a live process.

Raw combined-native backup is receiver-verified on private box-git: 613 members,
3,883,735,040 bytes, archive SHA cd423c94c923e80d4efd3098f8b8b696bae9573f969194d8b6db5dc4c444d4d0.
It covers the selected terminal tiny/1K/8K native and pool results, failed v2
reproducer, source/build/profile evidence and apply-failure fixture. The newer
8K/527/128 code-workload cases/timings are excluded and still need later backup.
An extra sender stat command failed after successful publication/byte verification;
that exit-1 postcheck is preserved and the corrected mode/size check passed.
See COMBINED-NATIVE-V3-PRIVATE-BACKUP-2026-10-15.json. No new files were deleted.

Matched actual-code qualification: both old4ac and newf94 cases passed 13 exact
comparisons each at 8,192 prefix / 527-token A/B questions / 128 outputs each.
Root independently compared all 256 output IDs plus prefix/final frontier hashes
across the two versions: identical. Initial matched CLI timing measured about 66 versus 75 median steady tokens/s
(old versus new), with unchanged fresh hashing of 329,898,786,816 bytes/request.
These timing results are preliminary: the original speed harness recorded that
native processes exited but omitted numeric exit codes. A harness-only fix is
being tested before repeating the four timing arms. The new hash-and-compare
timer is about 0.662 seconds/request; zero in the old timer field is not zero
hashing. Actual-code qualification above has the native-exit limitation recorded
at the top of this file; its numerical comparisons remain valid.

Combined v3 Q4 8K PASS: resident probe made 28 zero-error frontier comparisons,
with 16 outputs per branch and sampled resident boundaries 1/16. Separate disk
restart passed: A resumed 12 tokens with zero prefill and 345,488,904 disk bytes
loaded. Pool B reached EOS at one token before restart, so resumed B inference is
not exercised. Its four generated comparisons cover three unique boundaries.
All observed process exits 0. See COMBINED-Q4-8K-2026-10-15.json. Q4 now has
tiny/1K/8K bounded evidence; matched speed comparison and Q8 are next.

Combined v3 Q4 1K PASS: resident probe made 56 exact comparisons and checked all
16 generated frontiers per branch. Separate disk-restart campaign matched both
16-token outputs and four sampled frontiers; resumed work was 12 forwards/zero
prefill per branch, with 146,589,448 disk bytes loaded each. All native exits 0.
See COMBINED-Q4-1K-2026-10-15.json. 8K qualification is underway.

Exact old-P4 duplicate cleanup completed: nine archived payloads totaling
17,789,976,604 logical bytes removed after fresh archive/local SHA checks; all
retained run metadata hashes unchanged. Payload and metadata archives remain on
private box-git. The user's later independent cleanup raised observed free space
to 119,455,813,632 bytes. Current test data was not removed by this operation.
See Q4-DIGEST-DISK-RECLAIM-2026-10-15.json.

Streaming-load post-apply failure regression PASS on real GPU: 56 checks. The same
file loads normally; a test-only linker wrapper then allows and synchronizes one
real destination copy before failing the second. The active partial session
cannot freeze or write, and retained parent/sibling native bytes remain unchanged.
No model forward, external sampler-controller or sanitizer qualification is implied.
See STREAMED-LOAD-APPLY-FAILURE-2026-10-15.json. Only a dedicated test/CMake target
was added; production execution is unchanged.

Combined v3 Q4 tiny disk restart PASS: separate prepare/resume Python and native
processes all exited 0. A generated eight tokens, B reached EOS at five; resumed
work was four/one forwards and zero prefill. All 13 IDs and four generated
frontiers matched independent fresh references at zero error. Each request
actually loaded 121,622,552 native checkpoint bytes; parent bytes stayed unchanged.
See COMBINED-Q4-TINY-RESTART-2026-10-15.json. 1K then 8K runs are next; tiny used
16/64 GiB pools without pressure, with normal 96/128 GiB requested for expansion.
This is a bounded clean-restart result, not full G2 or end-to-end streaming RAM.

Corrected combined v3 Q4 tiny native request PASS: 128-token prefix, two four-token
suffixes and eight generated tokens per branch; 32 exact frontier comparisons,
max error 0, every generated boundary checked. Parent bytes and cancellation
passed; wrapper/native exits 0/0/0. Each eight-token generation window did exactly
eight forwards, zero prefill/capture/restore operations, freshly hashed
20,132,659,200 bytes and downloaded 64 comparison-result bytes with zero full
digest-array readback. This resident test does not exercise streaming disk load.
Process-separated tiny restart is next; larger cases, performance and Q8 remain.
The new execution profile is f94ff12f7da0ef492c6aa05cafe3c755295af55be6a835c8f12d45d4f4c31f12.

Counter correction: the generated completion now includes completed prefill work,
matching stats. The focused generator regression failed first (1 != 2), then
passed (1/1 tests; numeric exits 0/0). Python guards are unchanged. The canonical
builder plus ten combined recipe tests passed (10/10; exits 0/0). The first
combined attempt had one missing-cache fixture error, retained separately.
A corrected native build/profile and tiny GPU rerun subsequently passed as above. See
NATIVE-REQUEST-COUNTER-FIX-2026-10-15.json.

Latest combined candidate: corrected full-profile build v2 passed all 14 commands
and numeric command/wrapper exits 0/0. Its first real Q4 128/4/8 request probe
FAILED (1/1) after 12 zero-error comparisons, with no completed branch records.
The Python completion consistency guard rejected the native response. Source
review found that stats includes prefill work while generation completion reports
decode work alone; the cumulative counter is inconsistent. Raw completion JSON
was not retained, so this is a source diagnosis pending a regression and rerun.
Native exit -9 is recorded; it does not establish an OOM. Expansion is stopped.
See COMBINED-Q4-TINY-FAIL-2026-10-15.json for fingerprints and retained receipts.

Native component follow-up: seeded device comparison passed one GPU program
with 4,419 checks; unchanged preparation/integrity/session CTests passed 3/3.
Streaming parser passed 214 checks and real-GPU cold-load session checks passed
434 across four formats. The broader snapshot suite fails the same unchanged
pointer assertion without streaming (dirty=3, reused=0); preserve that failure.
Selected code is integrated experimentally; combined model qualification failed
as described above, and speed runs remain unrun.
NATIVE-OPTIMIZATION-CHECKPOINT-2026-10-15.json has the component receipts.
The probe builder now recompiles the streaming file reader; its CPU recipe tests
went from two failures to 8/8 passing. These are not model tests.

The first combined full-profile link failed before inference: the pinned older
archive lacks current VMM device-ownership functions. ABI review also found
changed VmmRange layout, so rebuilding vmm.cpp alone is insufficient. The revised
recipe recompiles layer.cpp and expert_cache.cpp too, with their engine flags;
their source bodies match the baseline exactly. A new recipe test failed first,
then 9/9 passed. Corrected linking subsequently passed; see the combined candidate
record above and the historical PROBE-VMM-BUILD-CLOSURE record.

The single Q8 8K/512/128 restart check completed PASS on llm-60, with
command/wrapper exits 0/0 and distinct prepare/resume Python/native processes
all exiting zero. Branch A produced 128 tokens (4 before restart, 124 after);
branch B stopped at EOS after one token and did not exercise resumed inference.
All 129 IDs matched independently initialized matching-schedule references.
Four full-frontier comparisons cover three unique boundaries; max error 0.
Root independently rechecked finite frontier bytes, tokens, process identities,
parent-byte integrity and native counters. Resumed work was exactly 124 forward
tokens, zero prefill tokens/chunks, with 345,488,904 checkpoint bytes imported.
No failures/skips/xfails in this bounded run; cumulative G2 remains unqualified.
See CHECKPOINT-DIGEST-Q8-BOUNDED-RESTART-{RESULT,AUDIT}-2026-10-15.json.

The effective profile remains
608bae645dd91c04f01d4cb42acccf8ff8cd6d0bf4da16d5dbecef8371661da3.
Initial v1 setup exited 1/1 before native startup: campaign rejects an already
bound oracle GPU flag. A transport-only unbind/rebind reproduced the entire
reviewed profile exactly. Preserve that failed setup and both launchers.

In parallel, work/luna-streamed-cow-restore implements a same-open-file two-pass
native loader, and work/luna-device-seal-compare implements GPU-side comparison
of freshly recomputed SHA tiles. Selected reviewed commits are integrated for
combined qualification; model-backed qualification remains open. Every sealed
tile must still be hashed on every write. Streaming
must preserve private COW pages, format, outer SHA and fail-stop publication.
GPU0 is now free. The native SHA worker may build and run isolated model-free
checks under the GPU lock; streaming CPU work uses separate source/build paths.

The new Q4 disk-run metadata is backed up in private disk.tar (26,593,280 bytes,
SHA0faff80456ccf29b59797b70773a1028024b2f908b75741baf9839690849d961).
All126 members passed the receiver manifest checks. Nine payloads are explicit
references to the existing fully rehashed lifecycle archive; this backup is not
standalone. All new payload copies and the tmpfs source campaign remain retained;
no new cleanup occurred. RAM timing is deferred, not failed. The measured Q4
baseline remains available to detect later gains/regressions. Chat stays off.

## Current measured checkpoint: hash-optimized Q4 disk return PASS

The timing arm is terminal with command/wrapper/native exits 0/0/0. Root
independently matched all 1,152 measured output IDs to the fresh same-schedule
references, verified suffix-only native work, zero integrity mismatches and
unchanged source checkpoints. Three warmups produced one token each; their
receipts retain counts, not token IDs. This timing run adds no logit comparison.

Nine-request medians: 67.701 TPS, 6.962s first token, 13.695s durable completion.
The earlier disk run was 67.515 TPS, 7.560s first and 15.774s durable. This is a
historical same-configuration comparison: first-token wait fell 7.9% and durable
wait 13.2%; throughput is essentially unchanged. TPOT median14.764ms/p9515.129ms.
GPU preparation still costs about0.839s per128 tokens versus1.007s computation;
SHA kernels and digest readback are the measured next cost, not proof of a bug.
Keep validation. The 8% target is informational; no matched whole-serving native
baseline yet qualifies that percentage. See CHECKPOINT-DIGEST-Q4-P4-DISK-RESULT.

Before RAM timing, preserve new metadata and verify the nine byte-identical
payloads against their existing private archive, then reclaim only those derived
copies. No files have been deleted in this new arm. The tmpfs source campaign
remains retained and requires backup before its own cleanup. Candidate Q8 profile
passed the bounded 8K restart check (608bae64...); broader qualification is open. Chat stays off; private Git only.

## Previous launch checkpoint (completed)

## Live timing: Q4 disk-return arm (October 15, 10:37:53 UTC)

The uninstrumented P4 disk arm is RUNNING under tmux cow-digest-q4-p4-disk-v1.
Root observed launcher2135573, Python2135621 and native2135742 live. This uses
three warmups and nine measured 64K-context returns, up to 128 outputs each,
with production validation enabled. Imported checkpoint files and directories
are now flushed before timing. Source/output/profile/runner pins are in
CHECKPOINT-DIGEST-Q4-P4-DISK-RUNNING-2026-10-15.json. This is warm-filesystem
disk restore, not cold-device latency. No timing PASS or speedup exists yet.
The 8% throughput-loss target is informational, not a rejection gate.

## Current checkpoint: new-profile 64K source campaign PASS (October 15)

The original source campaign completed with command/wrapper exits 0/0. Both
prepare and restart Python/native processes exited zero. All six independent
questions completed 128 tokens each: 768 token IDs match fresh references and
12 generated-frontier comparisons (outputs 4 and 128) have zero logit error.
The independent post-run audit also matched all six saved-prefix/fresh-prefix
frontiers byte-for-byte. Each branch resumed 124 tokens with exactly 124 native
forward tokens and zero prefill tokens/chunks; no prefix recomputation occurred.
The audit itself exited 0/0. See
CHECKPOINT-DIGEST-Q4-64K-SOURCE-INDEPENDENT-AUDIT-2026-10-15.json
(SHA ccd73b3810db4a8010528aa0464f82ee543c2bd6a5568d21fd9a150bec0938ff).

These source files remain in RAM-backed /dev/shm and do not qualify durable-disk
restoration. The next P4 arms will copy and flush roots onto real disk before
measuring returns. Model, hardware and execution settings match the previous
Q4 baseline exactly; source-hash differences are real.py, pools.py and the new
digest_attestation.py. New checkpoints use their new profile, never retagged
old manifests. No optimization speedup has been measured yet. Q8 validation,
non-greedy controller qualification and cumulative G1-G5 remain outstanding.
Chat is off. Code/evidence stay on this PC and private box-git.

## Previous launch checkpoint (completed)

## Current run: fresh-profile 64K benchmark sources (October 15, 10:21:59 UTC)

Source preparation is RUNNING on llm-60 under tmux cow-digest-q4-source64k-v1.
Root observed launcher PID 2121227 and native PID 2121281 live. Three 65,536-token
prefixes and six original questions use the exact previous baseline token arrays;
outputs are capped at 128 each. The new profile receives new checkpoints.
Artifacts are under /dev/shm/context-cow-digest-q4-64k-source-20261015-v1;
these RAM-backed source files are not durable-disk evidence. The subsequent
P4 timing arms must import and flush roots onto real disk before timing.
Numeric receipts: checkpoint-digest-q4-attestation-20261015/source64k-command-v1
under /home/dflanag3/spatial-artifacts. Follow the original job, not a duplicate.
No speedup or terminal source PASS yet. The source/import/resource pins are in
CHECKPOINT-DIGEST-Q4-64K-SOURCE-RUNNING-2026-10-15.json. Initial gates required
56 GiB tmpfs free and 112 GiB host available; normal 96/128 GiB pool limits and
16 GiB MemAvailable floor remain enabled. Chat stays off. Private Git only.

## Hash candidate: bounded real-Q4 correctness PASS; speed comparison next (October 15)

The integrated immutable-RAM digest optimization passed real Q4 checks on
llm-60, GPU=[0], FP16 KV, capacity 98,304 and 8,192-token prefill chunks.
Tiny and 1K canonical restart fixtures passed; independent native probes
checked every generated boundary (32 and 56 comparisons respectively), with
zero logit error. The 8K-prefix/two-512-suffix fixture passed matching-schedule
reference comparisons: A produced 128 tokens across restart; B stopped at EOS
after one token, so generated-B restart was not exercised. Target comparisons
sample prefix/suffix and generated-4/final frontiers, not every 8K output.
The v2 medium probe, target prepare/resume and cold-return native exits were
numeric zero; original tiny/medium canonical harnesses only observed exits.

An additional fresh-process cold return to P loaded 332,013,048 bytes and
computed exactly 512 changed input tokens plus one output, matching B's
independent reference token. The saved parent bytes stayed unchanged. This
extra check also matched all 993,280 frontier bytes against fresh B
(SHA d420a07c7878aaf0e927af5a29e3e2fe57ef2b207fedbcf47e89822933334536).
Command/wrapper/native
exits were zero. See CHECKPOINT-DIGEST-Q4-GPU-RESULT-2026-10-15.json for raw
artifact hashes and scope. Execution profile is
4ac77a63cfb8bd0d153c8cb5fb340ab79ae4d3cc23e554d39bd967d693adfdd1.

No hash-optimization speedup has been measured yet. Next is paired Q4 return
latency with newly prepared checkpoints under this exact profile, then Q8.
Old-profile checkpoints must not be relabelled. Disk hashes and GPU integrity
guards remain enabled. Chat stays off; evidence stays private. This does not
qualify cumulative G1-G5 or unrestricted controller continuation.

## Previous checkpoint: CPU-qualified, GPU pending (superseded)

The immutable RAM digest candidate is integrated through bf3f16e9. Reviewed
production hashes are digest_attestation.py 8b2e89a35a9304e72e6a9eb1c121dfff901037f3f5920d1fda77b149ec83cb15,
real.py 0c0880943343981716ff18c0d1699b470c40b5e98ee27ad0d29533b60e23a34f,
and pools.py c70ca6ed952ebec8b69a55081c86aaa01143874f89f586c71090d17124dc6729.
Root read actual regression11 receipts: 78 tests, zero failures/errors/skips,
command/wrapper 0/0. Formal G0 v3 passed 51 checks with 0/0 receipts.
The meaningful baseline RED found three duplicate same-blob hashes; a separate
RED detected unnecessary frontier eligibility scans on cache hits. Final hits
use exact owner/blob/frontier identity and checksum; first admission/factory
hashes actual bytes. Weak-owner cleanup and bounded LRU preserve lifetimes.
Disk-content validation and native GPU checks remain enabled.

Real-GPU candidate correctness and performance remain UNRUN. An isolated new
17-module execution profile is being prepared; existing checkpoints will not
be relabelled under it. Tiny/medium native probes must check every generated
frontier; canonical pool campaign checks generated-4/final boundaries plus
separate saved-root versus fresh-root byte comparison. Q4 then Q8 speed claims
require executed measurements. See CHECKPOINT-DIGEST-ATTESTATION and FOLLOWUP
JSONs for exact CPU evidence and prior-source scopes.

## Current verified checkpoint (October 15): Q8 reusable context PASS

The Q8 browser run is terminal, not running. Its 8,189-token saved context
served two separate questions (594 and 596 suffix tokens), each producing 128
consumed output tokens before the configured cap. Independent uncached native
references matched all 256 generated IDs and both final frontier byte arrays;
the root frontier also matched the reference prefix frontier. Exactness is
scoped to the recorded model/profile/operators and request boundaries, not
arbitrary batch partitions. This is a correctness result, not a latency claim.

The read-only post-shutdown audit now validates root and both complete canonical
histories (8,911 and 8,913 tokens), shared root/distinct tips, controller
structure/hash, profile/schedule bindings, complete payload SHA/length and finite
frontiers. Eleven focused auditor tests passed; actual audit command/wrapper
exits were 0/0 and authoritative store fingerprints stayed unchanged. Controller
continuation equivalence beyond the tested greedy workflow is not claimed.
See COW-UI-Q8-RETRY-V2-RESULT.json and COW-UI-Q8-BRANCH-AUDIT-V2-RESULT.json.
Server/native exited 0/0; the ordinary chat server remains off.

The Q4 lifecycle attribution measured repeated host digest work; its separate
immutable-object digest candidate remains CPU-only, not GPU-qualified. Q8 paired
64K return-latency arms and a clean current-source build remain outstanding.
Streaming restore is a separate selective-port candidate, not installed code:
see ../plans/STREAMING-RESTORE-REUSE-2026-10-15.md. No formal G1-G5 qualification
is implied. Work and evidence remain private local Git and box-git only.

## Previous checkpoint (superseded)

# Latest: Q4 lifecycle attribution PASS; Q8 browser reference checks live (October 15)

Root independently verified all1,152 measured output IDs, suffix-only native
work and retained source identities in the terminal Q4 resident attribution.
Nine measured requests and3 warmups completed; native[0], outer/inner0/0, all
original PIDs gone. Diagnostics retained267 events with0 drops/errors. See
NATIVE-LIFECYCLE-ATTRIBUTION-INDEPENDENT-AUDIT and SUMMARY JSONs, bound to raw
resultfa1f7b85 and diagnostics4c5b6714. Numerical error remains null because
this run added no full-logit comparisons; formal gates remain separate.

Median received67.46TPS, first4.92s, durable13.42s. Within measured requests,
checkpoint_digest6 calls took2.188s median exclusive; pool digest0.753s.
Native write0.769s and exported-state readback0.688s are separate observed
stages. Inclusive/exclusive intervals are not additive across threads or
nesting; this is not a new speed improvement or observer-overhead measurement.
An isolated CPU-only candidate targets duplicate immutable-RAM hashing while
retaining disk and GPU integrity checks. No optimization is GPU-qualified yet.

Q8 browserv2 context/A/B completed with actual client durable receipts and
EOF, browser exit0; exact-Python SIGINT closed server/native0. Independent
fresh-reference checks are live; full browser numerical/canonical qualification
is not claimed yet. Q8 paired return latency arms remain unrun.

## Earlier: Q4 lifecycle attribution running

The full resident arm is live on llm-60 GPU0 with original profile9b23df37,
3x64K roots,3 warmups and9 planned128-output measurements. External observer
adds per-phase/per-request inclusive and same-thread exclusive timing; native
and API files remain pinned. CPU controls passed10/10,0/0. Root verified the
original live PIDs2061161/2061194/2061284/2061355 and warmup heartbeat. Follow
NATIVE-LIFECYCLE-ATTRIBUTION-RUNNING JSON; no profiling result claimed yet.

Exact9residentoutput.state files were reclaimed after verified private backup,
0/0 COMPLETE and90 protected files unchanged. ThreeoriginalQ4roots remain;
Q8 restore is not yet executed. Updated Q8 browser helpers passed11CPU controls
and actual pinned-bundle installation0/0; root verified the corrected paths and
hashes. Its real GPU workflow is held while Q4 timing runs. No new browser PASS.

## Paired Q4 return measurements independently verified

Both arms PASS in their bounded scope: nine measured requests and three warmups
each, three64K code contexts,8,315-8,336-token questions,128 capped outputs.
Root independently verified2,304 output IDs against retained fresh references,
suffix-only native work, matching execution/model/input/order identities and
clean command/wrapper/native exits. No failures/skips in these measured arms;
two earlier resident preflight failures remain recorded. No new full-logit
comparisons: numerical_max_error=null. This is not a new G1-G5 qualification.

| Median | RAM pool | Warm-filesystem disk |
|---|---:|---:|
| First token, seconds | 4.796 | 7.560 |
| Durable completion, seconds | 13.090 | 15.774 |
| Steady received tokens/second | 67.633 | 67.515 |
| Capture, seconds | 3.673 | 3.665 |
| Snapshot-to-durable publication, seconds | 2.472 | 2.480 |

These are coordinator-consumer timings, excluding startup; no HTTP/browser or
cold-device claim. RAM pool state still requires native activation/transfer.
The tiny steady TPS difference does not establish a speed improvement.
Observed peak pool accounting25,926,260,076B excludes model/RSS/GPU memory.
All three original Q4 source payload hashes were independently rechecked and
remain unchanged. Raw result SHA0c160914ed28406bd2cfee935726630e1cae974c0c8f5c4bb83f2e9baee2446e;
see P4-Q4-RESIDENT-INDEPENDENT-AUDIT-2026-10-15.json for IDs/fingerprints.

The resident raw backup is verified,17,814,958,080B, matching source/partial/final
SHAafea6d6117cc9d7df8c3fbc70225d01ceb3dc61a10224192cf5dd3e694b43a60,
165 members and stream exits0/0. Root checked receiver receipt and absent PIDs.
No resident state reclaim yet. The corrected Q8
browser launcher failed before browser/network work because its output path
already existed. Python inherited SIGINT ignored from background launch; one
SIGINT had no effect. Authorized Python-only SIGTERM stopped it; root read
server.exit143 and observed both original PIDs absent. This is failed cleanup,
not a clean shutdown pass. Launcher subprocess regressions are being added.
No browser/model request occurred; no new browser PASS yet.
External lifecycle diagnostics passed7 CPU checks, root integratede64d3b1c and
independently read7/7 and0/0 receipts; actual profiling remains unrun.
Q8 paired performance arms and clean current-source build remain outstanding.

# Latest: exact disk-arm payload reclaim verified (October 15)

Root independently observed reclaim command/wrapper0/0, both tracked PIDs gone,
exactly nine removed paths and no remaining candidates. The90 protected files
retain fingerprint5ee8f5859e02ff3366de427744a272cd6f3c78cbd61da9dbe579cc54a17ebbe8.
Nine payloads totaled17,789,976,604 logical bytes; free space after was
48,821,657,600 bytes. Original three source prefixes remain outside this reclaim.
Raw map, archive comparison and unlink receipt are retained as P4-Q4-DISK-RECLAIM
JSONs. Derived disk-arm payloads are now archive-only; canonical records remain.

Independent root prelaunch source check compared all16 frozen API Python files
against exact Git blobs at24b4fbbf85deec2b3c4beb8cc8af389c730ea32c: zero mismatches.
Resident attempt01 then exited1/1 before native startup: its launch guard rejected
the15 source entries intentionally also present in the52-entry artifact table.
Root independently found all15 duplicate digests agree, with zero conflicts.
This is a preflight bug, not a numerical or model failure. A narrow correction
allows identical duplicate pins, rejects conflicting/empty tables and still
hashes every unique file. CPU controls and one new attempt02 are authorized;
no resident latency result exists yet. The failed original outer wrapper is
/home/dflanag3/spatial-artifacts/p4-q4-resident-start-wrapper-20261015-01.

# Earlier: disk-arm evidence backup verified (October 15)

Root observed terminal archive command/wrapper0/0 and original sender/wrapper
PIDs2010860/2010821 gone. Private box-git archive17,866,475,520 bytes,137
verified data members, mode0600/nlink1. Source-stream, received partial and
final hashes all51e0015403e6772545ffd90e8b2b813c9899102f61c6318643505501bb2edc78.
Raw receipt is retained unchanged in P4-Q4-DISK-BACKUP-2026-10-15.json
(SHA256:fccfac724e5305dddbe19c51b4daec001ad943c632d9d4f7bb1771fbadabe52e).
Receipts: /home/dflanag3/spatial-artifacts/p4-q4-disk-archive-command-20261015-01/command-receipt.
No local payload reclaim or resident measurement follows automatically. Exact
output-only reclaim map is being prepared; the three source roots remain.

Build support follow-up now has six focused CPU tests,221 separate pool/control
tests, and actual scripts/verify.py --gate G0 --no-write PASS51, all0/0. Root
read actual G0 stdout and exits. Earlier evidence mislabeled pool controls as
G0; the final corrected EXTERNAL-BUILD-DIR-CONTROLS JSON distinguishes them and
retains the initial missing-regex-path failure. No compiler/GPU build occurred.

# Reviewed support-code integration (October 15)

Root integrated the external CMake build-directory changes at d953f7be/c2c3a0e9
and browser diagnostics/client-ack/root-fork fixes at31d9be7b/87024235/30e52e89.
The build support has four remote CPU tests with mocked compiler calls and
numeric command/wrapper0/0; it is not a successful clean native build.
The generated-source regression retains forward_tokens = prefill_tokens +
completed decode forwards. Combined-source tests are pending separately.

Browser support passed15 focused CPU tests and six synthetic Chromium checks
in synthetic-run20. Root review caught a validated-root/first-button mismatch;
the corrected driver selects a unique exact root action, rechecks it in the
DOM and exercises an inspector with another boundary first. Tested harness
SHA256:45bf00c4ed8ec95d414664e00c112ab510699c13d5147141d79da724c83e82b3.
Synthetic success does not qualify the outstanding real-GPU reusable-file UI.
Earlier failed GPU and synthetic attempts remain evidence, not erased results.

The disk-arm archive sender's stale receipt path and plan hash were corrected
before staging. Five remote CPU receiver controls passed. Root approved one
private direct archive stream using sender5689cab0c7f4859dc5d0b26e80768e1419a14a358419c9034a790f78917041dd
and receivera3012c68b9010412a84b309b539c608fe18710d962c02cd8800ef68efcf0156e.
Archive completion, payload reclaim and resident execution are not established
by that approval. Ordinary chat remains off; no public push is authorized.

# Branching-context implementation handoff status

## P4 Q4 controlled disk-return arm PASS (October 15)

Root retrieved result SHA256
76438074db2af7117f79764de759cb71363d08185bf24353225783ccc5ccd9f0,
observed inner/outer command and wrapper exits0/0 and the runner gone.
All nine measured requests and three warm-ups completed; native exit codes[0].
Every measured request produced128 capped non-EOS tokens. Root independently
compared all nine sequences with the first128 IDs of the three separately
executed, hash-pinned fresh Q4 references. Each request's prefill work equals
its question suffix and total forward work equals suffix plus128 outputs.
P4-Q4-DISK-INDEPENDENT-AUDIT-2026-10-15.json records the per-request checks.

Median steady received rate was67.5146 tokens/second; pooled token-gap median
14.8027ms and p95 15.0817ms. Median submit-to-first-token7.5602s,
submit-to-snapshot13.3833s and submit-to-durable15.7738s. Median checkpoint
capture3.6648s; producer snapshot-to-durable2.4804s. Startup38.9324s is separate.
These are same-process coordinator queue observations, not HTTP/browser TTFT,
cold-device latency or an isolated quantization comparison. Disk return is
controlled pool removal with warm filesystem cache. No new full-logit oracle
comparison was performed in this latency arm; numerical max error is N/A.

The five executed P4-RETURN IDs are in the independent audit. This uses the
pinned Q4 profile9b23df37, weights32759e88, frozen API24b4fbbf, FP16 KV,
capacity98,304/chunk8,192 and GPU0; exact identities are retained in the audit
and raw result. The resident arm and Q8 latency qualification remain unrun.
Next measurements must retain the capture/publication cost rather than report
steady token throughput as whole-request throughput.

## Three Q4 prefixes restored; controlled disk-return measurement running (October 15)

The selective file-only restore passed with command/wrapper exits0/0. Root
retrieved P4-Q4-ROOT-RESTORE-2026-10-15.json (SHA256
661dc2df78f9b5dc9105d3ada21f5c578b7ee9a351fbcef270b86b8513877b7f),
verified its three pinned hashes/sizes/modes and observed restore PIDs gone.
Exactly three1,830,602,232-byte .state files were restored from the verified
Q4 archive, without model execution or prefix reconstruction. Manifests remain
unchanged. The post-restore observation was48,988,319,744 bytes free.

The P4 disk arm is now live on llm-60 under tmux p4-q4-disk-20261015-01,
Python runner1994715, inner receipt directory
/home/dflanag3/spatial-artifacts/p4-q4-three-root-return-20261015-01/command-receipts/disk.
The reviewed fixture remains three64K roots, three warm-ups and nine measured
requests, with8K-plus question suffixes and up to128 outputs. This is a
controlled pool-removal/warm-filesystem disk-return experiment, not a cold
storage or natural eviction claim. There is no terminal latency result yet.
The resident arm is not started. Other remote CPU tests are held during timing.

## Q8 derived payloads archived out; capacity restored (October 15)

The separately reviewed exact21-file reclaim completed with command/wrapper
exits0/0. Root read the terminal receipts, observed its process handles gone,
retrieved the unchanged per-file receipt and compared protected fingerprints.
Fifteen native .state payloads and six duplicate fresh-reference decode dumps
(41,483,065,500 logical bytes) were removed only after source/archive size and
SHA256 agreement. Free disk rose from13,000,814,592 to54,483,582,976 bytes.
The207 remaining files/177,137,610 bytes had the identical fingerprint:
cdffd75fe2e65db873f524b4a5f752a70060099ce3cfebfc15c3aa496a3ac85b.

P5-Q8-PAYLOAD-RECLAIM-2026-10-15.json SHA256
dfa75d94cee3ce090a0e269ab7076cd42ac35082fcc6b73b545d0c7687037092
and P5-Q8-PAYLOAD-ARCHIVE-VERIFY-2026-10-15.json retain exact restore mappings.
Canonical histories/controllers, refs, manifests, logs, small frontiers and the
complete private archive remain. Strict Q8 restore now requires extracting its
exact archived payload; do not report these checkpoints as locally resident.
The failed UI run is a different namespace/store and was not touched.

## Reusable-context native browser workflow FAIL; saved first ask verified (October 15)

The real Q8 browser run used staged source981aaeaa/profilef39df09d on llm-60,
8,189 context tokens, a594-token first question and a128-token output bound.
It saved the context root, then reported Network.loadingFailed for the first
/cow/text/ask before the harness observed a durable completion. Browser exit1.
No second branch or independent numerical reference ran. The original failure
report discarded the matched CDP error detail; that diagnostic gap is being
fixed with a failing CPU regression before another GPU attempt.

Root separately opened the actual Store after shutdown. The branch is at
revision2 with a different tip; its history is exactly fixture P plus A plus
128 output tokens. Both root and tip manifests, execution schedules, payload
SHA256 values and extents passed read-only validation. The checkpoints are
333,000,172 and351,803,700 bytes; controllers are idle and active respectively.
See COW-UI-FIRST-ASK-PERSISTENCE-2026-10-15.json. This proves persistence of the
first ask, not successful browser delivery or numerical equivalence.

Python service exit0 was observed, but terminal Ctrl-C also reached the native
child, whose recorded exit was-2. Root observed both PIDs gone and no GPU compute
process. This is a shutdown-wrapper failure; the next attempt will signal only
the verified Python PID so its finally block can send native quit normally.
Retain the failed run at /home/dflanag3/spatial-artifacts/cow-ui-q8-8189-20261015.
The ordinary chat server stays off. No automatic GPU retry is authorized.

## Full Q8 raw backup PASS (October 15)

Root read command.exit=0 and wrapper.exit=0 for the original persistent backup
job and observed its wrapper/script PIDs gone. The stream pipeline returned
0/0/0; all6,218 member paths passed the reviewed allowlist. Source stream,
destination partial and final SHA256 agree:
e478f85807fe330f6bd4fd5f4c38969365812014a5651eaf4f8e963a3693251f.
The final private box-git archive is42,301,583,360 bytes, mode0600:
/srv/data/git/private_context_cow.evidence/20261015-p5-q8-full96/p5-q8-full96-20261015.tar.
The unchanged raw receipt is P5-Q8-FULL96-BACKUP-2026-10-15.json.
Selected archived-member checks and the exact derived-payload reclaim map are
separate follow-ups. No local payload deletion has been authorized or executed.

## Actual Q8 canonical Store readback PASS (October 15)

Root retrieved and reviewed P5-Q8-CANONICAL-STORE-AUDIT-2026-10-15.json
(SHA256 fd07371eae4e994e0e5aae3addc33b5bb9aeba4332f86c06c015b6fc2589561b)
and the executed audit script (SHA256
057132d13aa28414d204fb9e51a4f1f273d2e71d24d56492e77dccda3340d12e).
The actual Store.get_snapshot/lineage readback matched retained histories and
controllers for 18 snapshots: nine prepare, six resume and three rewind.
All 18 checkpoint manifests and ordered execution schedules validated; 15
unique payloads totaling 30,359,322,780 bytes passed SHA256 and extent checks.
The 56-file canonical metadata fingerprint was identical before and after:
1fd787c8e7a12d3478c0c10cd78187fc897e68c6187446d077dca7a28298a74f.
All audited Store write counters were zero. Locks and derived root-index
plumbing are outside that metadata fingerprint. This checks persisted state,
not additional numerical frontiers or independent controller semantics.

Root observed audit command/wrapper exits 0/0 and its tmux handle absent.
The earlier 43-check retained-row audit remains unchanged with its narrower
scope. The complete raw archive is still pending; root reviewed and authorized
one direct llm-60 to private box-git stream. No payload deletion is authorized.

## Bounded Q8 pressure campaign PASS; archive pending (October 15)

Root retrieved and checked the terminal result, SHA256
bccd5df41bc34098280c589cb872f902d86de768ba21a1b6fd8b928492c31237.
All eight executed POOL-REAL IDs passed, with no failures/skips/xfails. Six
independent fresh matching-operator token sequences and15 sampled full-vector
frontiers matched exactly (maximum error0). Total outputs were2,048/996/2,048/
2,048/2,048/2,011; three rewind outputs were996/2,048/2,011. Early EOS is retained.
Each restarted continuation evaluated only its additional outputs, with zero
prefix prefill. The three-phase maximum active count was1 on GPU0.

Fifteen aggregate clean evictions include the three independently reviewed
same-key eviction/read chains. Maximum pool accounting was16,928,645,572 bytes
against a17,179,869,184-byte budget. The55 sidecar samples observed at most
92,785MiB GPU use and at least69,285,978,112 host-available bytes; minimum
observed free disk was13,687,648,256 bytes. These are sampled observations,
not continuous peaks. The sampler began after its recorded startup repair.

Execution binds frozen24b4fbbf, profile9572549eb5adab9d5573fbb632af2212657798914ad3ad2d453e704ad58e9e83,
Q8 weights846b74d30a22552ad8cc2fabe5b17103049fe68ffdacf56daa457db8ecaa356f,
FP16 KV, capacity98,304 and chunk8,192. Full executable/build/model/hardware
fingerprints and exact executed IDs are in P5-Q8-FULL96-RESULT-2026-10-15.json.
Root observed command/wrapper0/0 and all tracked workers/sampler gone, with no
GPU compute process. The frozen runner retained native-exit observation but
not individual native numeric exit codes; do not infer native code0 from it.
The new P4 harness explicitly requires those codes to be0.

P5-Q8-POSTRUN-AUDIT-2026-10-15.json records43 passing retained-state/controller/
root-frontier checks, SHA2565b7e15fc273ab0d0a67926ad5aa13e6f9cb9f668bf3c5220dcd9a65f55981a24.
Root reviewed its script. Controller reconstruction uses the pinned controller
rules and consumed IDs, not an independent native controller. Six root-frontier
checks compare the three roots against both independent continuations.
Suffix-boundary canonical frontiers were not captured, and every-output logit
agreement is not claimed. A separate actual canonical-Store readback audit is
being added before archive freeze; the43 checks alone read retained phase rows.

This is a bounded execution-profile/greedy P5 result, not cumulative G1–G5
certification. The raw private archive is not yet complete; no payload deletion
is authorized. Next: verify actual Store readback, freeze/stream/hash the raw
archive, then review exact reclaim/restore capacity for native P4 latency arms.

## Q8 pressure prepare PASS; restarted continuation running (October 15)

The corrected v2 campaign is live in tmux `p5-q8-full96-v2` on llm-60.
Prepare completed nine requests and exited0 in234.582 seconds; its Python
PID1927706 and nativePID1927712 are gone. Restarted continuation uses Python
PID1933622/nativePID1933628 under the same campaign1927704. No terminal
campaign or numerical PASS is implied by this intermediate phase.

Root independently inspected the raw13-event prepare trace, without importing
the campaign validator. P5-Q8-TRACE-INDEPENDENT-AUDIT-2026-10-15.json records
three exact-key, same-process clean eviction→disk-read-start→success chains:
sequence0→1→4,3→5→6,8→9→12. Each freed and loaded1,830,602,232 accounted bytes.
Trace SHA2566410e951b42eef66f2909239b6b0917387f3896fc7c5537a4ca50be396f469e4.
This is an accounting/identity witness, not OS RSS reclamation or numerical
equivalence. Peak prepare RAM accounting16,928,645,572 bytes fits the configured
17,179,869,184-byte budget.

V1 failed before native initialization: the command supplied a normalized
fixture where the runner requires raw contexts. V2's raw fixture was CPU-
normalized and compared exactly with the previously reviewed normalized
fixture. Its first sampler launch also failed due to an unstaged script; a
sidecar repaired observation without restarting inference. Preserve both
failures. Future launch preflight must execute fixture validation and verify
the sampler script exists before launch, rather than checking hashes alone.

## Q8 pressure preflight reviewed; launch authorized (October 15)

Root inspected the complete preflight and GPU-bound profile. The candidate
uses frozen API source24b4fbbf, the fixture-pinned Q8 model/profile base,
capacity98,304, prefill8,192, FP16 KV and GPU=[0]. All32 CPUs are available;
the observed GPU was idle with97,235MiB free. Shared pools intentionally use
16GiB RAM and64GiB disk to force eviction; host minimum availability is16GiB.
Three65,536-token prefixes, six8,311–8,336-token suffixes, up to2,048 outputs
and rewinds remain the actual fixture. Independent matching-operator fresh
references are required. Preflight is not an executed GPU pass.

P5-Q8-PREFLIGHT-2026-10-15.json SHA256
4ecfc56b21fed9639820eb8237dcf6e8bf8a640cfd57561f72bdb49613ceb2fa
records the exact command and candidate execution profile
9572549eb5adab9d5573fbb632af2212657798914ad3ad2d453e704ad58e9e83.
Root authorized one persistent launch after a final live resource/output check.
The earlier unexecuted profile derived from another base remains superseded.

The two old Q8 oracle decode files were separately archived and individually
verified before unlinking; all old Q8 checkpoints remain untouched. Archive
4,068,761,600 bytes, SHA256
649547d2a4a42b056959a570d728424f7c0a2e9f988775feee7368509fdbfb57,
is on private box-git; the backup receipt contains all nine member hashes.
The exact two-file reclaim receipt records4,068,474,880 logical bytes and
free space51,313,795,072→55,382,269,952 bytes. Preflight observed55,382,208,512
bytes against52,397,130,429 required, including a separate10GiB disk floor.
See P5-Q8-OLD-ORACLE-BACKUP and P5-Q8-OLD-ORACLE-RECLAIM JSON for restores.
Only raw oracle dumps were reclaimed; canonical histories and model state
were not removed. This supersedes the pending extra-space notes below.

## Q4 derived payloads archived out of llm-60 (October 15)

After source/archive member SHA256 comparison, the exact15 current-Q4 native
payload files and six large fresh decode dumps were unlinked. Logical bytes
removed41,022,298,508; observed filesystem availability increased from
10,279,321,600 to51,314,008,064 bytes. These are distinct measurements; no
inference about the difference is required. Every item was revalidated for
regular-file identity, link count, size and content before unlinking. Root
reviewed the exact21-path scope and retrieved the matching execution receipt:
P5-Q4-PAYLOAD-RECLAIM-2026-10-15.json, SHA256
9651434f9559a2b69cbfe6a394e3dc0f27c2699df5bd46f1eb4a0906a6a830b3.
P5-Q4-PAYLOAD-ARCHIVE-VERIFY-2026-10-15.json retains the member/hash restore map.

Histories, controller records, references, checkpoint manifests, source,
tokens, small frontier files and results remain locally available. Strict
restore and the planned P4 measurements require restoring the selected native
payloads from the verified private archive first; they must not silently
recompute the prefix. The initial cleanup guard refused before unlinking any
file; its zero-deletion receipt is retained separately. Old Q8 checkpoint
hardlink trees were not changed. A separate two-file old-Q8 oracle backup is
being prepared to recover sufficient extra working space before Q8 starts.

## Reusable-file context UI integrated; CPU/Chromium scope (October 15)

Source througha8a21ae5 adds opt-in file-only context creation via the existing
context endpoint, then separate questions through ask. Uploaded files remain
user data with existing literal-tag protection. The question draft survives
context save and exact-operation retry. Root mode is derived from the verified
renderer and canonical token boundary; prepared prompts and closed contexts
cannot be substituted for each other. No new canonical history or stored flag
was introduced. Existing root-level graph actions are reused.

Review found two retry defects before acceptance: browser storage failure
could retain an obsolete unsent draft, and recovery initially looked for a
root presentation under the original operation. A real root presentation is
published under a derived operation before checkpoint publication. Recovery
now requires the original operation's final canonical move, corroborated by
the same-branch root event at the same tip; a root fork alone stays pending.
The loopback test observes both sides of publication, then branch advancement
and coordinator restart without new model work.

Final Linux serving126/G051 and Chromium regression passed with numeric
command/wrapper exits0/0. Root compared41 integrated source/template/imported
dependency hashes with the executed profiles and checked the four serving/G0
exit receipts directly. See REUSABLE-CONTEXT-RECEIPT-RECOVERY-* evidence.
The synthetic screenshot was visually reviewed. No real model/GPU, mobile or
cross-browser validation is claimed for this UI change. It is not deployed;
the ordinary chat server remains off. The Q4 pressure evidence stays bound
to its frozen24b4 source, separately from this newer UI candidate.

## Full Q4 raw backup verified privately (October 15)

The completed campaign, frozen source, pinned native executables/source,
profiles, telemetry and audits are archived on box-git at
/srv/data/git/private_context_cow.evidence/20261015-p5-q4-full96/p5-q4-full96-20261015.tar.
Size41,838,049,280 bytes; SHA256
5e7339ce9d751afe64e5bf166c5c3f0ea6b7cc62255cacca7021ee0f8771d0ce.
Source-stream, destination and post-rename hashes matched. All6,213 members
passed listing validation; archive mode0600, enclosing directory0700. Root
verified command/wrapper exits0/0, processes gone, final stat and an extracted
result.json hash matching40965f747ebda3fc87eb61cd274c96e2847d46dba65d346eef99e6d25c3d1cfa.
P5-Q4-FULL96-BACKUP-2026-10-15.json retains the receipt. External model/pack
weights and system libraries are excluded; native build/source symlinks are
preserved as links, so this is evidence backup, not a standalone deployment.

The first backup launcher failed before transfer with exit20 because its
inner work directory conflicted with the wrapper's receipt directory. V1 is
retained; V2 used a separate stream-work directory and passed. No raw payloads
have been reclaimed yet. Q8 requires a reviewed exact-file capacity plan after
source/archive content verification. Older Q8 hardlink trees are excluded.

## Q4 retained-data audit PASS (October 15)

P5-Q4-POSTRUN-AUDIT-2026-10-15.json passed43 checks, SHA256
1ea98eb9f714370656aba29a3d0ed69918e5872662b3f4e655492a5b0f5e6db0.
Root retrieved the byte-identical report and reviewed its script. Every
retained root/prepare/resume/rewind state has the expected consumed history
and complete controller dictionary reconstructed using the pinned controller
rules and GGUF token pieces. This verifies recorded state continuity; it is
not an independent controller implementation or native controller oracle.
Six additional root-boundary vector comparisons against independent native
request dumps are byte-identical (three distinct roots, each used twice).

The suffix-boundary vectors exist in the native oracle dumps, but this
campaign saved no corresponding pre-generation canonical snapshots; that
direct comparison remains unavailable. No every-output-frontier or nonzero-
RNG/grammar qualification is claimed. GPU and telemetry processes are gone;
ordinary chat remains off. Next is raw private backup and capacity review
before Q8, not another Q4 inference run.

## Q4 full-size pressure campaign terminal PASS, bounded scope (October 15)

Frozen24b4fbbf85deec2b3c4beb8cc8af389c730ea32c completed the llm-60 GPU0
pressure campaign. Root verified numeric command/wrapper exits0/0 and observed
both parent processes gone with no remaining GPU compute process. All eight
executed POOL-REAL IDs passed; failures/skips/xfails are empty. Six trees
produced2,048/507/2,048/2,048/2,048/2,048 tokens; all matched independent
matching-operator references. Three rewind runs also matched. Fifteen sampled
full-logit vectors had maximum absolute error0. This is sampled frontier
coverage, not every-token numerical certification.

The campaign recorded15 clean evictions across phases and three validated
same-process same-checkpoint eviction/read chains. Parent disk bytes remained
unchanged and resumed forward work equalled generated-token work. Capacity
98,304/chunks8,192/FP16 and16GiB RAM/64GiB disk budgets were retained.
Raw terminal result SHA256:
40965f747ebda3fc87eb61cd274c96e2847d46dba65d346eef99e6d25c3d1cfa,
retained as P5-Q4-FULL96-RESULT-2026-10-15.json. Root separately checked the
raw13-event trace without importing its validator; the independent artifact
audit is P5-Q4-TRACE-INDEPENDENT-AUDIT-2026-10-15.json.

Outstanding: independent controller/history and prompt-frontier post-audit,
verified private raw-run archive, space review and Q8 pressure qualification.
The campaign itself compares tokens and sampled vectors; it does not prove
every fresh-reference controller field. No cumulative G1-G5 claim is added.
Earlier RUNNING observations below are preserved as historical evidence.

## Live full-size Q4 pool-pressure campaign (October 15)

Current phase is P5 after the bounded P6 real-Q8 browser pass. The campaign
uses frozen24b4fbbf85deec2b3c4beb8cc8af389c730ea32c on llm-60 GPU0,
98,304 capacity,8,192 prefill chunks and FP16 KV. Three64K codebase prefixes
and six~8K suffixes run with16GiB shared RAM/64GiB disk accounting budgets.

Prepare completed. Its13-event trace validates three exact same-key eviction
and disk-return chains in one process, with1,830,602,232 positive freed/read
bytes each. Raw witness SHA256:
eaa638227b4719d2314905373f8e1cb861c7a5ea09dacfcc5b87c8bbbb38bcbf.
This is WITNESS_ONLY, not a numerical or whole-campaign PASS. All six restart
continuations completed with zero prefix prefill; rewind execution is live.
Independent numerical references, final integrity/controller audits and
terminal exit receipts are pending. See the P5-Q4-FULL96-RUNNING receipt and
P5-Q4-PREPARE-SPILL-WITNESS JSON. No Q8 pressure run has been started.

The ordinary chat server stays off. Source/evidence remain private. Earlier
unrun descriptions below are historical prelaunch observations.

## P5 causal pool trace integrated; CPU controls PASS (October 15)

Source44f8729d adds an optional bounded, sequenced pool-transition recorder and
interleaved six-tree campaign order. The witness requires the same model,
execution profile, snapshot, coordinator phase and process: positive unique-
payload accounting release, then a separately identified disk-read attempt,
then successful read/admission. Cache hits, failed reads, shared-payload alias
removal, wrong identities, reversed events and truncated traces cannot qualify.
Failure/retry preserves a valid eviction witness; future completion cannot
reorder the recorded success behind a consumer's eviction. No canonical state,
checkpoint format, arithmetic, hash policy or existing assertion was changed.

Frozen Linux source passed control221 (including17 new cases), serving118 and
G051 with no failures/errors/skips/xfails and numeric command/wrapper exits0/0.
Root independently compared16 core files,24 serving files,10 imported serving
dependencies and the five touched source/test fingerprints: no mismatch with
the integrated files. Executed IDs/source hashes are retained in the two
P5-INTEGRATED JSON profiles and P5-POOL-TRANSITION-TRACE-CPU evidence.
This is CPU/filesystem evidence; full-size real-model pressure remains unrun.
The actual-Q8 browser pass below remains scoped to its earlier ac6 candidate.

The reviewed archival plan lists only eight old, already archived checkpoint
payloads and two duplicate local tar spools (21,708,412,484 bytes). Each live
payload matched its exact box-git archive member by bytes and SHA; canonical
history, metadata, manifests, references and remote archives are retained.
Plan SHAe11e3f6e4a73749642ef100efd1816526090fe85684e60f71c8ecf7f90ef96a0.
Cleanup completed after exact-path/inode/type/hash revalidation: only those ten
targets were unlinked. Observed free disk rose from31,552,450,560 to53,260,918,784
bytes. RESULT JSON preserves per-file outcomes and restore mapping; root reread
its SHA and current df. Old run payloads are now archived, not locally resident.
No full-size pressure run has started yet. Goal remains active.

## Real-Q8 assembled browser workflow PASS (October 15, newest)

Frozen ac6b8e6d source passed all eight real-HTTP Chromium workflow checks with
actual Q8 inference on llm-60/GPU0: authenticated chat, source attachment,
canonical answer display, fork isolation, graph selection/drafts, rewind and
previous tips, math enable/disable, and trace capture. The source attachment
was 44,027 UTF-8 bytes (8,806 source tokens); both answers stopped naturally
after two output tokens. This short-answer smoke is not a throughput benchmark,
resume-iterator test or a new independent numerical-oracle comparison.

The corrected v2 runner recorded command.exit0 and wrapper.exit0. V1's eight
checks also reported PASS, but its shell wrapper wrote a literal `$result`;
that invalid exit record is preserved and not promoted to exit0. Full-path
hash review verified the qualified runtime16, historical API inputs13 and
native source/executable pins16; no old module overlay or profile change.
Root inspected both shared-branch and previous-tip screenshots.

See NATIVE-Q8-BROWSER-2026-10-15.json and MILESTONE-MAP-2026-10-15.md.
P6's bounded GPU/browser integration now has executed evidence. Three actual
64K codebase contexts already passed Q4/Q8 campaigns; attributable pressure
spill/reload and repeated latency remain next. Broader controllers, graph
scalability, packaging and original
gate qualification remain incomplete. Private Git only; goal remains active.
Server/native and both browser driver PIDs were subsequently verified absent;
ordinary chat remains off. New full-size pressure execution has not launched:
current free disk is about30GiB against about30.35GB existing full-run state.
Browser raw backup is verified on private box-git:1,551,093,760 bytes, matching
stream/destination SHA926808ae1d114fcb1bb5c7212501023e4abd8a88c734715ea4b4345662433bce;
tar listing5,442 entries. BACKUP JSON records scope and prior incomplete attempt.

## Graph-enabled HTTP browser and both math viewers PASS (newest)

Final assembled source passed control204/serving118/G051, browser HTTP8 grouped
checks and display-only MathJax/KaTeX4 checks. Screenshot review reproduced and
fixed invalid timestamps, wrong metrics/MCP polling, opaque generated branch
labels and an incorrect shared-answer-prefix label. Current browser uses the
actual canonical graph/actions, retains drafts and previous tips, and shows
authenticated coordinator status. Browser inference was synthetic; actual Q8
browser run remains next. Separate frozen Q8 namespace GPU8K remains exact at
49.373/52.481 TPS single observations; its 2.856GB raw backup is verified on
private box-git. See NATIVE-GRAPH-INTEGRATED-2026-10-14.md and profiles. Goal
active; no original-gate, scalability or full release qualification implied.

## Q8 namespace PASS and native graph controls integrated (latest)

Q8 8,841-prefix +456/512 suffix +128-output A/B passed independent exact audit:
four full vectors at zero error, complete greedy controllers/tokens and no
prefix replay. Received throughput 49.373/52.481 TPS, single observations;
model startup 73.168 seconds separate. Native message graph and previous-tip
projection/browser controls now integrated locally. Assembled control204,
serving111, G051 and Chromium graph DOM9 checks passed. Real-GPU browser and
assembled graph HTTP-browser qualification remain next; the Q8 GPU source
predates graph additions. See NATIVE-GRAPH-INTEGRATED-2026-10-14.md. No full
gate/production/scalability claim; goal active, ordinary chat off, private only.

## Namespace browser integration and Q4 audit (October 14, latest)

P6 serving/browser integration is implemented and in end-to-end validation.
Integrated CPU/filesystem controls passed 202/202, serving 100/100 and G0
51/51 with no skips. Browser tests used the real HTTP service with synthetic
inference. A separate frozen Q4 GPU namespace workload passed two 128-output
branches from an 8,835-token prefix; offline audit confirmed four exact
full-logit comparisons, complete greedy controllers and suffix-only work.
Received throughput was about 65 TPS in single observations. These scopes
are separate: newest integrated browser source still needs Q8/GPU-browser
qualification. See NAMESPACE-UI-INTEGRATED-2026-10-14.md and adjacent profiles.
Earlier pending-HTTP/UI entries below are historical. Goal remains active;
original G1-G5, native graph and remaining chat controls are not complete.

## Loaded renderer identity integrated (October 14)

Startup-only identity now binds actual tokenizer/template/configuration and
literal policy to presentation requests. Actual Q8 metadata first-question
check17+25 tokens matches full rendering exactly, no inference. Serving67/G051
passed; core179 remains the preceding unchanged-core result. No new GPU/model
qualification. RENDERER-INTEGRATED-2026-10-14.md records scope/source identity.
HTTP namespace/text paths and existing browser integration remain next.

## Coordinator/catalog/text publication integrated (October 14)

Typed presentation intents and consumed-span publication now connect the actual
coordinator, Store and text adapters. Full synthetic lifecycle/restart route
passed. Added initial_turn keeps the codebase prefix separate from first question;
component tests pass, actual model-tokenizer/GPU seam pending. CPU179/serving61/
G051 pass, no skips/xfails. INITIAL-QUESTION-2026-10-14.md records red runs,
fixture correction and scope. HTTP/UI switch and new GPU qualification remain
outstanding. Renderer helper is in an isolated completed worktree, not integrated.

## Atomic presentation storage integrated (October 14)

Schema2 namespace-bound fork/move receipts and content-addressed presentation
blobs are integrated. Active-answer forks preserve the assistant message ID;
restart/retry/corruption and legacy branch bytes passed. Actual Store +numerical
publisher seam passed with synthetic native bytes. CPU155/serving56/G051 pass,
no skips/xfails. See PRESENTATION-STORAGE-INTEGRATED-2026-10-14.md and profiles.
Coordinator binding and HTTP/UI projection remain pending; no new GPU evidence.

## Numerical publisher presentation bridge (October 14)

Optional descriptor forwarding after saved numerical byte validation implemented.
Four synthetic publisher tests passed; aggregate CPU140/serving46/G051 pass,
no skips/xfails. Real Store presentation publication/coordinator/UI integration
are pending separate tickets. See PREPARED-PRESENTATION-2026-10-14.md. This is
publisher plumbing evidence, not a GPU or full presentation integration pass.

## Prepared-root initial answer seam corrected (October 14)

The new presentation validator accepts an initial answer with zero added prompt
tokens after its prompt was already consumed into the idle root. New-user
append still requires a nonempty suffix. Test-first RED:10 executed/one error;
GREEN:136 pool/control,46 serving and G051, no skips/xfails. This is CPU-only;
atomic namespace/presentation publication and UI integration remain underway.
See PRESENTATION-PREPARED-ANSWER-2026-10-14.md and profiles.

## Presentation storage first slice PASS on CPU (October 14)

Durable metadata-only empty namespaces and canonical input/output-span validator
implemented. Combined135 CPU/filesystem controls,46 serving controls and G051
passed, no skips/xfails. Bool-as-progress defect reproduced and corrected with
unchanged adversarial test. No model/snapshot/head is created for an empty chat.
See PRESENTATION-STORAGE-2026-10-14.md and executed profiles. Atomic presentation
receipt binding, coordinator plumbing and UI integration remain outstanding;
new source is CPU-only. Native GPU evidence stays scoped to frozen serving-v6.

Both full long-resume and next-user raw/checkpoint backups are verified complete
on private box-git. Exact next-user backup scope/SHA is recorded in
TEXT-NEXT-USER-Q8-BACKUP-2026-10-14.json. No live inference or ordinary chat server.

## Canonical serving catalog implemented (October 14)

Public Store.branches() and authenticated GET/cow/branches return canonical heads
without inference or a second head store. Shared ancestry is checked once per
query:32 heads sharingfour nodes measured4 reads, previously128. CPU/catalog9,
serving46, unchanged pool106 and G051 passed with no skips. GPU qualification is
the frozen serving-v6 profile; this additive catalog candidate is CPU-only.
Durable chat presentation bindings and UI integration remain outstanding.

## Next-user Q8 exact continuation PASS (October 14)

Independent uncached multi-turn oracle matched first2,042 and second128 tokens,
both full greedy controller records and root/both final full vectors (three
checks, zero error). It performed the same separate native Prefill requests and
normal generation operators; no checkpoint import or branch restoration.
COW appended exactly59 prompt+128 output tokens, no prior-prefix work. New-user
delivery43.580TPS, TTFT0.691s; durable completion10.448s. EOS-guard negative probe
also passed on realGPU. Evidence SERVING-TEXT-NEXT-USER-Q8-2026-10-14.json.
This supersedes pending oracle notes below. Ordinary UI/OpenAI integration,
active-turn interruption and cumulative gates remain incomplete; goal active.

## Next-user suffix GPU controls complete, oracle pending (October 14)

Serving-v6 preserved the actual stopped2,042-token reply and consumed only59
new prompt tokens before128 generated outputs. Exact canonical append, stream/
retry identity, changed retry rejection and parent bytes passed; native exited0.
Received43.580TPS, TTFT0.691s, durable10.448s; single observation. All44 serving
controls, unchanged pool106 and G051 passed. Independent fresh multi-turn
numerical comparison remains pending. NEXT-USER-2026-10-14.md records scope.

Full long-resume raw traces AND canonical store/numerical checkpoints are now
backed up directly to private box-git:13,136,063,130 bytes, gzip validated and
destination SHA-256 verified. TEXT-RESUME-Q8-2K-BACKUP-2026-10-14.json records the
archive and exclusions. This is separate from prior evidence-only archives.

## Long Q8 text restart/resume PASS (October 14)

Separate producer/consumer Python and native processes exited zero. Branches
generated 2,042/2,048 tokens, matching independent references exactly in tokens,
final logits and full greedy controllers. Six full-vector audits (prefix,
four-output and final for each branch) passed at zero error. Restored generation
performed zero prefix prefill. Received resumed throughput: 46.163/45.908 TPS;
TTFT 6.388/6.188 seconds, startup separate, single measurements. Evidence:
SERVING-TEXT-RESUME-Q8-2K-2026-10-14.json. This supersedes the live long-job notes
below. Ordinary chat/UI integration and cumulative G1-G5 remain incomplete.

Next-turn rendering probe identified template trimming of a saved trailing
newline; full transcript rerender cannot preserve this canonical prefix. A
suffix-only new-user seam after actual EOS is under development. Active bounded
turns continue through explicit resume. Chat remains OFF; private Git only.

## Relevant-code Q8 text restart/resume PASS (October 14)

Both branches continued4+124 outputs across new processes, zero prefill work,
exact128 tokens/full greedy controller and saved prefix/four/final vectors.
Received resumed42.34/52.29 TPS; single short measurements, not2Kqualification.
Pipeline processes exited0; GPU idle. Source-relevance correction is disclosed;
earlier generic text speeds remain numerical-only evidence. CPU39/pool106/G051
passed. See TEXT-RESUME and SERVING-TEXT-RESUME-Q8 evidence. Goal active; long
text replies and ordinary chat/UI integration remain outstanding.

## Text HTTP candidate running on real Q8 (October 14)

Text create/generate routes and metadata loader implemented; 37 synthetic/real-
socket controls, 106 pool regressions and G0 51 passed. Actual Q8 tokenizer/
template CPU parity passed: base65,561-65,570 plus8,281-8,306 A/B additions from
real source. Real GPU text campaign text-q8-v2 is live, no numerical result yet.
First pre-model harness status mismatch retained. See TEXT-HTTP-2026-10-14.md.

## Shared frontend encoder bound, CPU parity passed (October 14)

CowPromptEncoder delegates to ordinary Service prompt methods; no duplicate
literal-tag policy or engine startup. Current full-source supplemental suite
35/35 passed, no skips/errors/failures. This replaces earlier text callback
source qualification (33 cases). Actual Q8 template/tokenizer text serving
and endpoint integration remain outstanding. Evidence: SERVING-FRONTEND-CONTROL.

## Real Q8 HTTP serving and disconnect recovery passed (October 14)

Two 128-output branches from a new 64K prefix plus ~8K suffixes matched fresh
references exactly at final frontiers. Received generation 58.42/55.61 TPS,
TTFT 5.92/3.31 s; whole durable requests 13.90/11.54 s, single measurements.
Actual client disconnect cancelled without publication; next HTTP request
matched 32 outputs/final frontier. Zero saved-prefix work and parent mutation,
native exits 0. Evidence: SERVING-HTTP-Q8 and SERVING-HTTP-CANCEL-Q8 JSON profiles.

New text candidate: 33 supplemental tests, 106 pool regressions and G0 51 pass.
These tests are synthetic, with real HTTP sockets/Store. Frontend encoder and
text endpoint integration remain outstanding; native goal is not complete.

## Opt-in token-history HTTP adapter implemented (October 14)

Standalone `serve.cow_http` and Store-authoritative `CowAdapter` now exist;
26 supplemental prefix/adapter/real-socket tests passed, plus 106 pool/control
regressions, G0 51 and four killed reference mutants. This is synthetic
computation qualification only. Real-Q8 HTTP qualification, prompt rendering
and ordinary chat integration remain outstanding. See SERVING-ADAPTER-2026-10-14.md.

## Real Q8 cancellation and recovery passed (October 14)

Two bounded GPU checks passed on the full 64K source context: cancel after three
consumed outputs without canonical publication, then recover with 32 exact
tokens and zero final-frontier error. No prefix replay, parent bytes unchanged,
native exit 0. See REQUEST-STOP-GPU-2026-10-14.json and REQUEST-STOP-2026-10-14.md.
The first harness-only AttributeError is retained. Serving adapter remains next;
the active native-speed goal and original gate qualifications remain incomplete.

## Full Q4 and Q8 source campaigns completed (October 14)

Both campaigns passed three 64K contexts, six A/B branches, process-separated
resume and three rewinds. Each matched its own fresh matching-operator reference
at 15 checked full-vector frontiers, zero error, no skips/failures; saved-prefix
work and parent-payload assertions passed. Q4 restart generation 62.7-64.5 TPS;
Q8 42.9-46.5 TPS. Q8 actual outputs: 2048/996/2048/2048/2048/2011. These are
native-worker generation rates, excluding restore/capture/durability, not HTTP
or received-client throughput. Both used 96K capacity and 96 GiB RAM budgets.
Exact evidence: SOURCE-CONTEXT-Q4-64K-2026-10-14.json and
SOURCE-CONTEXT-Q8-64K-2026-10-14.json. No inference remains live from the cases.
Goal active: real-GPU cancellation recovery and serving integration remain.
Chat off, A100 disconnected, private only. Original gates remain separate.

## Full Q4 source campaign PASS; full Q8 live (October 14)

Three 64K contexts + 8,311-8,336 suffix tokens: Q4 passed all six tree and three
rewind comparisons, zero error at 15 checked full-vector frontiers, no skips.
Five branches generated 2048 outputs, one EOS at 507. Restart worker generation
62.7-64.5 TPS; not client/network or durable-request TPS. Exact work/memory/build
fingerprints: SOURCE-CONTEXT-Q4-64K-2026-10-14.json. Q8 with matching source
inputs is live at 96K/96 GiB RAM/128 GiB disk, one GPU request at a time.

Consumed-boundary cancellation prerequisite added; 106 CPU/control tests, G0
51/51 and four reference mutations passed. GPU cancellation is not qualified.
See REQUEST-STOP-2026-10-14.md and current handoff. Goal remains active;
ordinary serving integration and original cumulative gates remain separate.

## Main workload moved to full resources (October 14)

User directed that 2 GiB/12K remain iteration-only. Main Q4 campaign now runs
three 64K source prefixes, ~8K questions and up to 2K outputs at 96K native
capacity, 96 GiB RAM and 128 GiB disk budgets on llm-60 GPU 0, without imposed
CPU limits. All three prefixes are durably prepared; full restart/rewind/oracle
results remain pending. The small Q4 source campaign completed six tree and
three rewind comparisons with zero numerical error, ten clean evictions and
no failures/skips. See MULTI-CODE-CONTEXTS-2026-10-14.md for exact PIDs, hashes,
resource observations and SOURCE-CONTEXT-Q4-1K-2026-10-14.json for executed
bounded results. No full main-workload PASS or cumulative gate certification.

## Three useful source contexts: Q4 campaign live (October 14)

See [MULTI-CODE-CONTEXTS-2026-10-14.md](MULTI-CODE-CONTEXTS-2026-10-14.md).
Three distinct source-derived prefixes, paired questions and revision-checked
rewind harness implemented. Focused CPU checks 11/11 and new API G0 51/51.
Q4 1K/576-583 suffix/16-output campaign is live on llm-60 GPU 0 with required
RAM eviction, separate process restart and independent matching references.
No new real-GPU PASS yet; existing 64K client results below remain valid.
Goal active, A100 disconnected, chat off, local/private box-git only.

The initial 1 GiB/96K-capacity attempt failed admission before any root request
completed; native exit observed. Retry `q4-1k-v3` uses 12K native capacity and
2 GiB RAM, new matching profile, fresh preparation and the same required real
eviction assertion. No new GPU PASS at this checkpoint.

Follow-up: `q4-1k-v3` completed all six restart continuations with six additional
RAM evictions, then failed harness JSON serialization of a BranchHead rewind
result. Added actual-type regression and conversion; source-trace checks 5/5
and G0 51/51 passed in new api-v3. Fresh `q4-1k-v4` is running. Numerical
references remain outstanding; prior failures are retained.

## Native-speed goal resumed: client qualification (October 14)

See [NATIVE-CLIENT-RESUME-2026-10-14.md](NATIVE-CLIENT-RESUME-2026-10-14.md).
Q8/FP16 KV, 65,536 saved tokens + 8,335 new tokens + 2,048 generated tokens:
resident subprocess client completed eight requests, including three measured
A/B pairs. Median steady received TPS: 51.681/41.521. Median TTFT:
3.390/3.242 seconds. All worker reference checks passed; native exit observed.
Disk phase remains RUNNING with five durably acknowledged requests observed.
No complete disk PASS or goal completion is claimed. New-payload durability
cost is distinct from repeated deduplicated completions. Several useful code
contexts and ordinary serving integration remain outstanding. A100 is disconnected
after completed model-free work; llm-60 chat stays off. Local/private Git only.

Terminal update: the same disk runner subsequently completed exit 0, eight
requests, client/worker PASS and native exit observed. Disk median steady TPS:
52.000/41.466; TTFT: 7.617/7.974 seconds. Every explicit restore reports zero
prefix-forward tokens. See `NATIVE-CLIENT-RESULTS-2026-10-14.json` for compact
executed evidence. Previous RUNNING observation above is historical.

## Model-free fleet and portable A100 checkpoint (October 14)

See [MODEL-FREE-CHECKPOINT-2026-10-14.md](MODEL-FREE-CHECKPOINT-2026-10-14.md)
for executed CUDA/HIP component results, the checkpoint-compatible routing fix,
82 passing control tests, G0 51/51, and the separate portable source/artifact
backup. Actual A100 GPU 0 checks passed after correcting a dynamic CUDA-runtime
packaging dependency. GPU 5/split qualification is still in progress at this
checkpoint. These synthetic results do not qualify neural inference or G1–G5.

## Shared RAM/disk pools: bounded real-GPU milestone PASS (October 14)

The frozen api-v5 campaign on llm-60 GPU 0 passed Q4/Q8 at 128/4/8 and
8192/512/128, with two roots and eight trees per case. All 32 independent
matching-operator comparisons reported zero logit error. Additional saved-prefix,
controller/decoder and canonical-history audits passed. Restore continuation
evaluated no saved prefix tokens. Actual outputs were 55/642/54/902; EOS was
reported without padding. Clean RAM evictions were 10/22/16/29 respectively.

Control/filesystem tests passed 82/82, with no skips or xfails; G0 passed 51/51.
This qualifies a greedy CLI pool prototype, not original G1-G5, real multi-GPU,
ordinary web serving or codebase-answer quality. Four client streams are simulated
inside one producer. RAM budgets charge payload/frontier and staging extents,
not whole-process RSS. Native split checkpoint capture/restore remains unsupported.
The chat server stays off. See SHARED-POOLS-HANDOFF.md and
shared-pools-20261014/matrix-summary.json for source/profile identities and results.

The older entries below are historical observations; their pending statuses do
not describe this completed pool campaign.

## Native-speed single-request milestone: ACTIVE (October 14)

The user authorizes ordinary native generation with computational checkpoints at
turns and explicit saves. Streamed tokens remain provisional until consumed-state
publication. One native request executes at a time, with several saved logical
contexts. Hash checks stay enabled. The requested long-context Q8 throughput is
unqualified, and the new resident COW request integration is not implemented yet.

Private branch `feat/native-resident-context-cow` is in local checkout
`C:\Users\dflanag3\Documents\fleet\context-cow-execution-parity`.
Earlier speed work was preserved at `1a18af5f`, pushed to private box-git. Seven
parsed-store integrity tests passed on llm-60 Linux. The Windows import failed
because fcntl is unavailable; no test methods executed there.

The first ordinary native Q8/FP16 smoke completed three fresh requests at a
128-token prefix, four-token suffix and 16-token output bound. It observed
16/16/9 outputs and roughly 70.71/46.22/61.34 client-stream TPS, with zero reported
prompt reuse. The repeated A inputs had different output lengths; repeat
exactness is not established. These are synthetic tiny probes, not the 64K–100K
workload. The harness then failed while reading a process handle cleared by
engine.close(). Worker 1494696 recorded FAIL, skipped the 8K stage, and restored
server 1495302 with unchanged configuration and HTTP 200. The reporting fix keeps
the actual process object before closing; its GPU rerun remains pending.

Remote retained attempt:
`/home/dflanag3/branching-g3/native-resident-cow-20261014` on llm-60.
Original batches-only restart evidence and cumulative G1–G5 status stay separate.

The corrected rerun is live under the corresponding `-r2` directory: worker
1496126 and smoke child 1496142 were verified running. No completed rerun result
was available at that observation. First-attempt machine-readable results and
the reporting traceback are copied locally under
`docs/context-cow/results/native-resident-20261014`.

Sampling clarification: independently drawn stochastic answers may differ. This
smoke uses temperature=0, so its repetition disagreement cannot be attributed
to sampler randomness. Timing work continues; forced-token frontier/state
comparisons will separately test COW continuation without requiring independently
sampled answers to match.

## Latest executed result: 2026-10-14

Identical-native-batches durable resume PASS at 128, 1024 and 8192 prefix tokens.
Target: two 512-token suffixes, 128 outputs each, 12 sampled full-logit comparisons,
zero error, three cold restores with zero prefix forward work, consumed-output
restart PASS, and MR-001–MR-004 evidence methods 4/4 with no skips. Deterministic
greedy scope only; original G1–G5 remain unqualified.

Lean resident/disk/fresh measurements also passed exact validation at 16 outputs
per branch. Generation remains 1.015–1.114 tokens/s across all modes. Prefix
preparation was 0.067–0.075 s resident, 0.732–0.794 s disk, 26.026–26.204 s fresh.
This establishes reuse benefit but not satisfactory generation speed. Profile
mandatory API/native costs next; do not assume optional audit overhead explains it.
Server restored, HTTP 200. See docs/context-cow/results/matching-resume-20261014/FINAL.md.
Private local/box-git only; no GitHub publication.

## Accepted scope: execution-profile-bound resume

User accepts batch partition dependence and requests exact continuation only
under a matching native profile and successful batch/request schedule. Recorded
in `docs/context-cow/PROFILE_BOUND_RESUME.md`. This removes cross-partition
equivalence from the restricted milestone, not from the original certification
contract. The observed 1.4495954513549805 discrepancy remains retained.

Matching-schedule reference and checkpoint binding are now implemented in the
private working branch. Linux supplemental recovery tests passed 13/13, including
missing/altered receipts and requested-schedule mismatch rejection before native
load. Two pure source/receipt tests passed on Windows. G0 passed 51/51 on Linux.
These are control-plane results, not real-GPU resume qualification.

The tiny GPU campaign has been launched under
`/home/dflanag3/branching-g3/matching-resume-20261014-v2` on llm-60.
Profile `ba8e3cf161b4db63155c01b87ccbae28a315e50a211eaf15c883bf32edc880e3`.
Tiny matching-schedule GPU campaign PASS: 20 full-logit comparisons, maximum
error 0, identical A/B tokens/controllers and generated-token restart. Four
executed-evidence unittest methods passed without failures/skips. Root native
state is 121,413,624 bytes (122,406,904-byte durable payload including logits).
Root restores took 0.366369/0.353411 seconds, zero prefix forward tokens, and
121,417,776 completed native copy bytes each. Startup was ~67 seconds separately.
Whole audit harness remained ~0.76 TPS; this is not a serving throughput result.

The expanded 1K then 8K campaign is running under
`/home/dflanag3/branching-g3/matching-resume-20261014-expanded`, reusing the frozen
v2 API, native binaries and exact same profile ID. Target includes two additional
new-native-process root restores. 1K PASS: 36 full-logit comparisons, maximum
error 0, 16 generated tokens per branch and four real-evidence unittest methods
PASS. Native root state 144,813,560 bytes; restores 0.414455/0.400174 seconds,
zero prefix forward tokens. 8K is executing; no target PASS is claimed yet.
The tiny worker
restored the chat server (PID 1450045, HTTP 200); the expanded worker has authorized
maintenance ownership and restores it after success/failure.

After validation passes, the user requests a lean performance campaign: resident
reuse, disk restore and fresh batched computation with the same arrangements.
Move optional auditing outside timed sections; preserve consumed-state and
canonical-history invariants. No speedup is assumed. Original G1–G5 remain
unqualified and advanced controller/crash states remain untested on this profile.

Cumulative verifier through G2 rerun: G0 PASS 51; G1 FAIL with four setup errors,
zero completed methods (27 registered), missing CTT_PROFILE; G2 not run. Retained
as cumulative-G2.json in the current measurement directory. No skips/xfails.

## October 14: batches-only resume preflight FAIL

Private-only branch `feat/batched-durable-resume`, checkout
`C:\Users\dflanag3\Documents\fleet\context-cow-execution-parity`, remote
`box-git:/srv/data/git/private_context_cow.git`. No GitHub publication.

The user excluded normal verifier decode from this milestone. A new measured
native build uses Prefill for consumed output tokens as well as input batches.
Normal decode is a separate research track; further investigation/fixes there
have not started. Earlier exploratory normal-decode evidence remains retained.

Executed llm-60/Q8 preflight: three fresh native processes, zero snapshot imports.
For the same 133 token IDs, batching as 128+4+1 versus 128+5 differs by
1.4495954513549805 maximum absolute logit error; next top tokens 320 versus 309.
The two fresh 128+5 repeats agree exactly. Frozen baseline atol=0, rtol=0.
The preflight failed in 217.33 seconds; the restart campaign and larger fixtures
did not start. See `docs/context-cow/results/batched-resume-20261014/preflight.json`.
Thus the previous restore self-consistency result is not a batches-only
fresh-history qualification. Native batched partition equivalence is unresolved.

G0 rerun: 51 PASS. Supplemental control/reporter/work checks: 14 PASS on Linux.
Two diagnostic trace-reader checks PASS on Windows; Windows store tests fail
before execution because fcntl is unavailable, as already documented. These
checks do not qualify G1/G2. Subsequent diagnostic pairs traced 48 layers and
the first GDN operations without changing either frontier hash. Actual FP16/BF16
projection input bytes are identical. The first unequal observed operation is
layer 0 QKV projection (1.1444091796875e-05 max error), before expert computation.
BP-001/002 artifact audits PASS; BP-003 partition invariance FAIL. Three methods,
zero errors/skips. See `docs/context-cow/BATCHED_RESUME.md` and raw archive.

The chat server was restored unchanged and authenticated HTTP 200 after the
final diagnostic: Python PID 1441826, native PID 1441828. No diagnostic remains
running. Missing primitive: batch-partition-invariant dense projection within
the frozen numerical contract. The batches-only restart milestone is BLOCKED.

## Latest: immediate math controls, October 13

The live user report was reproduced: Off left nine formatted equations until
Apply. Render math and Math viewer now update and save immediately, without
another model request. Reset applies the math defaults immediately too.
Final browser batches passed 48 new checks and 75 existing switching checks
across Chromium, Firefox and WebKit. The real conversation verified 9 MathJax
-> 9 KaTeX -> 0 rendered equations without Apply. See
`docs/context-cow/MATH_CONTROLS_FIX.md`. Native/gate qualification is unchanged.

## Latest: beginner web guide and literal boundaries, October 13

The README now leads to `docs/context-cow/START_HERE.md`, with full Python,
private-environment, sample-app, real-model and first-equation instructions.
Six screenshots were captured from the actual browser. Live Q8 chat and both
viewers worked on llm-60, as did a real model call to the test MCP calculator.
Code `34b62704` protects all vocabulary specials, tool wrappers, schema keys
and private-character marker collisions. Final validation passed 125 methods
plus the clean-environment sample test; the real model copied 22/22 literals
exactly. Actual copy/export retained source. See
`docs/context-cow/WEB_START_VALIDATION.md` for fingerprints, failed attempts and
exact scope. Native COW code and G1-G5 qualification remain unchanged.

## v0.1.2 browser math integration, October 13

The shared core from Strata #1829 and both locally bundled viewers from #1830
and #1832 are integrated at `e36a40a6`, following core cherry-pick `4bc5def7`.
Rendering is opt-in, with persisted KaTeX/MathJax selection. Source is retained
for history/export/model requests, and old in-flight results are invalidated
when a viewer changes.

Six shared browser suites passed (both engines in Chromium/Firefox/WebKit),
with 60 fixture observations. Three switching suites passed 75 named check
observations. All 50 server/security/frontend methods passed, zero skips.
Two earlier failed attempts are retained. Vendored engine/font assets total
3,763,263 bytes and retain their licenses/provenance. Screenshots were inspected.

Native engine, CMake and branching-store files are unchanged relative to
v0.1.1-rc1. These are browser tests with a mock model; no new GPU measurements
or formal G1–G5 certification are claimed. See [math usage and test scope](../../../docs/WEB_MATH.md)
and [v0.1.2 candidate details](../../../docs/context-cow/V0.1.2.md).

## v0.1.1 bounded release candidate, October 13

The opt-in caller-managed write-integrity probe and writable-access reuse are
implemented at `0bb06645`; production native sources/defaults remain guarded.
Fresh paired baseline/candidate runs both passed four lanes and 516 exact
comparisons, maximum error 0.0. Native COW gains were 6.4–6.6%; resident A
preparation fell 183.75 -> 4.76 ms over 128 outputs. RAM changed 0.47%, a small
observed difference. Initial variant campaigns also passed 516 comparisons each.

The explicit external-promise fixture passed 214 checks across four KV layouts;
its corruption case demonstrates that external violations are NOT detected
before write in this mode. CUDA memcheck reported zero errors. Rerun baseline
native CTests: 6/6; SHA methods: 3/3; controller/profile-input methods: 4/4 each;
G0: 51/51; reference demo/mutants passed. The stale-profile failure was retained.
Full G1–G5 qualification remains open. Both GPUs have no queued experiment.

[Candidate scope and measured comparison](../../../docs/context-cow/EXTERNAL_WRITE_INTEGRITY.md)
and [completed plan](../../../docs/context-cow/V0.1.1-PLAN.md) supersede the
earlier v0.1.0 performance paragraph for this candidate branch.

## Current package: Context COW v0.1.0, October 13

The current bounded CUDA result is documented in
[RESULTS.md](../../../docs/context-cow/RESULTS.md), with raw reports, build/model
fingerprints and four reproducible figures. The older handoff below is retained
as historical evidence and is not the current release status.

- All-pool verification is implemented at code checkpoint `c053ddbb`. Resident
  A preparation fell from 1.6610 to 0.1908 seconds over 128 consumed outputs,
  with identical sealed-byte coverage. Native COW measured 43.48–47.37 TPS;
  the same run's RAM control measured 51.63 TPS.
- Four real-model lanes passed 516 exact full-logit comparisons, maximum error
  0.0. Separate RAM A/B/A passed 387 comparisons. Every request produced 128
  outputs after an 8,192-token root and a 512-token suffix.
- New preparation fixture: 546 checks passed across four KV layouts; CUDA
  memcheck reported zero errors. Six targeted native CTests, three independent
  digest unittest methods, G0's 51 tests and four reference mutants passed.
- G1 remains unqualified/paused; no cumulative G0+G1 PASS was obtained. G2–G5
  are not newly certified. Arbitrary prefill splits and ordinary-serving token
  repeatability remain open. No long soak was started by this experiment.
- Publication includes source, all runner families, measured results and
  failures. Public source is based on Strata; compatible upstream contributions
  are intended future work, not an upstream-acceptance claim.

The new prepared-writable-window proposal is still a next step. v0.1.0 reserves
integrity scratch ahead of decode and batches fresh verification across pools;
it does not reuse stale successful hashes or skip integrity checks.

The Luna handoff harness is implemented on local branch
`feat/branching-completion`, based on publication commit `6dd5f9df`. The queue
contains 34 tickets, including a disabled exhaustive-certification ticket.
The first implementation tickets now bind numerical checkpoints to exact
canonical histories, validate controller versions and draw cursors, keep
pinned main-prefix images during background-fork cache cleanup, and share
immutable host-buffer segments with bounded copy-on-write for published tail
ranges and cache-wide unique-payload budget accounting. Concurrent-slot
integration, G4 and G5 remain queued.

## Executed bounded checks, October 12 UTC

| Check | Observed result |
| --- | --- |
| Harness regressions, Windows | 18 passed; zero failures/errors/skips/xfails |
| Same harness revision, Linux | 18 passed; zero failures/errors/skips/xfails |
| Reference G0, Linux | 51/51 passed; zero skips |
| Reference demo / mutation smoke, Linux | Demo passed; four mutants rejected |
| Registered real-CUDA G3-004 | One case passed; eight exact comparisons, max error 0.0, 28 byte audits |
| Hot append work | Six appends, one forward token each, zero prefix recomputation |
| Resources in the short CUDA case | 216 COW pages / 452984832 bytes; sampled tracked-VMM peak 704643072 bytes |
| Ownership cleanup | Eight handles/images released, one context closed, 27 leases acquired/released |
| Native Windows reference checks | G0 failed: 11 tests ran, two import errors; demo and mutation smoke also failed on missing `fcntl` |
| C01 checkpoint/history binding | One real-CUDA ticket test passed; a deliberately misassigned same-length checkpoint missed and replayed 33 canonical tokens |
| C02 controller identity | One model-free test passed; eight corrupted controller/RNG cases were rejected before sampling or input consumption |
| C03 pinned-root retention | Native CPU policy test passed; a background child no longer supersedes a pinned root, and only the unpinned child was evicted |
| R01 host-prefix ownership | Native CPU probe passed; siblings shared 4096 segment bytes, one changed byte caused 4096 actual bytes copied, and exact-prefix mismatch was rejected |
| R02 published-tail isolation | Native CPU probe passed; a 17-byte write to a unique published page and a 23-byte sibling tail write copied exactly those bytes |
| R03 unique host-storage accounting | Native CPU probe passed; 4,096 shared payload bytes charged once, owners moved 2 → 1 → 0 through eviction and clear |

The model case used existing pinned `ed5c4557` binaries, Q8_0 weights, FP16 KV
and the token-level operator on llm-49/r4090 (RTX 4090). The harness checked 422
native/build source files, actual binary hashes, 11 still-valid model hash
receipts and oracle symbols. It did not rebuild the backend or rehash model
bytes. The final case took 75.9314 seconds on a shared host. No throughput or
overall-RAM-benefit claim follows.

Each initial child retained 24 root physical allocations after append. In this
short partial-page fixture none of those shared allocations had a nonzero
`filled_prefix_bytes` in the audit. Populated tail allocations were copied.
This checks immutable retained bytes and measured COW, not populated full-prefix
sharing across long branches. That sharing/accounting qualification remains
outstanding.

The C01 run used the existing pinned SUT (`9d045e70`) and separately linked
oracle binding (`d2e6b715`) with the Q8_0/FP16 profile (`b62135ea`). The C01 test
did not invoke the oracle or compare logits, so it has no C01 numerical maximum
and does not qualify G1. Its direct native trace counted 99 forward tokens:
three 33-token prefill operations, including the 33-token replay after the
wrong checkpoint association. It reused 11 prior model-file hash receipts and
hashed 0 model bytes. The final native counter sample reported 251658240
tracked VMM bytes, 354189456 exported running-state bytes, 0 COW pages and 0
copied bytes; this isolated replay test does not measure sharing benefit.

C02 validated against the versioned controller contract without invoking the
model, SUT or oracle. Its test exercised four corruptions (unknown RNG ID,
unknown sampler order, negative draw cursor and cursor beyond the 128-bit PRF
range) through both sampling and input consumption. All were rejected as
`IntegrityError`; G0 and the four reference mutants passed. This run produced
no model, numerical, GPU-resource or throughput measurement.

C03 exercised the native cache header with a CPU C++ probe, plus canonical
store eviction and cancellation before publication. The pinned main prefix
remained available after a background child was parked and evicted; canonical
root and child histories remained readable, while the canceled child created
no object. The changed native header was compiled by the probe, but the full
engine was not built for CUDA, HIP or SYCL. Physical sharing, allocation bytes,
latency and overall RAM savings were not measured; backend builds are queued
under X01.

R01 changed `ConversationBuffer` copies to share owned segments. Mutable visits
and partial resize detach shared segments before exposing or changing payloads;
the class reports shared segment capacity and cumulative bytes copied by COW.
Its direct probe observed 4096 shared bytes across three sibling buffers and
4096 copied bytes when one sibling changed one byte. The exact-prefix cache
probe matched a three-token root only when the full prefix agreed. Green took
0.779 seconds; G0 and reference mutants passed. The driver checked the
Q8_0/FP16 profile plus the existing SUT and separately linked oracle hashes,
but this CPU test made no model forward or numerical comparison. The 4 KiB
fixture is an ownership check, not a whole-workload RAM-savings or throughput
measurement. No CUDA, HIP or SYCL engine build was performed; X01 remains
queued.

R02 made buffer segments explicit views over owned payloads. Snapshot capture
freezes every K/V, scale and pooled segment, including unique buffers. A later
mutable visit splits the view at the written range and copies only that range,
keeping neighboring prefix/suffix bytes on the published payload. The CPU
probe measured 17 bytes copied for a write to a unique frozen buffer and 23
bytes for a sibling tail write; the parent byte stayed unchanged. Green took
0.581 seconds; G0 and reference mutants passed. Driver bindings included the
Q8_0/FP16 profile, SUT and separate oracle, but this test did not load them or
compare logits. It did not run physical CUDA page audits, scale/indexer/GDN/PLE
integration checks, or exhaustive G3-003 coverage. Those original assertions
remain unchanged and unqualified; no backend build or gate certification was
performed.

R03 changed cache byte accounting to deduplicate shared payload allocations
across parked snapshots and retained reuse images. Direct storage metrics
report unique payload capacity, allocation count, current `shared_ptr` owner
count, and cumulative COW-copied bytes. The probe measured 4,644 cache bytes
for two snapshots sharing one 4,096-byte payload; the owner count fell from
two to one when the first entry was evicted and to zero after clear. Remaining
bytes were per-snapshot directories and metadata. The final green after a
pre-reservation safety fix took 0.886 seconds; G0 and reference mutants passed.
An intermediate rerun preserved a compile typo in that reservation fix. No
host RAM-pressure telemetry, OOM injection, model restore, disk roundtrip, GPU
work or numerical comparison was run. The registered G2/G3 methods remain
unexecuted; this ticket is not gate certification. `conversation_memory.cpp`
telemetry was unchanged because this probe measures cache allocations through
their actual payload owners, not an OS available-memory estimate.

## Gate boundaries

| Gate | Status for this handoff |
| --- | --- |
| G0 | PASS on Linux; FAIL on native Windows because the store cannot import |
| G1 | BLOCKED for certification: current numerical profile not qualified; full suite unexecuted |
| G2 | BLOCKED for certification: current full crash/restart/OOM/eviction suite unexecuted |
| G3 | BLOCKED for certification: one of 16 cases executed; no complete physical/resource qualification |
| G4 | BLOCKED: 11 registered methods and full workflow absent |
| G5 | BLOCKED: 12 registered methods and release hardening outstanding |

There are 85 registered cases and 62 existing method bodies. The 18 harness
tests and C01-R03 implementation tests are separate from the registered suite
and do not increase registered implementation coverage. G4 still lacks its 11
registered methods; G5 still lacks its 12. Ticket validation is not gate
certification.
The runner preserves old validation, exposes stale fingerprints and never
converts a ticket outcome into a gate PASS. The long campaign remains disabled.

## Evidence and restart

[harness-validation.json](harness-validation.json) records actual test IDs,
counts, fingerprints, numerical/resource measurements and limits. Private raw
evidence is in `evidence/runs/luna/`, including the Windows import failures,
two intended red failures, the append-only ledger and
`remote/evidence-final.zip`. Archive SHA-256:
`7a7a3b235f33e01d0ac281d022f0165c378125d7c4abda276b8c50b7e65bc535`.

The Windows ledger has H00 and B00 validated. The owned Linux ledger records
H00, B00, B01, B02, C01, C02, C03, R01, R02 and R03 validated; on the final
R03 source fingerprint, R03 is current while R01 and R02 are stale and need
post-build regression. Its recorded next ticket was **S01**; the takeover
review below supersedes that recommendation. C01,
C02 and C03 run reports and hash-chained ledger snapshots are under
`evidence/runs/luna/remote/C01-20261012/` and
`evidence/runs/luna/remote/C02-20261012/` and
`evidence/runs/luna/remote/C03-20261012/` and
`evidence/runs/luna/remote/R01-20261012/` and
`evidence/runs/luna/remote/R02-20261012/` and
`evidence/runs/luna/remote/R03-20261012/`. The local Windows ledger remains
separate; do not rerun remote reference/model evidence to make it appear local.
The remote location is recorded in `evidence/runs/luna/remote/location.json`:
`/home/dflanag3/branching-g3/luna-handoff-20261012T015402-76cb1e6d`.
Do not repeat the completed reference/model checks merely because the local
Windows ledger does not contain the Linux runs. Inspect the Linux ledger on
its own host with the recorded bindings.

Read [the Luna handoff](../plans/luna/HANDOFF.md) and launch with
[LAUNCH.txt](../plans/luna/LAUNCH.txt). No Codex CLI session, push, PR, service,
or long certification campaign was launched by this handoff preparation.

## Primary takeover, 2026-10-12

Luna's execution turn stopped before takeover. Commit `6e651a15` preserves
its implementation and tests. The owned execution directory is now
`/home/dflanag3/branching-g3/primary-queue-20261012T031643` on llm-49 / r4090.

- C02-REPAIR: PASS, three tests, no failures/errors/skips/xfails, 74.878 seconds.
  Nine fresh-process full-vocabulary comparisons had maximum absolute error
  0.0. Forced idle feeds, consumed-token publication, interrupted publication,
  grammar/RNG resume and complete numerical-checkpoint eviction were checked.
  The existing CUDA binaries and unqualified Q8_0/FP16 profile were used.
- R03 repair: PASS for two actual C++ sanitizer/allocation-failure tests,
  two unchanged R01/R02 probes and the unchanged R03 accounting probe.
  ASan exposed a segment reference invalidated by vector reservation; capturing
  its payload and offsets before reservation removed the use-after-free.
  Four failed allocations left the payload and completed-copy counter intact.
  The original R01 workspace-copy assertion also failed during review; restoring
  unpublished value-copy behavior fixed it while retaining published range COW.
- G0: PASS, 51/51 on Linux. Four reference mutants rejected. No registered
  tests, equations or tolerances were edited. No new G1-G5 gate PASS is claimed.

[takeover-validation.json](takeover-validation.json) records executed test IDs,
reports, artifact hashes and limitations. Raw archive SHA-256 is
`38173e40e26e661ccc6ec66a2f2528590a6c61e661302e2206fb7b3524c0a2ed`.
All earlier failures remain in the ledger and raw evidence.

C01's focused checkpoint-identity check does not establish normal native cache
integration. The next work is a new CUDA engine build and completion of that
integration before relying on S01's prerequisites. CUDA configuration succeeded
with the changed source. Compilation of 15 targets succeeded in 127.188 seconds.
Nine native executables then passed, but the unchanged conversation snapshot
test failed its incremental allocation-admission assertion. A new test reproduced
under-admission for published shrink/same-size/growth rewrites; including detach
payloads and view-directory allocations made that focused test pass. The rebuilt
snapshot test now reaches a retained-pointer stability failure. The unchanged
validation and transfer tests also fail their exact estimate-versus-image-bytes
assertion. These integration failures remain unresolved; native validation is
FAIL, not PASS. Tests and their assertions remain unchanged. The first build's
commands, source/binary hashes and logs are in the execution directory's
`native-validation-primary/progress.json`; the admission red log is retained
under `evidence/runs/luna/remote/PRIMARY-20261012/`.
HIP and SYCL compilers were not found on the execution host's PATH; those builds
remain unverified. The long certification campaign remains disabled.

## Native repair follow-up, 2026-10-12

R03-ADMISSION passed three unchanged-after-red native tests, the three original
R01/R02/R03 probes, G0 51/51 and four reference mutants. Const callbacks now read
without COW. Standalone capture admission retains its original conservative
per-buffer charge; cache-wide allocation counting still deduplicates actual
payload identities. Published rewrites charge detached payloads and directories.
The unchanged native validation and transfer executables now pass 972 and 1548
checks. The snapshot executable still fails `growth never reallocates the
retained payload`: the test requires pointer retention even when `dirty=3` or
`dirty=0` rewrites that prefix. Sharing the old address for different bytes would
mutate the ancestor. This failure is retained and is not counted as a PASS.

The rebuilt actual CUDA SUT and separate fresh-process oracle passed three
controller-boundary tests and registered G3-004. There were 17 full-vocabulary
comparisons, maximum absolute error 0.0, 175 oracle-computed tokens and 28
retained-image-after-generation byte audits. Six hot appends computed one token
each; measured COW was 216 pages / 452984832 bytes. The maximum tracked VMM bytes
sampled after those appends was 578813952; this excludes model arenas and host
memory and is not a process-wide peak. The profile remains unqualified.
[current-native-validation.json](current-native-validation.json) records the
executed IDs, exact source/binary/model/profile hashes and limits. Raw archive
SHA-256: `56fd895e88e79e31899e5ae5e7fe1b2d30ee492fa2dbd2e89de6d9c095a5310d`.

C01-EXACT adds and validates a read-only native cache lookup for a completely
consumed history. Legacy request matching remains unchanged. One CPU lookup
test, three original host probes, G0 and mutants passed. Its first new fixture
omitted its steering setting; that failed run was retained, the fixture setup
was corrected, and a fresh red/green cycle preserved the same assertions.
This lookup is not yet connected to the native inference driver. It was added
after the CUDA model measurements; those measurements pin the preceding source.

[queue-followup-validation.json](queue-followup-validation.json) records both
follow-up tickets, including red and failed runs. Their ledger lives in the
owned `primary-queue-20261012T031643-admission` execution directory. Raw archive
SHA-256: `5bda1950cafaed03c8e05c8a27a230f843cb5b1c8e7f0423cb9192d7f6ab8c1d`.
Next: connect exact native cache lookup and checked snapshot restore to the
canonical API, then run forced sibling/fresh-oracle and cache-miss tests.

## C01-COLD, 2026-10-12

PASS: `test_cold_resident_identity_and_no_replay` on llm-49 / r4090.
The checked disk checkpoint's full-history identity now survives replacement
with a resident native image. The saved payload measured 119371292 bytes,
including 118378012 native-state bytes; its SHA-256 matched the manifest.
The independent nine-token fresh forward matched exactly (maximum logit error
0.0). Both the cold restoration and the next hot materialization computed zero
prefix tokens. G0 51/51 and four reference mutants passed. No skips or xfails.

[cold-identity-validation.json](cold-identity-validation.json) records executed
IDs, commands, binary/profile hashes and measured bytes. Raw archive SHA-256:
`94a55bdb528ce357db21bd150afc7b3edf6996b97ac3580d852a9fe4dfe2ba32`.
Initial command-environment and test-cleanup errors were retained separately
from the clean red assertion. Assertions were unchanged between clean red and
green. This test used the existing pinned Q8_0/FP16 binaries and an unqualified
profile; it does not certify G1 or G2. Native RAM-cache inference integration
remains the next ticket.

## C01-RAM, 2026-10-12

PASS for the new native RAM-cache adapter test on llm-49 / r4090. Actual
`ConversationCache` capture stores numerical state and consumed frontier;
`BranchSession` validates complete history and runtime geometry before restoring
private device state. Controller/RNG/grammar remain in the canonical store.
Six fresh-process comparisons (two different forced two-token suffixes, before
the suffix and after each consumed token) matched exactly. Both RAM restores
computed zero prefix tokens. A changed full prefix returned a miss without
changing the active consumed position. Cache clear released all K/V payload
allocations. Measured cache capacity charge was 119373844 bytes, including
313344 K/V payload bytes; this excludes allocator/control-block overhead.

New CUDA binaries were built and fingerprinted. Four unchanged native
executables passed 434 session, 972 validation, 1548 transfer and 4219 cache
checks. The cold-to-resident regression passed again on these binaries.
G0 51/51 and four reference mutants passed, without skips or xfails.
The profile is unqualified; this is not G1-G5 certification.

[native-ram-validation.json](native-ram-validation.json) records executed IDs,
source/build/model hashes and measurements. Raw archive SHA-256:
`f1401dd2392e86a6ef3abcd539c4337883b4e8f7f91a2c91ee5bcd686ed96df9`.
The native RAM cache is private to one fixed-model process and one active
lease. The adapter is exercised from checked canonical history leases, but
automatic canonical cache-miss routing and ordinary concurrent conversation
slots are still outstanding. Full checkpoint eviction now clears native RAM
entries as well as hot handles and disk checkpoints.

## Automatic canonical materialization, 2026-10-12

C01-AUTO and C01-DUPLICATE passed their executed checks. `BranchingModel`
now parks consumed numerical histories and checks the native RAM cache when a
hot/disk checkpoint is absent. A RAM miss replays the canonical history. The
adapter without a native history cache explicitly returns a miss. Detecting a
misbound checkpoint clears native history acceleration before rebuilding.

Nine fresh-process comparisons through the canonical API had maximum absolute
error 0.0 and 87 oracle-computed tokens. A hot-cache eviction restored from RAM
with zero prefix forward work. A different full prefix missed and computed its
nine tokens. Removing every hot/RAM/disk numerical checkpoint left the immutable
root intact and replayed its nine tokens. Each forced sibling append computed
one token. G0 51/51 and four reference mutants passed.

Regression testing exposed repeated parking retaining duplicate unpinned live
histories. Exact duplicates with no intermediate checkpoint history now replace
the old entry; pinned roots and differing history/image/steering keys remain.
The original RAM test first failed with two entries; after the native rebuild
it passed unchanged, including six exact fresh comparisons and actual allocation
release. The original C01 binding and C01-COLD identity tests also passed.
Four unchanged native executables passed 4219 cache, 972 validation, 1548 transfer
and 434 session checks. Original R01/R02/R03 probes passed.

[automatic-ram-validation.json](automatic-ram-validation.json) records executed
IDs, errors retained during development, source/build/model fingerprints and
measurements. Raw archive SHA-256:
`5b0f90aee8b05bcc4bc5bf381a9dc2b4e9ca1654c402f69117edafc942706cb5`.
The latest tested SUT and oracle copies are preserved in `native-auto-primary/bin`
under the owned execution directory. The profile remains unqualified. No G1-G5
PASS, ordinary serving parity, concurrent-kernel support, host-prefix sharing
benefit or latency improvement is claimed. Next: S01 slot ownership/scheduling.

## Serialized slots and ownership, 2026-10-12

S01-OWNER and S01 passed two real-CUDA implementation tests on llm-49/r4090,
Q8_0 weights / FP16 KV. Foreign-thread reads, writes and release attempts fail
before changing the lease; its original owner continues and closes normally.
The FIFO executes two canonical branch references sequentially, preserves
independent RNG cursors, and returns only after a durable CAS branch move.
Seven fresh-process full-history comparisons had maximum absolute error 0.0
and 70 oracle-computed tokens. FIFO execution measured 2.0762215069844387
seconds for two jobs; this is not an end-to-end latency benchmark. Green runs
had zero failures, errors or skips. Linux G0 passed 51/51 and four mutants
were detected. Assertion-red runs remain in the evidence.

[serialized-slot-validation.json](serialized-slot-validation.json) records
executed IDs and backend/build/model artifact fingerprints. Raw archive SHA256
`c76ce63086385e0253dbde9965c9ae4d2b47d49bf8254bc10b87bae523cd735d`.
The user confirmed serialized execution is the first prototype priority.
Ordinary serving integration, long contexts and profile qualification remain
unexecuted; no G1-G5 PASS is claimed. Next: cancellation and slot reuse.

## S02 cancellation and recovery component, 2026-10-12

`test_s02_invariant` passed on llm-49/r4090 after its recorded assertion red.
Queued cancellation releases only the identified pending job without token
consumption. Slot reassignment then succeeds. Stale revisions reject before
GPU work, preserve retry receipts, and clear queue activity. Injected interruption
before the second snapshot publication leaves the branch on the original
generation-ready history with its original RNG cursor; later work succeeds.
Complete hot/RAM/disk checkpoint eviction replays the nine-token root and leaves
root and sibling canonical bytes unchanged. Five fresh forwards were exact
(maximum error 0.0; 48 oracle tokens), zero green failures/errors/skips.
G0 passed 51/51; all four reference mutants were detected.
[slot-recovery-validation.json](slot-recovery-validation.json) contains executed
reports, retained red and numerical measurements. Real cache-admission pressure also passed: ten distinct retained histories
forced the eight-entry cache to evict numerical states. At measurement it
held 954,990,752 capacity-accounted bytes and 2,506,752 KV payload bytes
across 288 allocations. The oldest history replayed nine tokens and matched
its fresh oracle exactly. These counters are not process RSS. Final green,
G0 and mutation runs passed; S02 is VALIDATED for the recorded local API
component scope. Every-frontier process kills, GPU OOM and randomized
concurrent interleaving remain outstanding acceptance qualification. The
publication injection is not a process-kill or GPU OOM measurement.

## Fresh normal-prefill diagnosis, 2026-10-12

N01's diagnostic test passed after its recorded red. Eight new processes
measured the historical 127-token counterexample and a one-token control on
llm-49/r4090, Q8_0 weights / FP16 KV. Actual counters report the complete
history: normal prefill consumed n-1 tokens and the final verifier consumed
one; the independent token-level oracle consumed n tokens from an empty
session. All 248,320 logits per forward are retained.

The current normal chunk-1 vs chunk-128 error at length 127 is
1.3281426429748535; chunk-31 vs chunk-128 is 1.259131669998169.
Normal vs token-level maximum error is 2.688899040222168. Even the one-token
control differs by 1.1226537227630615, with no batched-prefix work. Top-1
matched in these six comparisons. These are absolute logit errors, not
percentages. The historical 1.5612177848815918 counterexample is preserved.

G0 passed 51/51 and four reference mutants were detected. No tolerance was
fitted or admitted. N01 validates diagnosis only; normal batched equivalence
remains unresolved. Source inspection identifies differing expert-dispatch
initialization as a hypothesis for the one-token discrepancy, not yet a
measured cause. [normal-prefill-validation.json](normal-prefill-validation.json)
records full-vector hashes, work counters, binaries and model fingerprints.
Raw archive SHA256: `189e983b183b1ed156c87c8f1d9eaa1595a204622d5a4547ba120ad6f52cdc67`.

## Corrected omitted resident-expert work, 2026-10-12

The private branch and fresh drivers had a shared inference defect: neither
attached `ExpertDispatch.plan` to the verifier. CPU dispatch classified resident
experts as GPU work and zeroed their CPU rows, while the verifier received an
empty GPU plan. Earlier exact branch/oracle comparisons therefore validated
isolation relative to the same defective operator; they do not prove ordinary
Strata model equivalence and cannot qualify the corrected build. Their raw
measurements remain historical evidence.

The driver now attaches the actual verifier plan, honors the parsed PCIe mode
and share, and clears the borrowed plan on return. A real one-token regression
first failed four comparisons by 1.1226537227630615. The corrected branch and
fresh drivers matched ordinary Strata exactly for both explicit share settings
(0 and 0.55): four maximum errors of 0.0. Each private forward reported two
resident expert entries and 478 CPU expert entries. The mmap configuration
performed zero PCIe expert groups in both settings, so PCIe execution itself
is not validated by these runs.

Corrected pinned executables are under `native-dispatch-primary/bin` on llm-49.
The new execution profile ID is
`397394a2a9a0103b9db198f3d55aba4689f0a44377d8335942c9c8a42e4ecdd1`.
The fresh executable contains no BranchSession, BranchPages or branch-driver
symbols (`nm -C`, executed). The final supporting suite passed eight tests, including one controller-only
test: 34 exact full-logit comparisons, of which 30 use fresh full-history
forwards (296 oracle tokens) and four compare private drivers to ordinary
one-token execution. Linux G0 passed 51/51 and all four reference mutants were
detected. Green suites had no failures or skips. A prior regression invocation
failed on two missing measurement-path environment settings; it is retained
alongside the successful rerun. RAM hits required zero prefix work; changed
prefix and complete-eviction misses each replayed nine tokens.

[dispatch-correction-validation.json](dispatch-correction-validation.json)
records executed IDs, final run selection, corrected build/model fingerprints
and measurements. Raw archive SHA256:
`fbbb697bfae7e95d28dd4b8ee2ae05a65a73fbc7d3eb235bcd12f79fe0f140d4`.
Normal batched-prefill equivalence and numerical admission remain unresolved.
HIP/SYCL builds were not executed; no G1-G5 gate PASS is claimed.

## Corrected full-history prefill diagnosis, 2026-10-12

N02-BASELINE completed eight new full-history forwards on the corrected
execution profile. One-token ordinary-versus-fresh comparisons were exact
for chunks 1, 31 and 128. At length 127, the respective maximum absolute
logit errors were 1.6786870956420898, 1.6211271286010742 and
1.595560759305954. Top-1 matched in each comparison; that does not establish
logit equivalence. Actual counters total 512 consumed forward tokens, with
126 prefill plus one verifier token on each ordinary 127-token forward.

The observation took 266.93 seconds, with no process failures or skipped
forwards. It executed zero registered acceptance tests. No new memory benchmark
was collected. N02 remains unresolved, not a gate PASS; this observation
introduces no tolerance or implementation change. See
[corrected-prefill-validation.json](corrected-prefill-validation.json) for
binary/model fingerprints, complete fixture, errors and full-vector hashes.
Raw archive SHA256:
`c161acb1eb491f48455d956429fbdacc9525c259175a995a62f007b56466a40f`.

## Two-token prefill counterexample, 2026-10-12

N02-SHORT executed 16 fresh full-history forwards and 12 full-vocabulary
comparisons at lengths 1, 2, 3 and 4. One-token controls stayed exact. The
smallest tested failing prefix is [100,117]: all ordinary prefill chunk
settings (1,31,128) differ from the corrected fresh driver by
4.67782187461853 absolute logits; top-1 is 2972 versus 9304. This is not an
accepted tolerance. The run took 81.21 seconds and computed 40 tokens.

N02-CONTROL attempted the existing ordinary --prefill 0 option. One-token
execution matched exactly, but the native Q8 pack rejected the two-token
ordinary request with exit 2: this path requires prefill. That failed run is
preserved, not skipped or counted as PASS. It took 13.51 seconds.

N02 and its ordinary control are BLOCKED pending a matched ordinary token-only
control or intermediate prefill-state instrumentation. The cause is not yet
proved. This is a backend investigation blocker, not a claim that source
changes cannot solve it. Independent queue work remains available. No G1-G5
PASS, baseline admission or memory measurement is claimed. The diagnostic
length/chunk selectors change only measurement inputs, not engine semantics.
See [short-prefill-validation.json](short-prefill-validation.json) for exact
fixtures, comparisons, failed control, work counts and fingerprints.

After these diagnostic changes, Linux G0 passed 51/51 and all four reference
mutants were detected. Log hashes are included in the short-prefill evidence.

## Ordinary token-step control implemented, 2026-10-12

N02-STEP passed its unchanged regression after the recorded exit-2 red.
The separate CUDA diagnostic target `strata-step` uses ordinary generate-path
verifier initialization and expert dispatch, then consumes the requested
history with T=1 run/commit calls. It does not link the branch or fresh driver
(symbol audit executed). It adds no production serving option.

Eight real forwards at lengths 1,2,3,4 produced four exact comparisons against
the independently linked fresh driver: maximum absolute error 0.0, 20 total
consumed tokens, matching expert counters and position frontiers. The two-token
ordinary control and fresh driver each executed 10 resident and 950 CPU expert
entries. Green took 31.49 seconds, with one test and no failures/skips. G0
passed 51/51 and four reference mutants were detected.

Both CUDA targets built. The rebuilt ordinary `strata` binary is byte-identical
to the preserved normal binary (SHA256
`e5a575d5a7c96a14a7365b6e1ac6bf8e35ef8832b9c9424a1871585a9dc6414d`).
The diagnostic binary SHA256 is
`7b65ed5e0da33bfc055a75ec266e1d256120dcf7c84c2f2d12ded304840989e3`.
See [ordinary-step-validation.json](ordinary-step-validation.json) for the
source/build/model identities, executed runs and measurements.

The missing ordinary token-only comparison primitive now exists. N02's prefill
mismatch remains unresolved; direct state-buffer comparison after the first
token is still missing. No batched-equivalence, memory-benefit or G1-G5 PASS
claim follows. HIP/SYCL were not built; the new target is CUDA-only.

## First consumed state compared, 2026-10-12

N02-STATE added read-only instrumentation to the separate CUDA diagnostic,
with a missing-dump assertion red followed by the unchanged passing test.
After consuming token 100, each path exported 169 components totaling
118081584 bytes: recurrence, convolution, PLE, indexer state and only populated
resident FP16 KV rows. 157 components differ. All 12 indexer block cursors
match; both PLE token windows are [-1,100]. These observations do not establish
that every positional/mask invariant is correct.

The earliest observed divergence is already in GDN ordinal 0: recurrence max
absolute difference 0.0029393713921308517, convolution 0.028350234031677246.
QSA ordinal 0 K-head-0 differs by 0.005859375; PLE history by
0.04052877426147461. The largest component difference is GDN 35 convolution,
0.5618761777877808. These are state-value differences, not logit tolerances.

Both instrumented final logit files match their prior uninstrumented files
byte-for-byte. The ordinary executable remains byte-identical after rebuilding.
G0 passed 51/51; four mutants were detected. The diagnostic test took 13.07
seconds. No acceptance gate, memory-efficiency or prefill-equivalence PASS is
claimed. The dump is deliberately limited to a one-token boundary and resident
FP16 KV; other layouts are rejected. The first responsible arithmetic operation
still needs isolation. See [state-comparison-validation.json](state-comparison-validation.json).

## First projection measured, 2026-10-12

N02-PROJECTION passed its unchanged diagnostic test after a missing-capture
assertion failed. The first-layer mixed input already differs by
0.0020284652709960938 (2531 values); QKV output differs by
0.028350234031677246 (10240 values). The latter equals the first convolution
history maximum difference. Divergence therefore precedes the QKV projection;
these measurements do not establish a convolution-storage defect or isolate
the responsible mixer operation.

All 340 previously captured state and final-logit files remained byte-identical.
The rebuilt ordinary executable also remained byte-identical. The diagnostic
passed in 13.336 seconds; G0 passed 51/51 and four reference mutants were
detected. No gate admission or batched-prefill equivalence is claimed.
See [projection-comparison-validation.json](projection-comparison-validation.json)
for executed run IDs, payload sizes, hashes and limitations. The raw archive
was transferred and its SHA-256 verified locally.

## Corrected operator calibration started, 2026-10-12

N03 recorded an assertion red for the absent frozen baseline. Executed dual-engine
admission passed with nine simultaneous samples and peak combined GPU allocation
17136 MiB. The calibration now selects the actual admission oracle and verifies its
SHA-256, with an explicit source revision instead of the obsolete default. All six
existing model-free calibration-input tests passed. The full nine-length, three-repeat
matrix is running as q8-operator-20261012T073213 on llm-49; no frozen tolerance or
numerical gate PASS exists yet. See n03-admission-validation.json.

N03 interim regression runs N03-0e14968ee33349a18f5981555d9e2385 (G0) and
N03-90f64d663ce3478097a938e99035688a (mutants) passed. These use the original
unqualified profile binding; final frozen-profile validation is pending. A direct
audit of the first seven completed forwards checked saved logit SHA-256, finite
values, exact input histories, and consumed/forward counters. The calibration
process remained live; no rerun was launched.

## Private build serving smoke, 2026-10-12

At the user's request, the normal persistent serving engine was exercised through
StrataEngine with real Q8_0 weights and FP16 KV, using the unchanged existing
conversation_cache_parity.py reuse assertions. Seven requests passed in 124.62
seconds: two baseline requests with parked-conversation cache disabled, and five
candidate requests covering A, B, A continuation, B return, and checkpoint return.
A continuation restored 33 prompt tokens after B; subsequent B/A returns reused
28/48 tokens. Generated IDs and required main-model state fingerprints agreed.
The baseline still uses live-prefix reuse and is not a completely uncached oracle.

This used the ordinary binary SHA-256 e5a575d5a7c96a14a7365b6e1ac6bf8e35ef8832b9c9424a1871585a9dc6414d,
not either private driver. The ordinary runner already binds its expert plan.
No additional serving wiring fix was needed for this smoke. No HTTP listener
was started. Full-vocabulary logit equivalence, batching and broad production
qualification remain unproven. Calibration yielded between requests and its
hold was removed after the serving processes exited. Evidence:
[private-serving-validation.json](private-serving-validation.json).

## E01 brought forward during calibration, 2026-10-12

With user authorization to advance independent work during N03, evaluation
provenance storage now has an executed CPU-only assertion red and unchanged
green test. Reports use content-addressed canonical JSON in a separate evaluations
directory, with hash verification, no-overwrite publication and ancestor checks.
The tests cover reopen, detached reads, source/score identity, malformed records,
tampering and unchanged snapshot/reference bytes. G0 passed 51/51 and four
reference mutants were detected. The registered G4-008 method is written but
unexecuted; it requires a frozen profile and actual model/oracle continuations.
E01 is preparatory work, not a validated queue ticket or a gate PASS.
See evaluation-records-prework.json. N03 remains the active validation ticket.

## 2026-10-12 llm-60 supporting GPU checks

Two real-backend supporting unittest methods passed, zero failures/skips: ordinary forced-step versus fresh oracle (eight forwards, four exact comparisons, 20 consumed tokens) and evaluation-record noninterference (33-token prefix plus three-token suffix, two fresh oracle requests/69 tokens). Maximum absolute error was zero. Snapshot bytes and branch head stayed unchanged after record publication/reopen. Remote raw artifacts were copied and every file SHA-256 verified. See `llm60-supporting-validation.json`. This does not qualify G4 or complete N03/E01: baseline calibration is still running and registered acceptance remains pending. Normal batched-prefill equivalence remains unresolved.

## 2026-10-12 E02 isolated evaluation prework

Executed deterministic E02 red assertion on llm-49, then passed the unchanged test with a Linux bubblewrap evaluator worker. Candidate inputs recursively read-only, recorded fixture bytes provided without executing tools, host store unmounted, network namespace isolated, independent RNG seeded per evaluation. Test probes blocked host-file writes/network access and distinct ERROR/UNKNOWN/FAIL/TIMEOUT outcomes. G0 passed 51/51 and all four reference mutants were detected. See `evaluator-isolation-prework.json`. No registered G4 acceptance run or ticket VALIDATED claim; GPU/controller noninterference and report composition remain pending.

## 2026-10-12 E02 report integration

Isolated scoring now composes into the existing immutable evaluation record and persists through Store.put_evaluation. Executed assertion red then unchanged green for report/snapshot identity, source/fixture/runtime fingerprints, reopen, foreign task-root rejection, unchanged controller/history/branch reference. Both E02 CPU tests passed, G0 51/51, mutants 4/4. Four registered G4 methods (003/004/005/010) are written but unexecuted pending frozen calibration. No gate PASS or queue VALIDATED claim. Evidence: `evaluator-record-composition.json`.

## 2026-10-12 E03 validated-candidate selection prework

Executed red then unchanged green for validity-first selection, all-failed/unknown/no-report cases, missing checks, unresolved checks, stable ties, incompatible specifications, conflicting judgments, retry receipt and stale CAS rejection. All six A/B/C input orders select C (8), excluding B (10 with FAIL). G0 51/51; reference mutants 4/4. Added registered G4-006/007 with real model histories and an actual spawned-process CAS race; not yet executed. Evidence: `evaluation-selection-prework.json`. This remains prework while N03 calibration runs.

## 2026-10-12 E04 four-future workflow preparation

Executed the missing-real-demonstration red assertion on llm-49. Added run_real to the existing demo plus four registered G4 methods: A/B/C and rewound D, independent persisted evaluation, validity-first C adoption, saved-checkpoint eviction, native engine restart, fresh oracle at every suffix boundary, and direct-counter cold reconstruction of winner/losers. Syntax checked only after implementation. Green and all four registered cases remain UNEXECUTED pending frozen calibration. All 11 registered G4 methods now exist; this is method coverage, not passing acceptance. Evidence: `evaluated-futures-prework.json`.

## 2026-10-12 evaluator host prerequisite and E04 regressions

E04 addition preserves the standalone toy demo; executed toy command passed, G0 51/51 and mutants 4/4 on llm-49. Real E04 green remains unexecuted. On llm-60 the unchanged E02 isolation test FAILED (one failure, zero skips): expected PASS but sandbox returned ERROR. Kernel audit confirms AppArmor unprivileged_userns denies bwrap setpcap/net_admin; network namespace creation fails. Evaluator-dependent G4 is BLOCKED on llm-60 under current host policy. llm-49 has executed working isolation; prioritize llm-60 for inference and run evaluator-dependent acceptance on llm-49 after its own baseline qualification. No security policy was changed. Evidence: `llm60-evaluator-prerequisite.json`.

## 2026-10-12 N03 finalization validation

Added a finalizer to the existing profile builder that preserves the pinned build identity while attaching calibration evidence. Executed red then unchanged green for rejection of a saved incomplete real run and the same incomplete rows falsely labeled FROZEN. No profile output is permitted on either failure. Full path verifies model/build/admission fingerprints, all 27 raw frontier files and exact token inputs, direct counters, 18 recomputed errors and the predeclared tolerance rule. Completed-run path remains unexecuted until calibration finishes. G0 51/51 and mutants 4/4 passed. Evidence: `calibration-finalization-check.json`.

## 2026-10-12 P01 authorization red

Executed test_p01_invariant on llm-49: expected AssertionError because Store.for_principal is absent. Test covers unauthorized known-ID snapshot/history/fork/reference/append/evaluation access, grant escalation, root-specific read grants, grant persistence/revocation and zero snapshot payload bytes read on denied operations. Implementation remains pending; no G5 method/pass claimed. Evidence: `authorization-prework.json`.

## 2026-10-12 llm-60 evaluator prerequisite resolved

User explicitly authorized global protection changes on this test box. Changed only runtime kernel.apparmor_restrict_unprivileged_userns from 1 to 0; AppArmor remained enabled (Y), no reboot or calibration restart. Both unchanged E02 CPU methods passed (2 tests, zero failures/skips), including host filesystem/network isolation and immutable report composition. llm-60 is available again for evaluator-dependent G4 after its frozen baseline; earlier BLOCKED host status is superseded, original failure retained. This is a host prerequisite PASS, not G4 acceptance. Evidence: `llm60-evaluator-host-fix.json`.

## 2026-10-12 P01 principal-bound store prework

Unchanged P01 CPU red now passes: same underlying immutable store, durable root grants, restricted identity binding, denied reads before snapshot payload access, fork/move/append/evaluation checks and revoke-after-reopen. Added model access checks before cache restore/forward/checkpoint access. G0 51/51; mutants 4/4; both evaluator CPU regression methods passed. Added registered G5-006 testing hot-cache denial and direct work counters; unexecuted pending frozen profile. History deletion authorization remains pending its GC API. Evidence: `authorization-prework.json`.

## 2026-10-12 P02 sensitive storage permissions

Executed red with umask 0: newly created store directory was 0777 rather than required 0700. Unchanged test now passes with private directories and 0600 files, including grants, evaluations, references and interrupted staging. Real reads as nobody (uid 65534) fail with PermissionError for history/evaluation/staged bytes. P01 regression also passes; G0 51/51; mutants 4/4. Native checkpoint directories now use the same private directory helper. Registered G5-007 written but unexecuted. Declared policy is owner-only plaintext, explicitly not encryption. Evidence: `sensitive-storage-prework.json`.

## 2026-10-12 P03 retention and read leases

Added named historical pins, branch/evaluation reachability and POSIX flock-backed active read leases. Materialization and evaluation hold a lease. A real spawned child proved active pin visibility and automatic release on termination. Initial test cleanup hung in multiprocessing.Event.set after killing the waiter; preserved interrupted traceback, removed that cleanup operation without changing assertions, and reran corrected test red against 214cc3e8 then green. Three P01-P03 tests, two evaluator regressions, G0 51/51 and mutants 4/4 passed. No history deletion/GC yet; GPU lease integration unexecuted. Evidence: `retention-leases-prework.json`.

## 2026-10-12 P04 explicit history collection prework

Executed P04 red then unchanged green. History is retained by default; release_history makes an identity eligible, and owner collection sweeps only released unreachable records in the requested root. Test preserved live-head ancestors, named pins, evaluation candidates and a real child-held lease; collected the released orphan and later the released lease snapshot. Create/append/fork/lineage/evaluation publication now share a reentrant reference transaction lock with collection. G0 51/51; four P01-P04 tests; two evaluator regressions; mutants 4/4 passed. Crash/fork/append schedule tests and GPU cases remain outstanding. Evidence: `history-collection-prework.json`.

## 2026-10-12 P04 process fault validation

Two process-based tests passed on llm-49: eight competing fork/append-versus-collection schedules preserved valid histories; os._exit(42) after first physical unlink preserved remaining ancestry and a committed retry receipt, and a reopened collector completed cleanly. Reversing deletion order in an isolated source copy was rejected by the unchanged crash test (AssertionError), demonstrating the test detects parent-first deletion. Added G5-008/009 real GPU materialization/collection tests; unexecuted. Concurrent evaluation/rewind schedule coverage remains to expand. No gate PASS. Evidence: `history-collection-processes.json`.

### P04 evaluation and rewind schedules (2026-10-12)

Four CPU process tests passed on llm-49: eight fork/append races, four rewind races, collector crash recovery, and collection while public evaluate holds its actual history lease and after report publication. An isolated mutant removing the evaluator lease failed the new test. G0 passed 51/51 and reference mutation smoke caught 4/4. No native code changed. Registered GPU qualification remains pending the frozen calibration. Evidence: `history-collection-evaluation-rewind.json`.

### Registered G5-009 concurrency coverage (2026-10-12)

Expanded the registered case to synchronize collection, fork, rewind and real isolated evaluation across four processes while a GPU materialization holds the candidate. It requires unchanged canonical bytes, correct revision/receipt, valid evaluation and post-concurrency fresh-oracle agreement for candidate/root. This revision is syntax-checked only, not executed: frozen calibration remains pending. CPU process evidence above is supporting evidence, not a substitute for this registered run. Manifest: `registered-collection-concurrency.json`.

### U01 checkpoint compatibility prework (2026-10-12)

Strict manifest validation now rejects undeclared fields, unknown schema versions, Boolean versions/sizes, mismatched contracts/profiles/positions and invalid payload identities before native deserialization. Executed assertion red then unchanged green on llm-49; isolated Boolean-version mutant caught. G0 51/51 and reference mutants 4/4 pass. G5-003 is written but unexecuted: reject incompatible saved state, explicitly evict derived checkpoints, cold replay and verify canonical IDs/controller bytes/revision plus fresh logits and work counters. No numerical conversion or gate PASS claimed. Evidence: `checkpoint-upgrade-prework.json`.

### U02 rollback and receipts prework (2026-10-12)

Executed four red assertion failures for numeric/Boolean schema acceptance; strict reference marker, branch, order and legacy migration version checks now pass unchanged tests. Actual child processes exited 73 before/after branch rename; retry produces one receipt/revision, payload mismatch and stale revision reject, canonical snapshot bytes unchanged. Five collection regressions, G0 51/51 and reference mutations 4/4 pass. Registered G5-010/G5-012 written but unexecuted. Actual two-release executable rollback remains outstanding; format simulation is not that measurement. Evidence: `rollback-receipts-prework.json`.

### llm-60 current CPU regression run (2026-10-12)

Copied 138 hash-verified source/test files at d3d67a24 to isolated `python-validation-d3d67a24`, leaving running numerical calibration untouched. First combined run: 13 pass/1 fail, because E01 recursively counted P01 authorization index as a report. Corrected the CPU test to require one canonical report, one snapshot-only access index and no other matching files; retained hash/corruption assertions. Re-execution passed 14/14, G0 51/51 and reference mutations 4/4. Original failure and source overlay hash preserved in `llm60-current-cpu-validation.json`. No GPU gate claim.

### Q01 explicit draft matrix (2026-10-12)

Added `docs/support-matrix.json`: one pending Q8_0/FP16/T=1/Linux/ext4/CUDA/token-ID/serialized-lease target with ten explicit unsupported, unmeasured or failed categories. CPU declaration test red then unchanged green; llm-60 G0 51/51 and reference mutants 4/4. Registered G5-001 written, unexecuted. Host filesystem observation found llm-49 `/tmp` is tmpfs although its workspace is ext4: prior default temporary CPU stores there exercised tmpfs, and future ext4 matrix runs must set TMPDIR to an ext4 test directory. llm-60 workspace and `/tmp` are ext4. Evidence: `supported-matrix-prework.json`.

### Q02 generator/reducer substep (2026-10-12)

Seeded generator emits append/fork/reseed/generate/rewind/checkpoint/evict/evaluate/retry/release/GC instructions referencing prior results. CPU test checks 10 reproducible 40-step programs and a dependency-sensitive reduction counterexample. Executed red then unchanged green; mutant accepting a different failure signature was caught. llm-60 G0 51/51 and reference mutants 4/4 pass. This is only the generator/reducer: real interpreter, independent logical oracle and GPU campaign remain incomplete. Zero real state-machine sequences executed; registered >=1000 requirement unchanged. Evidence: `state-machine-helper-prework.json`.

### Q02 independent logical oracle substep (2026-10-12)

Added a test-only graph model using tuples/dictionaries/work lists, without Store/backend imports: sibling token histories, immutable node mapping, branch revisions, idempotent receipts, pins/releases and ancestor reachability. Executed assertion red then green on Windows; both Q02 CPU tests also pass on llm-60. Removing receipt roots from the isolated reference model was detected. Real operation interpreter/numerical campaign still pending; zero registered sequences executed. Evidence: `state-machine-logical-oracle.json`.

### Q02 real interpreter written (2026-10-12)

Added actual BranchingModel/FreshOracle operation execution with independent graph comparisons, per-boundary logits, immutable-byte checks, branch/receipt checks, isolated evaluation, checkpoint/evict/release/GC, and persisted operation/error/counter reports. Singleton-support generation checks exact token and draw frontier; reseed checks key/cursor. Missing interpreter assertion red executed; implementation is syntax-checked only and real green remains pending frozen profile. Campaign/failure reduction orchestration and registered >=1000 method are not complete. Evidence: `state-machine-real-interpreter.json`.

### llm-60 numerical baseline frozen (2026-10-12)

Completed all 27 fresh-process forwards and 18 repeat comparisons. All comparisons have maximum absolute error 0, freezing atol=0/rtol=0 by the unchanged 2x-baseline rule. Finalizer independently read/hash-checked all raw float32 frontiers, token fixtures, model receipts, commands, binaries and consumed-work counters. Original finalization failed on descriptive operator text; exact known descriptions are now accepted only after identical executable hashes/commands, preserving execution/model IDs and both descriptions. Unknown description rejection, N03 profile test, G0 51/51 and reference mutants 4/4 pass. Cumulative G1 is RUNNING on current primary checkout; calibration alone is not gate PASS. Evidence: `llm60-frozen-calibration.json`.

### G1 campaign deliberately interrupted for draft scope (2026-10-12)

Stopped the verified G1 process tree after 28 completed numerical comparisons, max absolute error 0.0. The first registered boundary test did not finish; zero completed registered methods and no G1 PASS. G0 had passed 51/51. Original stdout/stderr, traces, measured bytes/counters and SIGINT receipt preserved. Prioritized focused GPU checks consistent with the requested rough prototype validation. Evidence: `llm60-g1-interrupted.json`.

### Real eleven-operation smoke PASS (2026-10-12)

llm-60 completed append/fork/reseed/generate/rewind/checkpoint/evict/evaluate/retry/release/GC: 11 operations, 14 fresh-oracle boundaries, 464 oracle tokens, maximum absolute error 0 with frozen atol=0/rtol=0. Native work consumed 68 tokens; 33 leases acquired/released; zero integrity mismatches and VMM failures. Test elapsed 537.328 seconds, initially overlapping G1. Retained store/report/traces on host; local raw report hashes recorded. One deterministic smoke sequence only, not registered G5-002 or gate PASS. Evidence: `llm60-state-machine-smoke.json`.

### Bounded serial speed comparison (2026-10-12)

Built untouched upstream base 7695859a and ran eight serial requests on each of untouched serving, modified serving and the immutable branching API on llm-60/Q8_0/FP16 KV. All 24 requests completed, output tokens agreed across all paths, and eight API consumed frontiers matched independent fresh forwards with max error 0 at frozen tolerance 0. Actual disk reload read 119010952 bytes; complete eviction forced 38 forward tokens for the 36-token B history plus two generated tokens. Summed request times: stock 42.122s, modified serving 42.181s, API 50.345s. Startup separately 3.463s, 3.233s, 2.596s. Warm API requests improved but the complete mixed hot/cold sequence was slower. Different prefill operators and cache budgets prevent an isolated cache-only speedup claim. One fixed-order short fixture; no performance certification. Harness regression 1/1, G0 51/51, reference mutants 4/4. Evidence: `llm60-serial-speed.json`.

### Branch-aware web workspace (2026-10-13)

383 Python methods passed; branch UI passed 14 checks in each of three browsers. Live Q8 chat/fork/isolation/clear/restore/browser reload and server restart passed on llm-60. SQLite stores immutable presentation history and movable references. Ordinary serving replays the selected history; native GPU snapshots are not connected to the UI. No numerical oracle or new gate qualification. Evidence: docs/context-cow/CHAT_WORKSPACE_VALIDATION.md.

### Compact UI and cached 1K/4K measurements (2026-10-13)

60 browser checks and 20 store/HTTP methods passed. Enabled six native prompt checkpoints and an 8 GiB/eight-slot conversation cache on llm-60. Twelve long-context requests completed; native cached reuse was measured. All six original-versus-repeat output equality assertions failed. An identical 4660-token HTTP payload after server restart differed cold versus warm, while warm versus warm matched; first reuse counter was zero. No logit oracle or numerical error measurement. Native GPU COW UI adapter remains absent. Archive retains SQLite history and forces checkpoint=false for new requests; old native entries follow bounded eviction. Evidence: docs/context-cow/SLEEK_UI_AND_LONG_CONTEXT.md.


### 2026-10-13 - Direct branch controls

Fork, rewind, restore and clear now act immediately. Fork names are automatic; branch rename uses a name-tag icon and clear uses a bin. Saved tips remain recoverable. Controls disable during moves to avoid an observed browser timing race. 72 browser checks passed (24 each Chromium, Firefox, WebKit), using mock inference and real SQLite. Initial failures retained in docs/context-cow/results/direct-branch-controls-20261013. No native correctness qualification was run; caches remain enabled and the cold/warm output disagreement remains open.

### 2026-10-13 - Simplified branch history viewer

Canonical SQLite ancestry now drives chat progress and a collapsible SVG/HTML branch graph. Counts use saved messages, including subgroup sharing; previous terminal paths are recoverable. Draft text and attachments survive same-tab switches in memory. Revision conflicts refresh without replaying the edit. Executed evidence: 398 server methods, 114 graph browser checks and 72 existing workspace browser checks PASS, with zero failures/skips in those final runs. Initial failures retained. Live 1K/4K counts matched direct SQLite reads; no new inference issued. Native prompt and conversation caches remain enabled, configuration unchanged. Deployed source fingerprints match local source. llm-60 server PID 1300778, log server-branch-viewer.log, source /home/dflanag3/branching-g3/web-review-20261013. Details and screenshots: docs/context-cow/BRANCH_VIEWER.md; machine-readable profile: docs/context-cow/results/branch-viewer-20261013/profile.json. This is UI/presentation history evidence, not G1/GPU sharing certification. Cold/warm output disagreement remains open; native GPU COW handles are not connected to the web workspace.

### 2026-10-13 - Dynamic portrait branch viewer

The actual four-branch same-tip fork was captured in Chrome and reproduced in a real SQLite UI fixture. The viewer now stays vertical, docks beside chat above 1100px and above chat on smaller screens, groups equal tips, animates cards and SVG curves, preserves pan on unchanged refresh, and keeps the active ending in view. Zoom/Fit, mouse background pan, reduced motion, root fork/rewind, readable saved-point labels, disabled unused restore, and a tighter phone toolbar are implemented. Final browser runs: 84 dynamic checks, 114 graph checks and 72 workspace checks PASS (270 total), no failures/skips in those final runs. Initial failures retained. The live user page showed all four tips fully visible at 100% scale. No native model request was issued by the live review. llm-60 PID 1300778 remained running; configuration and caches unchanged. Deployed frontend source hashes match local source. Source backend code and reference equations unchanged; no G1 or GPU COW qualification is implied. Current screenshots/video/tutorial: docs/context-cow/DYNAMIC_BRANCH_VIEWER.md; machine-readable profile: docs/context-cow/results/dynamic-graph-20261013/profile.json. Cold/warm numerical disagreement remains open.

### 2026-10-14 UTC — strict durable resume prototype, NOT QUALIFIED

Implemented strict exact-checkpoint restoration, save-before-CAS publication, consumed suffix blocks, normal generated-token decode, and completed native CUDA-copy witnesses. llm-60/Q8/FP16 executed 128-token prefix, two different four-token suffixes, eight outputs each, and a second restart from a generated-token boundary. New processes loaded 121413624 native bytes per root restoration with zero prefix forward tokens, in 0.385/0.352 seconds after engine startup. Both continuations matched uninterrupted tokens/frontiers/controllers; generated-boundary restart passed. Derived-image retention at 16 GiB caused a real cuMemCreate OOM; restoring the original 1 GiB bound removed it, with zero integrity mismatches and zero allocation failures in the corrected run.

Fresh full-history agreement FAILS after the first output: maximum absolute error 1.9153637886047363, normal top token 320 versus batched 309. The independently uncached normal decode matches the restored frontier exactly and exhibits the same disagreement with uncached full batched prefill. First differing layer remains unidentified. Frozen atol=0/rtol=0 unchanged. Five preceding full-history comparisons passed exactly; expansion to 1K/8K stopped. The initial evidence writer rejected the derived infinite normalized error at zero tolerance; raw finite frontiers preserved the failure, independently diagnosed. Reporting correction has two passing tests.

G0 51/51 PASS; 11 supplemental control-plane checks PASS (ten process-kill points, synthetic native bytes); two evidence checks PASS; five real audit methods: four PASS, DR-003 FAIL, zero skips. Cumulative G2 command stopped at G1 with missing CTT_PROFILE: zero methods, four setup errors; G2 did not run. Nonzero RNG/grammar/pending UTF8, full real crash/OOM/eviction matrix, target repetition/memory peaks, and larger contexts remain unrun. No G1/G2/G3 gate PASS. GPU evidence predates final controller-rejection/reporting guards; no current-source GPU qualification. CUDA only; HIP/SYCL/Windows durability untested. llm-49 compiled the initial base and verified 189721071389 model/pack bytes, no runtime campaign. llm-60 chat server restored at PID 1426679, native PID 1426681, original config hash 4083878345d5cd966e187d3da9eae26ec538a7cfe8858c17880903af9d968227, authenticated workspace HTTP 200. Facts, graph, source/build/model IDs and raw data: docs/context-cow/DURABLE_RESUME.md and docs/context-cow/results/durable-resume-20261014/.

### 2026-10-14 - Native resident request primitive (bounded PASS)

llm-60 Q4 / FP16 KV ran prefix 128, suffixes A/B of four tokens and eight greedy outputs each. Both branches matched independently initialized matching-operator references: 16 full-vector comparisons, maximum absolute error zero. Timed generation: A 97.856 TPS, B 109.138 TPS. Generation performed eight forward tokens each, zero Prefill tokens, zero captures and zero restores. Integrity checking remained enabled: 2,013,265,920 device bytes hashed per eight-token request. Original parent serialized bytes remained unchanged; cancellation left one selected token consumed; native process exit observed. This is a private branch-driver primitive using real Verifier execution, not ordinary --serve integration, canonical publication or restart qualification. Raw build/profile/result: docs/context-cow/results/native-resident-20261014/request-build.json, q4-request-profile.json, q4-request-tiny.json. Tested profile 118f45383fce97d06f0d67e45762c22faacc9006f79601dbcfe097486cd8e8eb.

CPU-only request protocol regressions: six PASS after retained failing tests; bulk controller fold: three PASS; mixed operator receipt validator: four PASS. G0 51/51 PASS. These CPU fixtures do not qualify RNG, grammar or pending-decoder restoration on GPU. The original Prefill-only receipt validator still rejects normal-decode receipts. No registered gate status upgraded.

Corrected ordinary Q8 baseline completed: nine measured fresh and nine measured resident 8K/512 requests, output counts 13-128 and 26-128 respectively. Median streaming TPS 82.176 / 82.077; median whole request seconds 3.587 / 1.924. Synthetic tokens, variable early stops, no long-output claim or numerical qualification. Warmups excluded. Independent greedy repeats differ; cause unproven. Retain that evidence. Initial baseline reporting failure is preserved. Server was restored with unchanged configuration and authenticated HTTP 200 after both campaigns.

Expanded primitive campaign launched on llm-60: worker 1511103, /home/dflanag3/branching-g3/native-request-expanded-20261014. Sequential Q4 1K/64/16 every generated frontier; Q4 8K/512/128 sampled at 1/16/64/final; Q8 128/4/8 every frontier. Stop on first unexpected failure, then restore original chat server in finally. Launch is not a result; inspect worker/process/result files. Canonical turn publication, mixed-operator durable restart, Q8 long context and >=2K-output throughput remain incomplete. Private PC/box-git only.

### 2026-10-14 - Expanded native primitive and integrated Q4 disk restart

Primitive worker 1511103 finished PASS, restoring server 1514603/native 1514605 with authenticated HTTP 200. Q4 1K/64/16: 56 full-vector comparisons, zero error, A/B 103.81/109.11 TPS. Q4 8K/512/128: 144 comparisons, zero error, A/B 105.84/108.40 TPS; sampled COW output frontiers at 1/16/64/128, independent repeated native reference also included. Q8 tiny128/4/8: 32 comparisons, zero error, A/B 75.78/45.99 TPS. All generation loops had zero captures/restores and preserved hashes; these timings exclude boundary publication.

Added checked native position/count/chunk receipts with token digests, schema-3 identical-native-operators-v1 checkpoint binding, and one-capture canonical greedy request publication. Empty suffix resumes the supported active controller without resetting its stream/cursor/scope; new input starts a new greedy scope. Legacy schema-2 batch-only validator remains strict. Supplemental CPU suite 38/38 PASS, G0 51/51 PASS, reference mutants 4/4 detected. Red failures are retained; no mocked GPU qualification or registered gate promotion.

Integrated GPU campaign initial prepare FAIL: runner operation ID exceeded Store's 64-character limit. The first digest-only fix failed the CPU test because an ID must start with a letter. Final full-digest URL-safe encoding with a letter prefix passed the unchanged test. The failed native process exited and original server recovered to HTTP 200. Evidence retains all failures.

Corrected integrated campaign worker 1517606 at /home/dflanag3/branching-g3/resident-resume-20261014-r2 passed Q4 tiny, 1K and 8K. Each independently restarted Python/native processes; root disk restore and generated-four-token restore performed zero prefix forward work. Exact tokens, finite full frontiers and canonical controllers matched uninterrupted execution; independent matching native references/repeats passed. Q4 8K root loaded 332013048 native bytes in 0.883s after startup; generated restore 0.795s. A/B generation 1.205/1.175s for 128 actual outputs; full logical API requests 1.955/1.741s including restore/suffix/capture/publication, excluding startup and later disk-save acknowledgment. Q8 integrated tiny is still live at this checkpoint, not PASS yet. Inspect process handles and result files. Host disk observed 261 GiB available, superseding the earlier 16 GiB observation. Full gate certification, stochastic/controller/crash scope beyond the bounded fixtures, serving integration, multi-context admission, >=64K context and >=2K outputs remain outstanding. Private PC/box-git only. Details/chart: docs/context-cow/NATIVE_RESIDENT_REQUEST.md.

### 2026-10-14 - Q8 bounded restart PASS, private transport fixed, v4 campaign live

Worker 1517606 completed all four v3 cases PASS, including Q8 tiny with separate producer/resumer processes, exact matching-native reference boundaries/controllers and zero prefix work on disk restoration. Original chat server recovered to PID 1522244/native 1522246 and authenticated HTTP 200. Result/worker evidence is retained; no original G1-G5 status is upgraded.

Removed a duplicate legacy RAM-cache park for identical-native-operators-v1: this strict profile restores its canonical checkpoint's owned COW image or exact disk payload, never the legacy history cache. Other profiles keep their prior behavior. Added an explicit conservative reference-extent/entry budget for derived images (default unchanged, hard maximum 32 GiB). Red admission/copy tests retained; current supplemental CPU suite 42/42, G0 51/51 and four reference mutants PASS. This is not GPU qualification of the new source yet. Resource extent limits are not measurements of actual deduplicated physical GPU memory or whole-process RAM.

Frozen api-v4 profiles retain fast 8192-token chunks, hashes and separate model/execution identities. New runner checks every generated boundary for prefixes below 8K, otherwise 1/16/64/final plus the four-generated-token disk restart. Worker 1526378 is live on llm-60 at /home/dflanag3/branching-g3/resident-resume-v4-20261014, first Q4 tiny child 1526397 confirmed live. Sequence: Q4 tiny; separate GSQ-RCO Q3 tiny; Q4 1K and 8K; synthetic Q4 64K+8K/up to2048 output with 98304 capacity, 8192 MiB conservative checkpoint extent budget and 8192 MiB VRAM reserve; Q8 tiny/1K/8K. Stop on first unexpected failure and restore original server configuration. The larger capacity is a new profile; no checkpoint interoperability claim. All v4 GPU results and 64K/long-output performance are unqualified at launch. Early stopping will be reported. Serving integration and realistic codebase fixtures remain outstanding.

Direct llm-60 SSH/Git to private box-git now works with a dedicated source-restricted key; old explicit restricted profiles preserved. Both aliases, private Git fetch and dry-run receive tested. Complete raw archive transferred server-to-server: 3781330625 bytes, SHA256 bc040a2e4f1eeebb09ae289d79cb7a90c1c5d776bfd8d82dba53ae4e461fc5e5 on both hosts. Destination /srv/data/git/private_context_cow.evidence/20261014-native-resident/native-resident-evidence-20261014.zip. No full raw archive on this PC: user questioned the transfer, it was stopped and only the incomplete agent-created download was removed. Code/summaries/receipt remain local and private. No further permission blocker; see docs/context-cow/PRIVATE_TRANSPORT.md. No public GitHub changes.
### 2026-10-14 — completed v4 native-request restart campaign

The llm-60 v4 worker exited with PASS: Q4 128/4/8, 1K/64/16, 8K/512/128 and 64K/8K/2048; Q8 128/4/8, 1K/64/16 and 8K/512/128; and the previously scheduled GSQ-RCO Q3 tiny fixture. All eight phase exit codes were zero. The original chat configuration was restored and authenticated HTTP returned 200. This is the explicit matching-native-operator prototype, not original G1–G5 certification. Full frontiers agree exactly at the recorded boundaries; target checks sample outputs 1/16/64/final and the generated restart at token four, not every output.

Q4 64K produced 2,048 actual outputs on each independent branch: generation 58.03/58.26 TPS; complete logical request 54.58/55.00 TPS. Root disk restore loaded 1,829,608,952 native bytes in 4.179 seconds with zero forward tokens. Q8 8K produced 128 outputs each: generation 44.36/44.19 TPS; request 33.29/34.83 TPS. Q8 root restore loaded 332,013,048 native bytes in 0.795 seconds with zero forward tokens. One measured request per branch, synthetic token fixtures. Request timings exclude model startup and later durable disk-save/audit acknowledgment. Hashes remain enabled. Compact summaries and the terminal worker receipt are in docs/context-cow/results/native-resident-20261014; raw vectors/controllers and native checkpoints remain on llm-60.

The complete focused CPU regression run passed 48/48 with no skips, G0 passed 51/51, and mutation smoke detected all four reference mutants. The initial combined invocation omitted tests/implementation from PYTHONPATH and had two import errors; retained the failed log and corrected invocation, without editing tests. A real-source fixture contains an 8,192-token prefix and two different 527-token suffixes, without repeated source padding. Its process-separated Q4 campaign passed in 167.106 seconds: 128 actual outputs each; generation 106.49/107.26 TPS, request 65.09/70.67 TPS. Disk restore loaded 332,013,048 bytes in 0.791 seconds with zero prefix work. Matching tokens/controllers and sampled frontiers are exact. New Q8 64K/8K/2048 is now live under /home/dflanag3/branching-g3/resident-real-v1-20261014; its result is pending. The frozen v4 source/build is reused; the new fixture-capable harness is separately frozen as api-real-v1. A further real-source 64K fixture is prepared but unexecuted, with actual 8,335-token suffixes.

Q4 remains primary research; Q8 is the final objective. User prefers above 40 TPS on Q8 but accepts context-dependent lower speed. AP-IQ3_XXS is transferring to /home/dflanag3/models/huggingface/agentionai/Qwen3.8-Flash-Next-AP-GGUF/AP-IQ3_XXS/ and is not loaded or hashed while incomplete. Completed Unsloth IQ1 remains a later exploration, not the primary path. Q8 long-context performance, real-code results, repeated measurements, multiple-context admission and ordinary serving integration remain outstanding. All changes/evidence remain private.
### 2026-10-14 — Q8 long-context result and client timing

The Q8 64K-prefix/8K-suffix campaign completed with matching-native-operator PASS in 740.854 seconds. Both Python/native producer processes exited before restore. Root disk restore loaded 1,829,608,952 bytes in 4.135 seconds with zero forward tokens. Resumed outputs stopped naturally at 419 (A) and 60 (B): generation 24.05/30.62 TPS, logical request 19.44/12.48 TPS. Target comparisons sampled 1/16/64/final where available and included restart at A token four. This is exact bounded restart evidence, not a >=2K-output performance result, not original G1–G5 certification. Fresh native references measured A 419/13.4562 = 31.14 TPS and B 60/1.44146 = 41.62 TPS; those loops emit audit vectors and are not a clean ordinary-serving baseline. No cause of the slowdown has yet been timed separately. Hashes remain enabled. Original chat configuration restored and authenticated HTTP 200; worker exited.

Added a separate-process CLI arrival measurement harness. Tests were written first and the initial missing implementation, missing TPOT fields and missing numeric-counter helper failures are retained. Five protocol tests now pass; the earlier combined CPU run passed 52 methods before the fifth protocol test was added. G0 remains 51/51 and all four reference mutations were detected. Actual client GPU measurements are pending at launch. Streamed consumed events, logical snapshot receipt and durable acknowledgment are distinct. TTFT, mean/median/p95/max received token gaps, complete logical-request and durable-request latency are measured by the caller. Native work counters must exclude prefix recomputation and hidden disk restore during a resident request. Completed answers are parked on disk and their GPU images released so the tested prefix remains resident. A one-token response cannot manufacture a steady-token rate. Reference verification runs outside native generation timing but inside durable-request latency, and this scope is documented.

The isolated client worker is launched on llm-60 under /home/dflanag3/branching-g3/client-stream-v1-20261014. It stops the authorized identified chat server, runs a Q4 real-code client pilot, then Q8 8K resident and disk runs (one warm-up plus three measured repetitions each), then Q8 real-code 64K with actual 8,335-token question continuations and up to 2,048 outputs. It stops on any unexpected failure and restores the original server configuration. Q4 remains primary; Q8 long-output goal, multiple-context admission, memory-tier measurements and ordinary serving integration remain incomplete. See docs/context-cow/CLIENT_STREAM_MEASUREMENT.md. Private PC/llm-60/box-git only.
### 2026-10-14 — repeated Q8 CLI arrival measurements complete

The Q4 real-code client pilot passed both 128-output requests. Q8 8K/512/128 resident and disk clients each passed six measured requests after separate warm-up pairs. For resident, medians across requests were TTFT 0.696 seconds, median gap 22.82 ms, per-request p95 gap 24.94 ms, steady received 44.44 TPS, logical snapshot receipt 3.694 seconds/34.65 TPS, durable receipt 4.168 seconds/30.71 TPS. For disk, corresponding medians were 1.449 seconds, 22.82 ms, 24.94 ms, 44.47 TPS, 4.450 seconds/28.76 TPS, 4.923 seconds/26.00 TPS. Durable latency includes reference validation and answer export as well as checkpoint/CAS publication. Startup and initial loading are separate. These are same-host subprocess measurements, not HTTP or remote-network rates; no controlled cold filesystem-cache claim. Native work counted suffix/output tokens only and resident requests loaded zero hidden disk bytes. Parent checkpoint hashes stayed unchanged. Tokens, controller/history records and final full logits matched qualified references. Updated focused CPU suite: 53/53, G0 51/51, reference mutants 4/4 detected, no final skips. Chart and exact individual measurements: docs/context-cow/CLIENT_STREAM_MEASUREMENT.md and results/native-resident-20261014.

The worker remains live on llm-60 PID 1546176, now running real-code Q8 64K with two actual 8,335-token continuations and up to 2,048 outputs. Its native process was confirmed live, with no result yet. A two-second read-only sampler records GPU usage, native RSS/high-water mark, CPU time, affinity and host memory; sampling began during the client campaign, not before the pilot. Do not claim exact physical peaks from sampled data. The complete worker will restore the original chat configuration after the real-code job. Goal remains incomplete: Q8 long-output throughput, native versus COW timing attribution, multiple-context GPU/RAM/disk admission and ordinary serving integration.
### 2026-10-14 — preliminary real-code Q8 long-output timings

The still-running real-code Q8 64K job prepared both actual 2,048-output continuations. A measured generation 45.92 TPS and logical request 42.51 TPS; B measured 37.70 and 35.47 TPS. This replaces no completed result: preparation/boundary checks are still running and restart plus independent-reference qualification remain pending. The synthetic 419/60-output slowdown remains recorded. These differing histories demonstrate why context length alone cannot be used to attribute the bottleneck; model computation/expert traffic and state-management costs still need separate timings. Captured partial machine-readable observation in docs/context-cow/results/native-resident-20261014/q8-real-64k-preliminary.json, explicitly marked pending. Worker 1546176 and campaign child 1549049 were confirmed live on llm-60. Do not claim completed restart success, measured client TPOT or goal completion from these preliminary generation timings.
### 2026-10-14 — real-code Q8 64K restart PASS; host-tier validation underway

The previously pending real-code Q8 64K/8335/2048 campaign completed matching-native-operator PASS in 1165.787 seconds. Both branches generated 2,048 actual outputs. Resumed A generation 45.861 TPS/request 41.219 TPS; B 37.653/35.402 TPS. Root disk restore loaded 1,829,608,952 bytes in 4.087 seconds with zero saved-prefix forward work. Producer/native exit, fresh A repeat exactness, branch isolation, canonical controller continuation and generated-token-four restart passed. COW numerical checks sampled prefix and outputs 1/16/64/final plus midpoint; they do not certify every token. Source/model/profile fingerprints and full comparison counts are in q8-real-64k-summary.json. Fresh direct native work was 21.3253 seconds prefill plus 25.458 seconds generation for A, and 21.313 plus 35.0895 for B; it emits audit vectors, so it is not a clean normal-serving benchmark. Prefix reuse lowers initial computation, but the measured full COW requests are not faster than those native compute totals. Retain this limitation and attribute write preparation versus computation before further optimization. Original chat configuration restored, authenticated HTTP 200, worker exited. No formal G1–G5 PASS.

Added bounded host checkpoint parking using the existing native serialized bytes, preserving canonical history/controllers/references, complete frontier and execution receipts. Transient numerical files use a verified tmpfs mount when available; durable checkpoint location and format are unchanged. Five new CPU methods passed; complete focused regressions 58/58, G0 51/51, all four reference mutants detected. Frozen new API/profile identities are recorded separately. First Q4 real-GPU pilot stopped before comparison because the final Python image release was queued but not drained. Its original harness and failure are retained. Corrected harness calls the existing lifecycle API to drain releases before the unchanged zero-native-handle assertion; source/profile files remain frozen.

Corrected Q4 tiny and 8K and Q8 tiny passed: three contexts, six RAM-only switches with durable files inaccessible, zero retained native snapshots at the boundary, measured host-to-device copies, suffix/output work only, exact uninterrupted controller/history/tokens/frontiers, unchanged parent bytes, disk fallback and independent fresh references. Prefix/suffix/final numerical checks only; actual output counts are in each report. Host serialized payloads are copied, not physically shared. Q8 8K remains live on llm-60 under host-context-v2-20261014, worker PID 1559013; no outcome yet. See docs/context-cow/HOST_CHECKPOINT_PARKING.md. Code and completed summaries are backed up through private Git; newer full raw-state archives still need independent box-git backup. Goal remains active: long-context client arrivals, physical memory admission, COW cost attribution, larger multi-context cases and serving integration.
### 2026-10-14 — bounded GPU/RAM/disk context switching complete

All four corrected host-context-v2 jobs completed PASS on llm-60: Q4 tiny 108.211 seconds, Q4 8K 125.024, Q8 tiny 393.690 and Q8 8K 354.818. Each tested three synthetic contexts, six RAM-only switches, three fresh references, unchanged parent bytes/controller histories/frontiers and strict zero-prefix-forward disk fallback. Zero native saved handles before RAM-only switching; verified tmpfs staging. Native host-to-device copy counters increased on every switch. Actual outputs per context were Q4 tiny 8/1/1, Q4 8K 128/128/3, Q8 tiny 8/2/1, Q8 8K 2/128/2; report early EOS without claiming long runs for these fixtures. Total parked serialized payloads were 364,240,872 bytes at tiny and 996,039,144 at 8K. No shared-host-payload/G3 claim. Worker exited after restoring the unchanged chat configuration and authenticated HTTP 200. Full report files and pinned profiles retained privately. The separate real-code 64K Q8 2048-output restart pass remains valid for its frozen earlier profile; it has not yet been repeated with this host-tier source or the CLI arrival collector. Continue with long client-arrival repetitions, direct native stage timings and measured multi-context memory admission; ordinary serving integration and fresh raw-archive backup remain outstanding.
### 2026-10-14 — native stage instrumentation built and small GPU check PASS

Added timing at actual consumed native request sites for preparation, forward/commit/logit-copy computation and finish. No operator, hashing policy, numerical tolerance or state format change. Successful finish increments the timed-token counter; token progress follows completion. Source tests first failed on the absent implementation, then passed 2/2, including wrong operator and duplicate-handler rejection. Full focused suite 60/60, G0 51/51, four reference mutants detected. The probe actually compiled against the frozen base with new generated-driver hashes; build receipt retained as stage-build.json. Timers measure blocking native wall time, not CUDA-event durations.

Q4 tiny completed PASS with eight outputs per branch and exact independent A/B/A-repeat checks. Preparation averaged 1.209/1.087 ms per output, computation 8.564/7.692 ms and finish 0.117/0.066 ms. Native stage sums fit inside the independently measured Python generation interval; forward/timed-token work counts matched. Checks cover prefix, final frontiers and generated tokens, with fresh-repeat comparison at every dumped frontier; no new G1 qualification. Large real-code Q4 and Q8 64K/8335/up-to2048 timing cases remain live sequentially on llm-60 under native-stage-v1-20261014, worker PID 1566539. Do not extrapolate the small timing result to long context or disable integrity checks. Original chat configuration will be restored by the worker. Full raw evidence after the old v3 archive still awaits separate verified box-git archival; code and result summaries are privately committed/backed up.

### 2026-10-14 — measured Q4 long-context preparation cost

The instrumented real-code Q4 64K/8335/2048 case completed PASS in 266.557 seconds, with both branches producing 2,048 outputs and exact independent A/B/A-repeat checks. Per output: preparation 9.038/9.068 ms, forward/commit/logit-copy computation 7.996/7.982 ms, finish 0.117/0.119 ms. Generation 57.438/57.376 TPS, logical request 53.471/53.638 TPS. Preparation is the largest measured native stage for this fixture; it includes synchronization, sealed-byte verification and tail preparation, not just memory allocation. The request counter deltas recorded 4,742,273,040,384 device-hashed bytes and 37,049,008,128 digest-copy bytes per branch, including suffix preparation within the request. No individual hash/kernel/copy timing split yet. Timers remain blocking wall time, not CUDA-event-only time. Keep every-byte integrity coverage; investigate metadata comparison/transfer cost before changing the backend. Q8 64K timing remains live on the same worker; no result yet. No extrapolated Q8 or full gate qualification.

### 2026-10-14 — Q8 long native stage result and SHA attribution witness

The timing-v1 worker completed all three jobs PASS and exited. Q8 real-code 64K/8335/2048 finished in 619.332 seconds; both branches produced 2,048 tokens and matched independent A/B/A-repeat references with zero error. Per output A/B: preparation 9.235/9.276 ms, model work plus frontier copy 12.937/16.798 ms, finish 0.126/0.129 ms. Generation 44.367/37.793 TPS; logical request 41.159/35.549 TPS. One measurement per branch, excluding startup and later durable acknowledgment. Parent frontier unchanged; fresh-repeat dumped frontiers exact. Original chat configuration restored with authenticated HTTP 200. Source/profile fingerprints remain those of frozen timing-v1. Chart and actual results: docs/context-cow/NATIVE_PREPARATION_COST.md.

Added narrower blocking wall counters around all-pool digest address upload, hashing/synchronization and digest download. The supplemental native witness first failed to compile with missing counters, then passed on real CUDA; the existing ordered-page hashlib test passed unchanged (three subfixtures). A 512 MiB isolated probe passed three process repetitions, three full-byte passes after warm-up each: whole call 2.356–2.408 ms/pass, hashing plus synchronization 1.151–1.154 ms, digest download 0.282–0.287 ms, address upload about 0.006 ms. Host allocation/other work contributes to the remaining interval; CPU digest comparison and inference are outside this witness. Existing chat server stayed resident; no competing inference job was observed before measurement. These are not complete-request speedups. No hashes, checked extents, ownership semantics, numerical tolerances or checkpoint formats were weakened. New counters are standalone-CUDA tested; inference execution with the new counters is not yet qualified.

Linux G0 51/51 PASS and four reference mutants detected. Local Windows G0 attempt ran 11 tests with two fcntl import errors; native Windows store support remains absent. Two generated-driver source tests passed locally after correcting the command's working-directory path. CUDA only for the new native witness; HIP/SYCL untested. Detailed receipt, red compile evidence and raw benchmark summaries are private. Goal remains active: remove measured preparation overhead, repeat full requests, long client-visible arrivals, large multi-context memory admission and ordinary serving integration. Post-v3 full raw archives still need independent box-git backup.

### 2026-10-14 — persistent digest scratch implemented; real Q4 long request PASS

Added a private, preallocated host digest buffer and an explicitly borrowed fresh-result view. Only immediate all-pool verification uses the view; snapshot seals and audits retain their owned results. Every sealed byte is still rehashed and compared before any tail detachment. No successful-check caching, expected-hash substitution, skipped extent, numerical tolerance or canonical/checkpoint-format change. Added actual host workspace allocation/live-byte counters. The new CUDA test first failed to compile on the absent method, then passed independent hashlib, later-mutation detection, reordered/smaller plans, cleared failure outputs, stable scratch pointer, no hot-loop allocation and device/host release checks.

The 512 MiB isolated hashing witness passed three repetitions: median whole pass 1.484 ms versus 2.400 ms baseline, about 38.1% lower. This does not represent inference TPS. Rebuilt digest, BranchPages, BranchSession users and generated programs against the copied staged headers; no changed class layout linked to an old compiled user. Binaries and sources have new execution identities, recorded in digest-reuse-native-build.json and prepared profiles.

Unchanged native GPU regressions passed preparation 546 checks, session 434, integrity 30 and lifecycle 14,728; these are assertion counts from four native programs, not registered acceptance method counts. Linux G0 51/51 and four reference mutants passed. Q4 tiny exact model A/B/A-repeat comparisons passed. Q4 real-code 64K/8335/2048 then completed PASS in 255.991 seconds, with both branches producing 2,048 actual outputs and exact independent references. All generated tokens and final full-frontier hashes also match the preceding frozen baseline. Preparation fell from 9.038/9.068 to 6.653/6.686 ms/output; generation rose from 57.438/57.376 to 66.727/66.673 TPS, and logical request from 53.471/53.638 to 61.460/61.672 TPS. One run per branch; startup and later durable acknowledgment excluded. Hashed/digest-copy byte totals unchanged and request host workspace allocation delta zero. No extra numerical or G1-G5 certification claim.

Worker 1575823 is live on llm-60 at /home/dflanag3/branching-g3/digest-reuse-v1-20261014, current Q8 64K timing child 1578121. After exact timing comparisons it will run real-code Q8 64K/8335/2048 process-separated disk and generated-token restart, stopping on unexpected failure and restoring the unchanged chat configuration. These Q8 outcomes remain pending. Original server is temporarily stopped under existing authorization. Frozen api-digest-v1/profile/source/binary paths must not be edited during the campaign. Ordinary serving integration, long CLI arrival measurements, large multi-context admission, later AP/IQ1 canaries and full newer raw-archive backup remain outstanding. Goal remains active. Private PC/llm-60/box-git only.

### 2026-10-14 - Paused for user review; new Q8 timing and restart complete

Q8 real-code timing completed PASS in 610.560 seconds, 2,048 actual outputs each. Generation A/B 49.705/41.677 TPS, logical requests 45.721/38.975 TPS; preparation 6.750/6.789 ms/output. Tokens/final frontiers match the preceding baseline and independent references, error zero, fixture hashes and checked/downloaded bytes unchanged, no hot-loop host workspace allocation. These are resident-prefix continuation measurements, not disk-inclusive or ordinary-serving rates. Before/after chart and provenance retained.

The separate current-profile Q8 disk/process restart completed PASS in 1085.604 seconds, 13 sampled full-frontier comparisons, unchanged prefix bytes and exact token/controller/history continuation. New producer and consumer Python/native processes exited; generated-four-token continuation also passed. Root disk restore loaded 1829608952 bytes in 4.107907 seconds with zero prefix forward tokens. Subsequent resumed generation A/B 52.108/41.813 TPS, logical requests 46.323/39.065 TPS; preceding disk load is a separate interval. Original G1-G5 certification remains unqualified.

User requested recap/handoff and pause, then explicitly requested that the chat server stay off. The queued 64K client began before the pause action reached it. Its first warm-up was interrupted by SIGTERM: 1271 consumed token events, zero snapshot/durable events and zero completed measured requests. The wrapper retained FAIL/exit -15; this is a requested interruption, not a numerical failure or qualified latency result. Automatic server restoration exited with code 1; subsequent process, socket and GPU inspection showed server off and no active compute processes. No restart was attempted afterward. Follow-up queue 1580633, sampler 1581825 and backup worker 1583635 are stopped; completed campaign 1575823 and interrupted maintenance wrapper 1584775 exited. No test, archive or soak remains scheduled to start automatically.

Archive selection now supports explicit frozen versions and rejects missing/escaping/duplicate roots; tests first failed on absent collect_files, then passed 2/2. The planned newer raw backup was stopped before execution. Complete raw campaign data remains on llm-60; the earlier v3 archive is the independently verified box-git raw backup. Resource traces and standalone witness files outside the planned ZIP need separate backup. Current detailed recap, phases/subphases, plan-file mapping and safe server-off resume instructions: CURRENT-HANDOFF.md. Do not reuse old PIDs, mutate frozen profiles, overwrite partial client directories or infer full gate qualification. Private local Git/box-git only.


### 2026-10-14 - HTTP integration checkpoint f24e6178

Authenticated canonical namespace/catalog and context/prepare/answer/ask HTTP
controls are committed and privately backed up. Supplemental serving 72/72 and
G0 51/51 passed on llm-60; NAMESPACE-HTTP-2026-10-14.md and its two JSON profiles
retain exact scope and IDs. Core 179 is the preceding unchanged-source result.
No new GPU, numerical, speed or G1-G5 qualification.

Projection and branch actions are not integrated: review reproduced duplicate
root annotations within one namespace and found a removed legacy rewind
condition lock. Luna is correcting/testing those isolated tickets. Next: review
corrections, integrate, connect browser, then qualify complete Q4/Q8 routes.
The ordinary chat server remains off. Private Git only.


### 2026-10-14 - Canonical projection and branch actions integrated

Integrated projection commits 3bdb07d9/f0c347fa and checkpoint-validated fork/
typed rewind fbfa8857. New complete-source checks on llm-60: core186/186,
serving86/86, G0 51/51 PASS; zero failures/errors/skips/xfails. Profiles are
BRANCH-ACTIONS-INTEGRATED-{CONTROL,SERVING,G0}-2026-10-14.json. These are
CPU/filesystem/real-socket synthetic-computation controls, not GPU qualification.

Review reproduced same-namespace root-annotation leakage and corrected projection
to select direct branch provenance or reject ambiguous inheritance. Restored
legacy rewind synchronization; concurrent admission regression passed. Native
checkpoint validation occurs on CPU before typed branch publication; no native
lease or prefix computation is introduced. Fork receipts still omit source-branch
provenance, so ambiguous inherited annotations remain an explicit restriction,
with a separate additive-metadata ticket started. Browser binding remains next.
Ordinary chat server off; no GPU campaign launched; private Git only.


### 2026-10-14 - Same-origin native browser transport

COW HTTP serves existing static UI, public native capability discovery and
canonical authenticated chat/branch/history projection on one origin. Namespace
fork and typed rewind are connected through the HTTP adapter; ordinary SQLite
workspace mutations are absent from this server. Full serving/control92/92 and
G0 51/51 PASS on llm-60, no failures/skips/xfails. WORKSPACE-HTTP-2026-10-14.md
and profiles retain exact IDs, hashes, test-discovery correction and the new
fixture's tuple/list assertion correction. Computation is synthetic in these
socket tests; no new GPU, speed or original-gate qualification.

Browser-native transport is active in Luna's isolated worktree. Fork source
provenance Store/coordinator ticket and matching projection tests are also active
in separate worktrees. These are not integrated yet. Ordinary chat remains off;
no native inference campaign started. Next integrate reviewed browser and source
provenance, then complete-route Q4/Q8 measurements. Private PC/box-git only.


### 2026-10-14 - Captured fork provenance integrated and tested

Integrated8ffbe67a Store/coordinator source provenance and953e4817 projection.
New forks bind source branch/revision/tip in digest and event. Source-less record
shapes remain unchanged. Projection follows captured revisions, retaining the
selected source annotations after source rewind, rather than merging annotations
at identical computational snapshots. Integrated llm-60 checks: core192/192,
serving93/93, G0 51/51 PASS, no failures/errors/skips/xfails. Exact IDs and hashes:
FORK-PROVENANCE-INTEGRATED-{CONTROL,SERVING,G0}-2026-10-14.json.

Browser code remains unintegrated. Root review found duplicate JavaScript method
keys overriding native controls, a mocked string branch receipt differing from
the real structured receipt, missing operation-ID prefixes, and streaming/draft
race cases. Luna is correcting these with stronger tests; earlier mocked browser
checks are partial evidence only. A real HTTP/Store synthetic browser fixture is
being prepared. Native agent is preparing the new namespace Q4 qualification
using the current harness and frozen source; no new GPU result exists yet.
Original G1-G5 status unchanged, ordinary chat off, private Git only.


### 2026-10-14 - Publication retry exposed without recomputation

Added process-scoped operation status, transient branch pending-request metadata
and explicit idempotent disk/CAS-only retry. No receipt is advertised until the
durable future succeeds; retry cannot race the unfinished failure notification.
An unchanged new race test first failed, then passed with the future-boundary
guard. Final llm-60 serving96/96, core192/192, G0 51/51 PASS, no failures/skips/
xfails. See PUBLICATION-HTTP-2026-10-14.md and its three JSON profiles. This is
CPU/filesystem/socket evidence using synthetic computation, not GPU fault scope.
Browser save-retry wiring remains outstanding; operation state is process-local.

Q4 namespace GPU first attempt failed preflight in0.012s: inherited older profile
omitted execution.GPU. No native worker started and no numerical case executed.
The failure is retained; a distinct GPU=[0] derived candidate is being prepared.
Do not call this a model or continuation mismatch. Browser fixes and actual-server
synthetic DOM tests remain active in isolated worktrees. Ordinary chat stays off;
no original gate promotion or public GitHub changes.


### 2026-10-14 - Real-server browser fixture integrated

Synthetic browser fixturef1345ba1 now uses actual COW HTTP, canonical Store,
coordinator, typed controllers, checkpoint serialization and projection. It is
loopback-only and explicitly synthetic; four tests cover HTTP flow, active
fork/resume/rewind, persistent Store reopen and SIGTERM cleanup. Integrated
serving100/100 PASS on llm-60, no failures/skips/xfails; exact IDs/source hashes in
BROWSER-FIXTURE-INTEGRATED-SERVING-2026-10-14.json. Prior core192 and G0 51
remain unchanged. This fixture supplies no GPU, model or throughput evidence.
Browser fixes and actual Chromium interaction against this fixture remain active.

Q4 namespace pilotv2 completed with zero-error independent references, but its
inherited execution capacity was12288: it does not qualify the requested96K
profile. Root supplied that older base and caught the mismatch on actual oracle
argv inspection. Native worker1792041 exited0; both branches produced8 tokens.
The pilot is retained, not promoted to a full-size result. Next run derives from
an established98304-capacity profile and verifies both actual command capacities
before launch. Ordinary chat stays off; private Git only.


### 2026-10-14 - Q4 namespace GPU pilot passes at requested capacity

The corrected 98,304-capacity profile passed a 1,612-token prefix plus distinct
58/44-token suffixes and eight actual outputs each. Independent matching-schedule
references matched tokens, greedy controllers, root/final full vectors exactly;
error zero, parent bytes unchanged, no repeated prefix work, native exit zero.
Root reviewed raw result, profile proof and derived-profile hash. See
NAMESPACE-Q4-FULL96-PILOT-2026-10-14.{md,json} and the PREFLIGHT JSON. This is a
short full-capacity pilot, not 8K/512/128 workload or long-output speed evidence.
Source predates publication-recovery/browser changes; those remain separately
qualified only by CPU/socket controls. Full workload fixture is being prepared.
Browser real-server tests and review corrections remain active. Chat stays off;
original gates unchanged; private Git only.

### 2026-10-16 - Four-client FIFO publication and natural CLI timings

FOCUSED-PASS: controlled publication hold permits later GPU work without moving
any pending branch or acknowledging durability early. Natural unchanged-server
Q4 benchmark: four warm-up requests plus three pairs of four128-output requests.
Median group latency13.481s serial/11.176s queued, ratio-of-medians17.1% lower;
median paired reduction12.8%. This is instrumented client start-to-exit timing,
including observer trace serialization/fsync, not a clean native-only control.
Natural generated-token overlap0/9; source acquisition before preceding server
publication9/9 is not evidence of GPU computation overlap.

All32 generations/3616 outputs match exact tokens, full greedy controllers and
canonical histories;32 final full-vector comparisons error0. Reused qualified
independent references after exact fixture/profile/schedule/hash checks; no new
oracle process. Prefix work0, parent bytes unchanged, max GPU active1, four owned
HTTP/native PIDs exit0 and absent. Integrated CPU9/G0-51 pass without skips;
224 source-manifest files match local source. No production changes this ticket.
Report: docs/context-cow/Q4_CLI_PUBLICATION_OVERLAP_20261016.md. Private compact
backup independently verified1602 members/161715155 data bytes; archive163809280B,
SHA67a2640dafea4357f52f2fe110d82cb2951bdbfc73a6f169092881513b24618d.
Actual numerical payloads remain onllm-60, not in compact archive. Root switch
clearing and post-job cache pruning are next measured optimization candidates,
not qualified fixes. Chat off, Q8 deferred, no cumulativeG1-G5 promotion.
### 2026-10-16 - Isolated bounded tree-retention candidate (GPU unqualified)

Qualified main remains7c97c1d7. Candidate worktree context-cow-tree-retention,
branch work/bounded-tree-retention-20261016: let existing CheckpointCache LRU
budgets retain owned native images across roots; preserve prior pruning for
unbounded adapters. Three new synthetic retention/admission tests ran red/green.
Expanded CPU101:100 pass,1 pre-existing missing-checkpoint expectation failure,
0 skips/xfails. Unchanged baseline branch-action suite reproduces the same1/7
failure. Focused retention/canonical-eviction17/17 pass; G0-51 command/wrapper0/0
and complete JSON pass. Do not describe the aggregate as green. No old tests,
reference equations or tolerances edited. No new native/model/profile/GPU speed
qualification. Details: docs/context-cow/BOUNDED_TREE_RETENTION_20261016.md.
### 2026-10-16 - Isolated Q4 hot-tree retention real-GPU FOCUSED-PASS

New profile107cab9654 / executioncdbcda6778 binds candidate coordinator7042b31f
fromeff02e29. Existing image byte budget8GiB; entry limit3->8. Fresh store, no
old numerical checkpoint retag/import. Small8-output CLI plus16x128 campaign:
17 generations/2056 outputs,14 new independent uncached oracle processes,
814 full-vector comparisons error0; all tokens/full greedy controllers/history
exact, parent bytes unchanged, suffix/output work only,20 owned PIDs exited0
and absent. Prefix/final candidate checks, every dumped fresh-repeat frontier.

Six hot requests load zero native file bytes, median2.536s/128 outputs,
aggregate50.32 whole-CLI TPS; token stream115.61-117.83TPS, TTFT0.362-0.387s.
Three disk-restart A calls load307/323/329MB native bytes and take3.542/3.460/
3.480s. Native file loading can stage from RAM; not physical disk-read claims.
Same-budget old-policy speed control and retained-image pressure remain UNRUN;
do not attribute a percentage gain to code when entry capacity also changed.
Expanded CPU101 remains100pass/1 baseline expectation failure,17focus/51G0 pass.
No existing tests, numerical tolerances or reference equations edited. Candidate
NOT INTEGRATED; stable main implementation remains7c97c1d7. Chat not restarted.
Q8 deferred, private Git only. Report: docs/context-cow/BOUNDED_TREE_RETENTION_20261016.md.

Private compact backup/readback verified2251 members/111076617 data bytes;
archive113920000B, SHAb944c6f5fb671c9268ee3d38bc0cad7ff26d3608e84c8ce81b51536239fad803.
Original checkpoints/full arrays remain onllm-60; model/native state excluded
from archive. No job automatically scheduled after the completed audit.

### 2026-10-16 - Equal-budget Q4 retention correctness passes; timings mixed

Completed old-policy control at the same8GiB/eight-entry budget and two repeated
policy pairs. Four arms execute128 generations/16384 outputs. Every arm passes
818 full-vector comparisons at error0;18 direct paired final vectors per pair
are exact. Twelve new independent uncached oracle processes were launched for
the first control; remaining audits reuse only their own exact-profile reference
results after complete schedule/hash/process checks. All owned native/HTTP/oracle
PIDs exited0 and are absent; no inference or automatic next job remains.

Retention loads0 native file bytes in18/18 hot requests per arm; control loads
5448560644B in17/18. First pair median9.93% lower but total8.68% worse, with CPU
tests overlapping candidate. Quiet reversed pair total0.44% lower but median4.27%
worse: whole-CLI43.19TPS candidate /43.00 control. This does not support a general
speedup claim. Native model computation is comparable; source-restore response
gaps336->67ms, suffix-feed274ms unchanged. HTTP->request_started marker93->602ms
locates extra time before that marker, not necessarily pure queue waiting.

CPU catalog profile reads68-116MB canonical snapshot bytes per candidate chat to
validate unrelated earlier answers when only root formatting capability is needed.
Existing stores contain unequal earlier histories, another timing confound.
Targeted root-query work is isolated/unqualified in context-cow-root-metadata.
Separate publication ownership fix is CPU-tested, under primary review, not
covered by these GPU profiles. Expanded CPU101 remains100pass/1 known baseline
expectation failure; no tests, tolerances or reference equations changed.

Additional audit hashes4037996648B across12 actual child payloads;36 paired native
payload identities agree. Original prefixes/forward work and greedy histories/
controllers remain correct within tested scope. Full hashing retained, Q8 deferred,
chat off, private Git only; no original cumulative G1-G5 promotion.

Private comparison archives independently verified: v1 SHA45e0632d... /1540 members,
v2 SHAeb197dec... /1803 members; exact full hashes in TREE-RETENTION-PAIR*-BACKUP
JSONs. Audited completed-child eviction freed4038287360B after first backup;
all220/322 canonical files and six original prefixes unchanged. After verified
second backup, evicted second-pair children release4038291456 allocated bytes;
all412/514 canonical files and six original prefixes unchanged, free5080805376B.
Full child numerical re-audits now require recreation; original prefixes and
reference arrays remain. Report: docs/context-cow/TREE_RETENTION_SAME_BUDGET_20261016.md.

### 2026-10-16 - Publication handoff ownership CPU candidate

Primary-reviewed sourcea45638c8 and new test38aa3012 pass focused8/8,
related regressions37/37 and G0 assertions51/51, zero skips, command/wrapper0/0.
Tests reproduce pre-submit pin/lease leaks, retry submission leaving an unresolved
future, queued-then-rejected work later publishing, and loss of principal binding.
Final unchanged principal test fails against preceding581e5f41 source as expected,
terminal1/1. Earlier interrupted RED teardown/packaging failures remain preserved.

Worker owns prepared state until native cleanup and accepted writer submission.
Rejection unpins retained failed bytes for ordinary LRU; same-operation retry is
disk/CAS-only while those bytes/history remain available. Executor acceptance gate
prevents an orphan queued callable publishing after reported rejection. Retry
retains its principal-bound Store/model. No new public API/format/hash shortcut.

Private archive1689600B SHA809abde072cd8a866d01b722141f526d528506f771fdd02a06e90416a1e2ce84,
independent readback240 members/1418857 data bytes, no extraction, backup/readback
0/0. See PUBLICATION-HANDOFF-OWNERSHIP-{CPU,BACKUP}-2026-10-16.json and handoff.
Synthetic CPU only: no GPU/model qualification, no integration/main deployment,
no cumulative G1-G5 promotion. Baseline CPU expectation conflict remains separate.
Q8 deferred, chat off, private Git only. Combined GPU source requires a fresh
execution profile and newly prepared checkpoints; never retag older states.

### 2026-10-16 - Combined Q4 retention, publication ownership and root query

Combined source97bab1a2 passed CPU200/200 and G0-51, no skips/xfails. Real Q4
smoke12 vector comparisons and three-tree32-request/4096-output campaign818
comparisons match independently initialized uncached native references at error0.
Full greedy tokens/controllers and parent bytes agree; prefix work is not repeated.
Candidate checks cover prefix/final frontiers; fresh repeats cover dumped frontiers.
Hot18 requests:50.348 whole-CLI TPS, median2.54563s, TTFT369.27ms, TPOT8.51508ms,
last-token-to-durable1.02918s, native loaded_file_bytes0. No general isolated
speedup or validation-tax claim. Same-store targeted root query15-20ms versus
full catalog64-854ms, identical root metadata. Q8 deferred, chat off, private only.

Separate legacy suite6/7 retains missing-checkpoint expectation failure. User
explicitly approved replacing that obsolete rejection with metadata fork/retry
success and reported reconstruction. Its corrupted-payload checks stay. Separate
worker ticket context-cow-eviction-notice adds CLI notice; not yet integrated.

Private full-reference archive1687490560B, SHAd70e93c1ca3fc665886dc3ee41f53bb82feff2364c6d7b0d60787f6ff83a8331;
1325 members independently read back. Completed child numerical eviction freed
2340659200B, all226 canonical files and three original prefixes unchanged.
No owned inference job remains. Original cumulativeG1-G5 status unchanged.
Report: docs/context-cow/NATIVE_COMBINED_Q4_20261016.md; resume details in
NATIVE-COMBINED-HANDOFF-2026-10-16.md.

### 2026-10-16 - Approved eviction semantics and terminal reconstruction notice

User approved metadata fork/retry after optional numerical-checkpoint eviction;
continuation may recompute retained history and must notify the user. Updated
only the obsolete implementation-test expectation, preserving every corrupted
payload rejection assertion. CLI prints one fixed stderr notice when the existing
source_recomputation_started event arrives. Ordinary cached restores stay quiet;
stdout stays generated text. Explicit reconstruction failure stops before any
later answer/success receipt and never echoes untrusted terminal control text.

Source0a156901 final combined CPU/filesystem/HTTP/CLI union233/233, G051/51,
zero failures/skips/xfails; source manifests unchanged. Historical baseline6/7
is preserved, superseded only for the explicitly approved expectation. No
registered gate, tolerance, math equation, backend operator or native format changed.
New notice socket suite7/7; original CLI/retry19/19 and branch actions7/7.

Ticket backup880640B SHA0f9e8896ee4dc24f7eb85496c16a296992e99c8531be5a8806e2e9bbb6c998b8,
185 members independently verified; final combined CPU backup296960B,
SHA14d9be091a71b183785b0345077c66d664d6554d92a6450a866d39bcc361e161,
23 members independently verified. Authored summary CRLF normalized to LF;
raw bytes retained, semantics/source/tests unchanged, format receipt committed.

Real Q4 GPU32/4096,818 comparisons/error0 and hot50.348 whole-CLI TPS remain
bound to preceding source97bab1a2/profilefb2d3237; the notice overlay is CPU-only.
Original G1-G5 qualification unchanged; Q8 deferred, chat off, private Git only.
Next: qualify the client notice through an actual evicted-source GPU continuation,
then continue multi-tree pressure/recovery and native-overhead attribution. No
long job, soak or GPU campaign was started automatically after these results.
# 2026-10-16: longer Q4 grammar requests, FOCUSED-PASS

Two questions reused a 7,231-token code prefix, adding512/488 tokens and generating
128 tokens each. Separate raw-native references imported no checkpoints. One
audit pair, one warmup pair and three measured pairs matched exact tokens/full
controllers/history.20 sampled full-frontier comparisons,error0. Parent345577772B
image whole-byte SHA unchanged;10reused requests performed no prefix forward work
or disk read/write. Medians generation104.80/104.81TPS; branch workflow73.03/73.08TPS,
latency1.753/1.751s, firstconsumed0.389/0.391s. Timestamp callbacks enabled.
CPU343/G051 pass, no skips. All3Python/3native lifetimes terminal/absent.
See docs/context-cow/GRAMMAR_LONG_REQUESTS_20261016.md and
GRAMMAR-LONG-QUALIFICATION-2026-10-16.json for exact scope/pins/test IDs.
No native-only validation-tax, Q8, new disk restart, HTTP or cumulativeG1-G5 claim.
Private raw archive20261016-grammar-long-v1/evidence.tar,70103040B,
SHAd4843707c7d045a14c91cf4b56e4e6bf8159cc002387ffdcf66723aed97210c5,
stream readback1136members/68832366dataB,0extracted.

User-authorized old-cache cleanup:265317737620B removed from165old dated Stores
using production disk-pool GC; canonical hashes unchanged. Full manifest/stat
inventory retained; payload bytes not rehashed. Current-day exemplars kept.
Previous statements that old derived payloads remain are historical/superseded.
Configurable30min RAM/disk idle expiry and obsolete-build cleanup are IN PROGRESS.
Chat stays off; Q8 deferred; private PC/box-git only. Original gates remain separate.

### 2026-10-16 - Changed-retry acknowledgment recovery

Found a production guard that rejected the original revision before looking up
an already committed changed-retry operation. Two new actual CLI/HTTP/canonical
Store tests failed with409 before the fix and passed after removing only that
premature guard. New operations still perform the existing CAS checks in _submit.
The tests withhold client journal completion and recover the original answer and
receipt immediately and after service restart, without additional model work.

Combined CPU regression199 executed:197 pass,2 previously reproduced checkpoint
metadata assertion failures,0 errors/skips. G0 rerun51/51 pass. The broad suite is
FAIL; no old assertion or required durable metadata was changed. This CPU fixture
uses synthetic inference and is not real-GPU or numerical evidence. Full executed
IDs, source hashes and raw log hashes: CLI-RETRY-IDEMPOTENCY-CPU-2026-10-16.json.
Work remains private PC/box-git; ordinary chat server remains off.


## 2026-10-17 latest: VC09 target numerical/restart PASS

8,192 text/control+1,073 image rows=9,265 cells; A/B512-token suffixes and128
outputs each. Independent audit71 sampled full-vector/7 controller comparisons,
error0, zero restored-prefix forwards, all9 process-separated stages exit0 and
all18 Python/native PIDs absent. See VISION-VC09-TARGET-2026-10-17.json/.md.
Private receiver-verified archive160,359,566B, SHA4de68706d5a6354e77b366c348cf625f865b8a53bac4df9ac11e871512a3f7a2.
Optional checkpoint payloads retired after backup; canonical/originals/vectors
retained. Tiny+medium+target169 sampled vectors/21 controller comparisons.

Next production task is thinking question suffix e01aa264, already CPU416+12
real-tokenizer/G0-51 PASS on its private task branch but GPU UNRUN. Frozen
runtime cow-thinking-user-suffix-source-v1/profile0c0bc546 created and offline
validated. Qualify real context->fork->plain text question/retry/restart before
serving measurements; never relabel old-profile numerical results. Then live
encoder/embed/resident/disk warm-up+3 timing, current text and supported matrix.
Original G1-G5 unqualified/Q8 deferred/chat OFF/private LAN only. Older sections
below are historical. No duplicate target job: campaign and audit are terminal.

## 2026-10-17 latest: thinking context/question/restart Q4 PASS

New renderer e01aa264/profile0c0bc546 now has real CLI/HTTP/GPU evidence:
370-cell image context, A/B new text questions, completed-answer followup,
original-request replay before/after process restart and encoder-free cold
question. Native work equals only new question+generated tokens in all four.
Cold question loads127,779,792B, reproduces resident tokens/full frontier.
Seven full-vector comparisons against separate forced-token fresh references
and cold/resident are exact/error0; original retries0 native jobs; all7 owned
server/native/reference PIDs absent. Independent audit/private backup verified.
See THINKING-SUFFIX-FLOW-Q4-2026-10-17.json/.md. CPU416+12 tokenizer+4 harness,
G0-51 PASS (overlapping scope). Source/model bytes pinned; no tolerance change.

Private archive64,520,784B SHA b50375ccb130f642e7ffa84f306bb55ce032494f4fba55fa09249747cb277aa5;
optional KV527,001,192B retired after verified backup, canonical/originals/full
vectors retained. Earlier target8K profile2e5e0a02 remains a separate exact169
aggregate sampled-vector campaign, not automatically transferred to new renderer.
BranchWrite load_context image CLI bridge is unsupported; existing mixed context
--parts-file route passed. New image suffix under thinking remains unqualified.

Next: VC09 performance runner with separate progress/result files, cold real
encoder+prefill, embedding-only reconstruction, resident/RAM/disk restore,
warm-up+3 repetitions, source-bound current text control and supported matrix.
Also close tiny/medium every-generated-frontier coverage in the numerical
runner (current evidence explicitly sampled), and audit remaining format/EXIF/
repeat/swap/authorization/controller cases rather than claiming complete gates.
No GPU job remains. Chat OFF/Q8 deferred/private LAN only/Windows steering.

## 2026-10-17 latest: every generated tiny/1K frontier PASS

Current renderer e01aa264/profile0c0bc546 now passes full small-case coverage:
tiny177 cells/32-token suffixes/8 outputs each ->102 full vectors; medium2097
cells/64-token suffixes/16 outputs each ->190. Every generated frontier checked,
not sampled. Both sizes have four independent raw references, three prefix
restarts and consumed-four restart;292 exact vectors/14 complete controllers,
error0, restored-prefix forward0. Independent terminal audits and receiver-
verified private backups pass;36 audited Python/native PIDs absent. Optional
native payloads retired after verified backup; canonical/originals/embeddings/
full vectors retained. CPU17/G0 51 pass. See VISION-EVERY-FRONTIER-2026-10-17.
Earlier sampled records remain historical; this closes that explicit gap.

Next: run_vision_latency.py CPU work is in progress, not GPU qualified. Measure
cold real encoding+prefill, embedding-only prefill, resident/RAM/disk questions,
current text control and return-to-image, one warm-up+3 measurements. Verify
actual source tiers/work and independent raw prefix/final references; report
whole CLI and stream TPOT/TTFT separately. Then supported-matrix audit/charts.
Original G1-G5/full VC09 unqualified; Q8 deferred/chat OFF/private LAN only.

## 2026-10-18 - Audited bounded vision authorization Q4 PASS

Seven intended real HTTP denials passed, followed by an authorized second namespace
reusing360 consumed cells with0 forward/encoder work. Valid question continuation
performed19+45=64 new forwards. Two independent forced-token full-frontier vectors
(248320 values each) are byte-identical/error0. Whole-parent128465832B unchanged.
Offline raw-vector/native-receipt/canonical/source/lifetime audit now passes;
HTTP/native/reference PIDs295776/295833/295938 absent, exits0. CPU18/G051 passed,
no skips. Initial harness and audit metadata-reading failures are retained.
Per-denial intermediate inventories were asserted live but not separately saved;
no independent re-proof of those intermediate inventories is claimed. Single API
key owns both namespaces; not multi-tenant isolation or a restart campaign.

See VISION-AUTHORIZATION-Q4-2026-10-18.json/.md and backup receipt. No GPU rerun
or backend change this turn. New thinking admissions1024; frozen512 successes
unchanged. Original G1-G5/full VC09 remain unqualified. Next production work is
generic BranchWrite interpreter/COW decision integration, then independent changed
workloads; avoid further fixture-specific scripts as a substitute for autonomy.
Q8 deferred/chat OFF/private box-git only.

Private archive receiver verified:261461992B, SHA256
`c09f0326a8ad2113e1878de12ace767f370566097bc486b1cdc481ad3416d4bd`;
328 members re-read, zero extracted files. Passing v2 optional KV is archived.

## 2026-10-18 latest - Bounded BranchWrite thinking ladder Q4 PASS

Actual CLI on llm-49 and authenticated COW/GPU on llm-60 completed a file
read/edit/readback/finish task. An externally changed file then forced host
rejection: 4K -> 8K -> 16K, two native planning forks, two retained failed tips.
The 8K attempt incorrectly relied on stale readback; 16K reread and repaired.
No tool choices or repairs were supplied by the fault harness. All thinking
closed naturally; success is not causally attributed to the larger allowance.

Executed BW 1f110bc0, COW runtime 9a289063, source-bound profile 2370721c/
execution b8102d41, Q4 UD-Q4_K_XL, FP16 KV, 512-token prefill, generated operator
normal-verifier-decode. CPU client 63/server 60 and post-run G0 51/51 pass without
failures/errors/skips. CPU totals overlap and are not registered gate counts.
Baseline 4 model calls/257 outputs; fault 9/2471, 201 separate CLI steps.
The first observer launch had an import setup failure before positive work;
retained separately. One real stale-readback recovery miss is captured as an
unreviewed LoRA candidate on llm-60, not approved for training/export.

Server generation 39.46/36.90TPS includes thinking/final/EOS and service costs.
This is not an isolated CUDA/old92TPS comparison. Native forward 16999,
prefill 14271, generated 2728, captures 14/restores 28, integrity mismatches 0.
No numerical oracle ran: max error NOT MEASURED. No native-process restart was
part of this trial. It does not requalify original G1-G5 or full VC09.

Raw private archive 17,814,866B, SHA256
5b75667aaca61cfbf47ef47a6bde821c0beb9ae9b33c3f1692dd7ce5aabb74a6;
2714 data files individually verified. Optional native payloads are inventoried,
not archived. After re-verifying that backup, the existing pool collector retired
6,142,278,502 derived file bytes; all 83 canonical file hashes stayed unchanged.
This was housekeeping, not an eviction acceptance test. Only a duplicate old
6.48GB local archive was removed after re-verifying its private retained copy.

All owned client/server/native jobs exited, ephemeral authorization revoked and
original authorized_keys restored byte-exact. Chat OFF/Q8 deferred/private only.
See BRANCHWRITE-THINKING-LADDER-Q4-2026-10-18.json. Next is generic sandbox
terminal exposure through the real model/CLI, then actual Ubuntu host-identity
and small terminal baseline tasks. Connected last-rung/timing settlement, broader
catalogue/image/controller cases and release qualification remain outstanding.

## 2026-10-18 latest - BranchWrite terminal CLI and L00 observations

BW21a8ff45 exposes model-written Bash through the existing granted sandbox/CLI,
not a task-specific command menu. Files are projected read-only; existing granted
file tools perform persistent changes. CPU client78/server74 and G0 51/51 pass
with no final failures/errors/skips. Real Q4 on llm-60 chose read marker, shell
hostname/pwd/id/os-release, finish through CLI/tools on llm-49. Actual observed
host r4090, Ubuntu26.04.1, UID/EUID/GID1000 and exact working directory/marker.
Source/private workspace unchanged; shell namespace retired; offline CLI reopen
passed. Three model calls/4916 outputs across five native requests; whole CLI
177.29s includes prefix/thinking/serving, not isolated decode throughput.

L00.01/02/03 PASS; L00.04 controlled wrong-host case NOT_RUN. The expected host
was not explicitly supplied, so the model reported a conditional mismatch caveat.
Bind it explicitly next, then exercise positive/mismatched binding before L01.
Do not call the complete target, Ubuntu assignment gate or original COW gate PASS.
No fresh-logit oracle/native restart ran; numerical max error NOT MEASURED.
Native integrity mismatches0; current runtime9a289063/profile2370721c retained.

Private archive8,485,557B, SHA256
a2aa066025bd3401879ea0e24c1dbe89c43875a8be769a42f63bfc07c44d5d4f;
82 master and189 nested client data files verified in two stages. Optional
payloads inventoried, not archived. After fresh private digest check, existing
pool collector retired2,856,281,853 derived bytes;28 canonical file hashes
unchanged. Housekeeping only. Earlier implementation/harness/audit-schema
mistakes retained, not model failures or accepted green runs.

All owned jobs exited, temporary SSH authorization revoked, original keys
restored byte-exact. Chat OFF/Q8 deferred/private only. See
BRANCHWRITE-TERMINAL-L00-Q4-2026-10-18.json. Original G1-G5/full VC09 unchanged.

## 2026-10-18 latest - Bound L00 four-case campaign PASS

BW be89e1b4 adds optional expected executor hostname at CLI/tool admission.
Actual Q4 on llm-60 and CLI/tools on llm-49 passed L00.01-04: host/release,
numeric identities/cwd, marker and controlled wrong-host refusal. Mismatch is
a host-side admission rejection before workflow/HTTP/native work, not a model
reasoning attempt on a wrong host. CPU client84/server80 and G0 51/51 pass
without final failures/errors/skips. Four model calls/four native requests,
980 outputs; whole CLI49.48s includes prefix, thinking and serving. No causal
speedup claim against the earlier177s different input. No logits/native restart
ran; max numerical error NOT MEASURED. Source/private workspace unchanged.

Raw private archive4,527,996B, SHA256
4f641ac96c12a27fcb1cffa0015c6a170e96aca2192b29fca3da2dba45f11723;
71 master and204 nested client files verified in two stages. Optional payloads
inventoried, not archived. After backup recheck, pool retired2,146,900,270 derived
bytes, preserving24 canonical file hashes. Housekeeping, not acceptance.
All owned jobs/tunnel retired and ephemeral authorization removed. Chat OFF/Q8
deferred/private only. See BRANCHWRITE-BOUND-L00-Q4-2026-10-18.json. Original
VC09/G1-G5 unchanged. Next: explicit raw-byte/display metadata, then L01 actual
streams/pipelines/binary delivery; later L02/L03 and broader qualification.

## 2026-10-18 - Private web viewer overflow fix

Adapted PR2978/b7a1a26 to the private COW viewer. Long MCP tool names truncate
locally; small-screen metadata wraps and navigation fits320px. A separate new
wide-fraction fixture exposed inline math overflow; inline math now gets local
horizontal scrolling. Existing display math containment and source text remain
unchanged. The COW static handler now serves the already bundled Outfit font
URLs, which previously returned404.

Final sandboxed Chromium155 matrix:100/100 PASS across320/360/412/768/1280px,
KaTeX/MathJax, five tool states, opened/closed panels, and wrappable/indivisible
inline/display formulas. HTTP/workspace regressions:35/35 PASS,0 failures/errors/
skips. Math-off source preservation, unchanged canonical branch projection and
summary clicking passed. Screenshots inspected. Earlier failures retained.
This is synthetic HTTP/browser evidence, no model execution or numerical result;
Firefox/WebKit and original VC/G qualification are unchanged. Chat remains OFF.
See WEB-VIEWER-OVERFLOW-2026-10-18.json for IDs, fingerprints and private backup.

## 2026-10-18 - JSON Unicode representation admission corrected (CPU only)

A held-out terminal report check exposed an integration restriction: ordinary
JSON-schema strings accepted literal UTF-8 but masked valid printable four-hex
Unicode escapes and surrogate pairs. The model's padded escapes were legal JSON
with different values. Those failures cannot be attributed solely to Q4 while
the standard escaped representation was unavailable.

Pinned llguidance1.9.1 already supplies json_allow_general_unicode_escapes; the
host compiler now enables it with lenient:false and coerce_one_of:false.
JSON-containing engine identity binds the compiler policy, so old parser progress
is incompatible. GBNF-only grammar bytes and engine identities remain unchanged.
No native binary, frozen runtime/profile or model was modified.

Regression-first evidence:26 focused CPU tests across byte/actual248320-token
tokenizers passed after the fix;81 adjacent grammar/HTTP/controller tests passed;
G0 passed51/51. No failures/errors/skips in those final runs. The independent
41-case actual-tokenizer representation audit changed from10 valid-encoding
rejections to41/41 expected outcomes. Actual model outputs were not rewritten:
schema acceptance does not make their incorrect values correct. Earlier audit
fixture/launcher errors remain recorded. GPU/model effectiveness followup and
original G1-G5/VC qualification remain separate. See JSON-UNICODE-ESCAPES-2026-10-18.json.

## 2026-10-18 - Verified r730 offload and diagnostic-model stop

Copied27,296,310,760bytes across65 completed artifact files directly fromllm-60
to r730:/mnt/data10tb/context-cow/llm-60/offload-20261018/spatial-artifacts.
All remote file bytes were re-read and SHA-256 matched against unchanged source
files before local removal. Local free space rose from5,477,638,144 to
32,773,820,416bytes. Active weights and current test files were excluded.
Old archived fixtures need their payloads fetched before local restoration.
See STORAGE-OFFLOAD-2026-10-18.json. Model backups already exist separately.

The component model comparison was stopped after the actual-tokenizer matcher
proved that the old JSON compiler policy rejected valid Unicode encodings.
Existing-ten root:2/10exact reports, with8Unicode field mismatches under that
policy. Expanded65.3K-token root was interrupted before any completed case;
its transport error is operator-induced, not a model verdict or an examples
effectiveness measurement. Native/server shutdown exit0, scoped credentials
retired and original SSH keys restored byte-exact. Raw client/CPU and server/
canonical-history archives verified on private box-git under
20261018-bw-robust-components-unicode-v1. Optional native payload bytes omitted
explicitly; no numerical or durable-state qualification claimed.


2026-10-19 agent/learning update: see [AGENT-LEARNING-2026-10-19.md](AGENT-LEARNING-2026-10-19.md). Original gate qualifications are unchanged.

Base Q8 C01 coding trial completed:9 public+3 heldout methods pass;2 extra precision methods fail as Q4. FP16 KV,greedy,no adapter,no MTP. See BASE-Q8-CODING-2026-10-19.md. No new gate qualification.

Q8 precision mitigation:one added domain example plus warning;16methods pass,96new precision subcases pass. No second example needed in this trajectory. See Q8-ONE-EXAMPLE-2026-10-19.md. Next unfinished Ltarget:L03.

L03 andL04 current Q8 autonomous trials PASS,both0extra examples. L04 required real permission grants,mode-aware completion and permission-preserving read-only terminal projections.118selected CPU methods pass. L05/L06notrun;L05needs bounded command-output publication. See L-SERIES-2026-10-19.md/.json.


2026-10-19 L05/L06: L05 bounded functional+reporting mitigation PASS; L06 not passed (mode-copy bug fixed; next attempt stopped at host-memory headroom). Retired about24GB optional checkpoints only after private canonical/inventory verification. Same-example retry pending. See L-SERIES-2026-10-19.md for exact scope and source refs. New command verification/admission has CPU evidence,not live-model qualification.


## Latest L06 result — 2026-10-19
The earlier pending/failure entries remain historical. L06 Q8 example2/v4 passed
the unchanged protected checker and actual workflow audit:10 model calls,
12488 output tokens,811.036s,2 added worked examples. The original0664/0644
modes stayed intact. Actual host timeout143 and empty retired namespace observed.
Model caught a false-clean ps detector through its own positive control,then used
a validated pgrep detector. Final report manually checked against actual receipts.
One bounded fixture,slow completion;no fresh-logit or cumulative gate qualification.

Client/server/cache evidence privately member-verified under
private_context_cow.evidence/20261018-vc-rerun-v1/
client/service/cache-cancel-L06-q8-example2-pass-20261019-v4.
Source result99e01d4 on private BranchWrite. Both inference processes exited0,
owned SSH key removed,chatOFF. Optional checkpoint payloads retired after verified
canonical/inventory backup;complete checkpoint bytes were not archived.

Follow-up implemented separately: immutable grammar definitions,durable ID binding,
opt-in authenticated HTTP admission,routing to retained engines,and automatic CLI
registration/whole-thinking-ladder mapping. Client/source checks103/103 CPU/HTTP/CLI
passed;scripted CPU integration,not autonomous GPU proof.
BranchWrite:feat/durable-grammar-client-20261019.
COW:feat/immutable-grammar-admission-20261019.
Next live target:cross-host Q8 autonomous coding through dynamic registration and
command-evidence completion without oracle target-file hashes.


2026-10-19 SC01:bounded autonomous cross-host Q8 dynamic-grammar CLI PASS;7calls,1171tokens,135.441s;8visible tests+64generated heldout cases passed,no target-source hash in completion policy. G0 rerun51/51. Native decode counter section51.7TPS,not end-to-end throughput. Prefix16003 and tip21077 payload SHA256/lengths verified;working NVMe checkpoints retained for next reuse/fork/restart. No fresh-logit oracle or cumulative certification. See campaigns/SC01-2026-10-19/result. Private BranchWrite source7952bfd.


2026-10-19 SC02 recovery: absent native checkpoint exposed grammar-controller reconstruction rejection before inference. Added explicit validated source grammar engine to reconstruction and retained it independently of next-request grammar. 87 CPU/parser/coordinator/HTTP regressions and G0 51/51 pass. No Q8 inference validation of this change yet; no cumulative gate qualification. Evidence: campaigns/SC02-2026-10-19/grammar-rebuild-cpu.


2026-10-19 SC02 Q8 recovery/coding PASS (bounded): old canonical SC01 source retained, derived checkpoint absent; validated source grammar and explicitly recomputed21077tokens. Autonomous optional Unicode casefold change passed13visible methods and64generated cases/default+casefold,8modelcalls/1064tokens/162.294s. Parent unchanged, new27918-token checkpoint payload848216624bytes SHA verified. Native decode section44.801TPS; no numerical oracle. Actual new-process strict restore now separate/in progress. See campaigns/SC02-2026-10-19/result-v2.


2026-10-19 SC02 strict restart PASS (bounded): new native process restored22019/27918token checkpoints with0forwardtokens and exact saved-value logit readback; controller and grammar progress restored. Native exit0;95.094s including76.385s startup. No fresh-forward numerical comparison or subsequent autonomous coding request in this test.


2026-10-19 SC03 disk-restored autonomous coding PASS (bounded): newprocess loaded27918tokenSC02 state with0prefixforwardwork; firstsuffixstarts27918. Autonomous min_count feature passed21visible methods plus64generatedcases/fouroptioncombinations. Nativeforward8464=7005prefill+1459generated;final36382. Parentunchanged. WholeCLI191.937s;native decode section47.534TPS. No fresh-logit oracle or cumulativeG1-G5 claim. See campaigns/SC03-2026-10-19.


2026-10-19 SC04 public coding launcher PASS (bounded): CLI forked/restored36382tokenSC03context withoutprefixcompute; actualnewfilecreation andloaderedit in a different project passed16visible tests and64seededcases. 10calls/1449tokens/255.651s wholeCLI;native decode section45.198TPS. Public resumeoffline identical,ledgerunchanged,parentunchanged,nativeclosed,keyrevoked. No numericaloracle. See campaigns/SC04-2026-10-19.


2026-10-19 SC05 installed-client Q8 PASS(bounded):27loadedmodule hashes matchedprivatewheel,no checkoutonclientimportpath.21visiblemethods+64seededunique/duplicatecasespassed.44857prefixrestoredwith0forwardwork;final50562.7calls/730tokens/187.728s wholeCLI;native timed40.831TPS. Parentunchanged/offlineresumeidentical. Diskpool48GiB fornextmultitreework;no new numericaloracle. See campaigns/SC05-2026-10-19.


2026-10-19 SC06 two installeddev1 codingclients PASS(bounded):Ledger/EnvLite each26methods+64generatedcases;differentstoredprefixes36382/50562,parentsunchanged.18HTTPgenerations inclA2048tokenchunkresume;BsourceactivatedbetweenAsegments. Nativeforward16830matchesonlynewtokens,aggregate native timed47.074TPS. MaxGPUactive1,queued1,no requests/publications/preloadsfailed. Offlinepublicresumesidentical. No numericaloracle/fullgateclaim. See campaigns/SC06-2026-10-19.

SC07 real-repository workflow FAILED on host-memory-headroom admission after14modelcalls/5179tokens. Model-authored two-line parser patch independently passes16methods+64cases. Sandbox host-ownership/configuration parsing conflict separately reproduced and corrected in BranchWrite7ef483a (dev2);134CPU/HTTP/terminal methods pass. No complete dev2 GPU workflow yet. Raw failed client/service archives verified privately. Do not label SC07 an autonomous pass or numerical gate. RAM96GiB was oversized for this124GiB host with loaded Q8; next trial uses an explicit smaller pool, retaining memory guard and saved histories.

SC08 bounded installed-dev2 Q8 autonomous parser-defect replay PASS:18modelcalls/7993outputtokens/1171.895s;16independentmethods+64cases pass, protected inputs/original unchanged, actual public resume offline identical with unchanged ledger. RAM12GiB:16clean evictions, no job/publication failures; disk42evictions. Native timed decode51.368TPS is not whole-agent throughput. Initial16442token prefix payload548509408bytes verified:547516128native bytes plus993280frontier bytes (248320finitefloat32logits). No fresh numerical oracle/G1-G5 qualification. Both raw archives verified privately. Original SC07 remains FAIL.

SC09v1 failed before model work: the client chose completed-turn append for an idle context-only prefix. Nativeforward0, no GPU request admitted, original inputs/Git admin unchanged; owned server/key closed cleanly. Corrected dev4 explicitly declares --from-prefix and uses existing ask; --from-branch retains append-user. The old no-guessed-boundary test remains unchanged and158component checks pass. Source4239de7 is private; corrected Q8 test pending. Backend/profile unchanged and SC08PASS retained.

SC09v2 dev4 Q8 early native reuse PASS: restored16442consumed tokens,0prefixforwardwork; firstnewfeedposition16442/count1383. Existing prepared-prefix ask API selected explicitly, backend/profile unchanged. Autonomous inline-task coding remains RUNNING; no completion or fresh numerical-oracle claim.

2026-10-19 persisted text-operation status: bounded CPU Store/HTTP integration PASS. Five new methods, 38 HTTP/text regressions, G0 51/51 passed without skips. Lookup after coordinator reconstruction reads original canonical publication and retained checkpoint metadata, including after optional payload eviction; no forward work. Not a process-crash/GPU or cumulative gate qualification. See campaigns/PERSISTED-TEXT-STATUS-20261019.

2026-10-19 real Q8 restart/output recovery PASS(bounded): installed BranchWrite dev21 on llm-49 reconciled original lost-ack operation after actual HTTP/native process replacement on llm-60. Exact16 tokens/text/snapshot/thinking and durable receipt, workflow ledger unchanged. Replacement native trace byte-identical:0commands/forward/prefill/decode/load work. This recovers committed output, not new-generation numerical state. Setup failures/legacy limit retained. Private BranchWrite3d49606 has full compact evidence; source-bound execution profile aeb19be324aa1e2e4f19a61776b890c6c36bc225095582343dd0885e6d670bfb. Owned processes exit0, key retired, chatOFF.

2026-10-19 persisted root status PASS(bounded CPU):3 new root methods,41 server regressions and G0 51/51 pass. Modern root status validates original intent, canonical root/controller, root presentation and durable checkpoint receipt metadata. Works after reconstruction, later branch append and payload eviction without native work. Legacy/unqualified root schemas remain unsupported. See campaigns/PERSISTED-ROOT-STATUS-20261019.

2026-10-19 Q8 restart found a typed-text root replay defect: committed root status succeeded, original POST failed exact history comparison. Legacy tuple fixture did not reproduce; canonical-span CPU fixture did. One-line expected-input construction fix preserves exact span identity;43 related CPU checks and G0 51/51 pass. Real Q8 rerun pending; failed client operation retained, no silent replay/recomputation. See campaigns/TYPED-TEXT-ROOT-REPLAY-20261019.

2026-10-19 fixed typed-text root recovery real-Q8 PASS(bounded): installed BranchWrite dev23 on llm-49 lost root acknowledgment, restarted HTTP/native on llm-60, explicitly reconciled original ID with0native commands and unchanged ledger. Loaded15780consumed-prefix tokens/530181256native bytes with0prefix forward work. Autonomous repair then passed visible tests plus1004independent integer cases;475generated tokens,53.974native timedTPS,53.090s whole codingCLI. Parentreview accepted one-line addition fix. Two prior harness/backend failures retained. No fresh logit oracle/fullgateclaim. Source-bound new profile, no migrated old checkpoint. Private BranchWrite1c51109 retains compact raw evidence. Owned processes exit0/key retired/chatOFF.

2026-10-19 normal-source-pin admission PASS(bounded CPU):10new checks,56serving/source regressions and G0 51/51. Declared Python source closure now verified at normal HTTP/native startup, before model load; negative HTTP entrypoint test rejects before Store creation. Legacy absence reportsnot_declared, notverified. No hot-token-path checking added. Latest source change not GPU-qualified; previous real Q8 pair remains2a083b85/c5fdb87. See campaigns/RUNTIME-SOURCE-IDENTITY-20261019.


2026-10-19 ? separate branch feat/canonical-history-counts-20261019 adds read-only
root_input_cells/tip_input_cells to authenticated workspace history. Derived from
the same canonical path already used by projection. One cell is one text token
or image embedding row, not a RAM/GPU residency or work claim. Three new tests,
54 workspace/HTTP/vision checks and G0 51/51 pass. No new real-GPU/logit oracle;
cumulative G1-G5 remains unqualified. Pinned deployed source6647ae46 untouched.
Evidence: runs/canonical-history-counts-20261019/RESULT.json.


## 2026-10-20: BranchWrite conversation integration, bounded CPU result

The separate work/bw-conversation-integration-20261020 candidate combines the
existing authenticated connection-info startup with durable grammar-state bounds,
128-byte branch/operation IDs, explicit request cancellation and canonical history
input counts. The actual COW Store/coordinator/HTTP plus BranchWrite subprocess
suite passed 295/295 checks, with zero failures/errors/skips in 86.971 seconds.
G0 passed 51/51 after this integration. These are CPU fixture and client evidence;
no new native GPU/numerical qualification is claimed. The earlier combined run
failed four catalog cases because the input-count change was missing; that red
evidence remains in BranchWrite validation/standalone-followup-20261020.
Evidence: evidence/runs/bw-conversation-integration-20261020/.


2026-10-20 canonical-prefix comparison CPU PASS:132methods andG0 51/51,0skips. Replaced receipt-cursor prefix reconstruction with exact canonical-byte ancestry comparison; unchanged constructor validation/hash equations. Seeded mixed-history and delimiter counterexamples pass. Prior cache-count test now owns its cache after order-dependent failure; assertions unchanged. Not GPU qualified or deployed. See runs/PREFIX-COMPARISON-20261020.


2026-10-20 consumed-boundary pause model-layer CPU PASS:173executed methods,0failures/errors/skips;G0 51/51.9new cases preserve consumed frontier,greedy/GBNF andnonzeroMinPRNG across pause/resume. Normal partial snapshot semantics;no durable-cancel shortcut. No HTTP/client wiring or GPU pause qualification yet. Legacyfastgreedypath unchanged. See runs/CONSUMED-PAUSE-20261020 including first-thought steering requirement.


2026-10-20 consumed pause coordinator/HTTP CPU PASS:205focusedCOW,18HTTP,18decoder/recovery,363combinedclient/server,andG0 51/51,0skips. Authenticated stream control usesoriginalID/transientEvent;normalpartialpublication only. Unsupportedroot/legacyrequestrejects. Coordinatorpause1+resume7andlostackreplay preserveRNG/controller withno extraforwardwork. Clientwatcher/GPU pause notyetimplemented/qualified. See runs/CONSUMED-PAUSE-20261020/HTTP-HANDOFF.md.


## Linux LAN preview, 2026-10-20

Source-built CUDA server on llm-60 and fresh GitHub BW installation in the llm-49 Ubuntu VM passed a website and a follow-up across Python/native process restart. G0 passed 51/51. No new numerical oracle, zero-prefix-work trace or cumulative qualification was performed. See docs/CONTEXT-COW-SERVER.md and validation/linux-lan-install-20261020. Strata head was not updated.


## 2026-10-21 Qwen3.5-9B isolated adapter bring-up

Q8 on llm-49: bounded native text restart PASS at 128/4/8, 1024/64/16 and
8192/512/16 (prefix/suffix/output limit per branch). 178 complete logit-vector
comparisons matched independent uncached matching-schedule forwards exactly.
All nine strict restores reported zero native forward work. Parent saved bytes
remained unchanged. Medium/8K also explicitly compared canonical controller
records across restart. New backend uses pinned llama.cpp hybrid-memory
serialization plus an owned next-logit frontier. It copies whole checkpoints;
no physical sharing/G3 claim. The same canonical Store/BranchingModel is used.

G0 rerun 51/51; new CPU admission/lease checks 7/7; existing setup/model/launcher
regressions 26/26. Earlier allocation failures and probe API-field mistakes are
retained in the engineering evidence; allocation cause is not established.
The final lease-handle identity and request/server wiring are newer than the
first numerical runs and still need end-to-end qualification.

Normal setup/server dispatch is implemented but its live startup/HTTP/BranchWrite
qualification remains outstanding. Vision explicitly rejected. No BF16, AMD,
non-greedy sampler qualification or cumulative G1-G5 pass is claimed.
Evidence: evidence/qwen35-9b-20261021/summary.json. Raw data remains on llm-49
under /home/dflanag3/spatial-artifacts/cow-qwen35-9b-20261021/.


### Native selector follow-up (CPU-only evidence so far)
An isolated native-selection worktree reuses grammar_select.h and min_p_select.h
through the Qwen bridge, avoiding Python reference selection in the hot path.
Eight CPU choices on a recorded real-GPU frontier matched independent reference
arithmetic; empty support was rejected. Mean native greedy selection was 0.216 ms
versus 66.98 ms for Python reference selection in this diagnostic. This is not
GPU throughput or end-to-end speed evidence. Seven CPU boundary tests and G0
51/51 passed. Real-GPU/native-lease regression and integration remain unexecuted
for this extension. The running VM baseline uses the previous committed adapter.


2026-10-21 ? Qwen35 native CPU selector GPU validation: tiny 128/4/8, medium 1024/64/16 and target 8192/512/16 all passed. 178 complete 248320-value frontier comparisons were byte-identical; nine strict restores reported zero prefix forward work. Native greedy and greedy sampler calls also matched reference tokens. See qwen35-9b-20261021/native-selection-gpu/summary.json. This qualifies the bounded greedy matching-batch test only, not G1-G5 or physical sharing. The first separate-VM greedy website trial failed to close a lines array and repeated HTML; it was cancelled and retained as private unapproved failure-class evidence. Min-P mitigation is being tested separately.


2026-10-21 ? Real separate-VM BranchWrite text workflow passed with Qwen35 Q8 FP16: greedy website creation (45.0 s), desktop/mobile interaction and clean-page audits, observed server process restart, then forked follow-up (65.0 s) preserving the parent. First restarted request restored the 21,492-token saved history, imported 758,450,730 native bytes and evaluated exactly 2,253 new history/output tokens, with zero prefix work. See qwen35-9b-20261021/cli-website/summary.json. Native generation throughput was 69.69 TPS initial and 58.29 TPS follow-up; these exclude tool/state/publication time. CLI receipt replay also worked; changed-policy retry is not yet exercised. PDF/CAD/vision remain outstanding.


## 2026-10-21 ? Qwen35 mixed image/text restart

Executed native matching-schedule campaign passed at 128/4/8, 1024/64/16 and 8192/512/16 text-prefix/suffix/output limits, each with 48 actual CUDA-encoded image rows. 178 full-logit comparisons were byte-identical (max error 0); nine strict new-process restores evaluated zero saved-prefix tokens. Canonical controllers and parent/sibling checkpoint bytes matched. Transposed image-grid restoration was rejected and its lease poisoned. Derived state format v2 preserves distinct logical-cell and rotary cursors plus native input/position proofs; canonical history remains unchanged. Whole-state copy is used; no G3 physical-sharing or cumulative G1?G5 qualification. Normal image HTTP/CLI workflows remain to test. The initial probe quota-argument failure is retained separately. See runs/qwen35-mixed-restart-20261021.json.


## 2026-10-21 ? Plain greedy HTTP image dispatch

Actual separate-VM image upload and prefill succeeded, but the first plain greedy answer exposed an undefined paused variable in the Qwen run_greedy_request dispatch. The client retained the interrupted stream as indeterminate. Added two CPU regression cases before fixing dispatch, including preserving mixed-image artifacts/re-encoding arguments and cancellation before native work. The focused Qwen suite passed 13, image/text CPU flow passed 14 and G0 passed 51. A new-profile real GPU tiny mixed restart campaign passed 38 exact comparisons and three zero-prefix restores. A distinct HTTP image trial then correctly described the actual red square on the left and blue circle on the right. Original operation/journal retained. PDF/CAD CLI workflows remain in progress. See runs/qwen35-greedy-image-dispatch-20261021.json.


### Qwen 9B dense preview: client/domain audit, 2026-10-21

The requested feat/qwen35-9b-backend worktree now contains the mixed-input and plain-greedy dispatch changes. Current G0 rerun: 51/51; Qwen adapter units: 13/13; normal vision launcher units: 5/5. These are not cumulative G1-G5 passes.

Separate-VM unchanged image-answer retry recovered the original pending journal, matched 183 tokens/text, preserved the branch, and left the idle server completed-work counter at 86 before/after the independent control. Its local receipt reopened without network. A harness dictionary-access error after the first recovery was retained; the completed original receipt was audited without resending.

PDF domain trials remain NOT VERIFIED. One greedy two-page artifact retained 43 out-of-page text characters on page 1 and 139 on page 2 at independent audit. Min-P also exhibited syntax-repair and wrapping failures. The CAD model baseline repeatedly guessed nonexistent build123d export APIs and did not export an accepted STEP; the same installation independently passed a reference build/geometry/render preflight. These are observed task failures, not proof of a pretraining distribution or a backend numerical defect. No operator source repairs or model training occurred. Raw baseline/candidate evidence stays private.


## Qwen interactive CLI restart audit, 2026-10-21

Real CLI website follow-up passed desktop/mobile browser checks after server restart.
Independent canonical-token/work-counter audit: saved prefix 24,340 tokens,
new work 2,333 tokens, saved-prefix forward work zero. See
`qwen35-9b-20261021/interactive-restart/`. PDF/CAD model baselines remain failed;
interactive fork/retry remains outstanding. No cumulative gate qualification.


## Interactive CLI branch flow completed, 2026-10-21

The dev72 separate-VM CLI completed website creation, server restart follow-up,
client restart/history recovery, explore into separate files, selection of a saved
turn and editing an earlier request. Independent browser checks passed for both
the green original and yellow alternative. The repeated edit produced the same
final HTML SHA-256; the alternative stayed unchanged. CLI exit code was zero.
Details: `qwen35-9b-20261021/interactive-restart/branch-flow-summary.json`.
This supersedes the earlier outstanding status for this bounded CLI branch flow.
CLI edit creates a new workflow and is distinct from exact COW receipt retry.

A separate BranchWrite startup guard fixes false empty-history notices before the
ledger opens: 48 focused and six configured outcome regressions passed. Twelve
browser-policy fixture tests remain unqualified in this environment; their missing
fixture errors are retained. The frozen GPU run used dev72 without this guard.

CAD baseline still has no accepted artifact. A separate assisted greedy trial adds
one verified, unrelated export-function example with unchanged requirements. It
advanced to candidate execution but still hit placement API errors; reaching the
inspect_cad tool does not prove export, numerical geometry or rendered-view success.
No operator modified its candidate source. PDF/CAD competence remains incomplete.

## 2026-10-21 ? English Research model restart

The user-provided research-model.gguf was loaded unchanged through the existing pinned Qwen35 adapter with its own model identity and 127,991-entry tokenizer. Tiny 128/4/8, medium 1024/64/16 and 8192/512/16 text campaigns passed 178 exact full-logit comparisons, nine process-separated strict restores with zero saved-prefix work, canonical controller equality and checkpoint byte integrity. These are matching-native-schedule greedy results, not task-quality or vision qualification and not cumulative G1?G5. Qwen Q8 versus research BF16 is a whole-configuration comparison. See runs/english-research-restart-20261021.json.


## 2026-10-21 ? Separate-client website comparison

The unchanged BranchWrite dev67 CLI in the owned VM completed the same website task against the research BF16 model. Independent Chromium desktop/mobile checks passed: real button action, named dogs, blue heading, no horizontal overflow, no external requests and no tool metadata contamination. Zero operator candidate edits. Qwen Q8: 45.00 s whole CLI, 5 generation requests plus one context request, 1057 generated tokens at 69.69 generation TPS. Research BF16: 105.01 s whole CLI, 11 generation requests plus one context request, 1543 generated tokens at 48.57 generation TPS. The research model chose more individual checks. Both independently generated the same HTML bytes; recorded create_text_file action bytes match each separate workspace artifact. This establishes one practical task, not broad model equivalence. PDF, CAD and research-model vision remain untested. See runs/english-research-website-20261021.json.


## Owner-approved main integration, 2026-10-21

Qwen dense/mixed adapter and research execution evidence integrated on main.
Focused checks passed: G0 51, adapter 13, launcher 23, BranchWrite 120.
Research mixed-image smoke: 38 exact comparisons, three strict zero-work restores;
real encoder and separate authenticated HTTP client ingestion/generation passed.
The copied producer config correctly rejected a wrong-model pin; a separately
pinned research config passed. No compatibility guard was weakened.
Owner clarified the aim is running the models, not forcing CAD/PDF competence.
Those bounded failed tasks remain model capability findings, not invented passes.
Full gate certification and broader original BF16/AMD/Flash campaigns remain separate.


## Original BF16 and bounded Flash runtime follow-up, 2026-10-21

Original Qwen3.5-9B BF16 with FP16 KV passed tiny, 1K and 8K mixed-input
fixtures: 178 exact full-logit comparisons, nine process-separated strict restores
and zero saved-prefix forward work. Larger fixtures generated 16 tokens per branch.
This is separate from the rematched research model.

Flash Q8 native request regression on current main Python source passed 32 exact
comparisons, parent-byte audit, prefix reuse, request cancellation and clean native
shutdown. This probe qualifies the native request primitive, not full canonical
publication or a complete serving regression. Eleven existing model hash receipts
were verified/reused; weights were not rehashed in this process.

AMD remains unqualified. llm-79 has an idle RX 7900 XTX and HIP tools, but its
existing llama.cpp build is at another revision and cannot substitute for our pin.
No additional PDF/CAD model capability retries were run.

# 2026-10-22: explicit GPU selection through configured HTTP serving

The launcher now reads pinned worker topology, locks each physical GPU and routes
independent dense workers through per-model native device selection. Legacy GPU-0
profiles retain their load path. Grouped dense checkpoint capture is rejected.
87 focused controls and 51 G0 tests passed with no failures/errors/skips. Both
text/mixed CUDA adapters and their fresh oracles built against the existing pin.
Single RTX 4090/Qwen3.5-9B Q8_0 smoke: six exact full-logit comparisons, four strict
restores with zero prefix-forward work, native invalid-device rejection, and clean
authenticated HTTP startup/shutdown. Mixed smoke used text spans. This is not
multi-GPU/A100/Wen qualification or cumulative G1-G5 certification. See
`validation/gpu-selection-20261022/results.json` at the repository root.

## 2026-10-22: Wen single- and two-GPU runtime checks

Wen BF16 loaded on Blackwell and A100 GPU 4. Independent A100 workers on GPUs
3 and 4 passed a bounded cross-device restore/oracle and concurrent HTTP run.
Eight full-logit comparisons were exact; eight restores performed zero saved
prefix work. Native/Python tokenizer comparisons passed 16/16. A100 shared RAM
and disk budgets were 100 GiB each. BranchWrite committed bounded chat output.
SIGTERM cleanup left no ephemeral session directories. Final focused controls
passed 88/88; G0 previously passed 51/51. See the repository-root validation/
gpu-selection-20261022/wen-runtime.json and its explicit fixture limits. This
does not certify long-context performance, split-model checkpoints or G1-G5.


## 2026-10-22: explicit dense reference precision

The pinned CUDA adapter has opt-in FP32 products and a separate FP32 attention/KV
reference profile. The recipe bypasses BF16 operand downcasts and explicit TF32
MMF instructions. Both dense variants compile. Thirty-four focused controls,
twelve launcher/vision/import controls and G0 (51 tests) pass. Six reference
restore/fresh-oracle comparisons are exact with zero prefix-forward work. Six
full default logit vectors match the original build bit-for-bit. The configured
HTTP run adds two exact native comparisons and two concurrent generations;
SIGTERM leaves zero ephemeral sessions. Cross-runtime error remains nonzero:
worst 0.0000357628 across eleven fixed prefixes through 64 tokens, with all top-1
IDs matching; six other text/code probes also match top-1. See the repository-root
validation/wen-precision-20261022/ receipts. No training, LoRA-effect, long-context,
other-device or G1-G5 qualification follows from these checks.

## 2026-10-22: cross-runtime residual trace

The completed report is docs/WEN-CROSS-RUNTIME-NUMERICS.md. Embeddings match
exactly. Isolated normalization replay reproduces a one-F32-step mean change
with batch shape. A diagnostic shared native RMS forward makes the first norm
exact without eliminating final error. The recurrent output projection replay is
exact in native head order and differs after equivalent grouped reordering. A
separate pre-projection residual remains untraced. The shared forward rejects
gradient-enabled calls and has no qualified backward. Source/binary hashes and
layer measurements are in validation/wen-precision-20261022/layer-trace.json.
Historical status content above this addition is preserved byte-for-byte.

A subsequent focused inspection identifies SiLU as the first one-token internal
recurrent-block divergence: raw convolution exact; post-SiLU max 0.000000476837.
Identical-input native and strict compiler controls isolate fast exponential and
approximate division; disabling flushing alone changes no outputs on this case.
Strict SiLU matches PyTorch exactly on 8192 values. The published F32 reference
build still uses native fast math for elementary functions; whole-model strict
arithmetic and independent downstream recurrence/gated-norm contributions remain
unqualified. See activation-trace.json and the expanded cross-runtime report.


## Wen strict arithmetic and one-step adapter transfer, 2026-10-22

Matched strict CUDA remeasurement: 143 compile commands differ only in intended math flags. Worst fixed-prefix error rises from 0.0000357628 to 0.0000677109; six-prompt worst falls from 0.0000200272 to 0.0000162125. All 17 top-token choices agree. Strict native text/mixed restore: six exact comparisons, zero prefix work.

A separate 1024-token prompt plus 128 greedy decode tokens measures one real rank-8 final-MLP down-projection LoRA update (AdamW learning rate 0.0001). PyTorch logit-update RMS is 0.0003538483. Native update-transfer error RMS is 0.00000126772 (regular) and 0.00000123421 (strict), or 0.3583% and 0.3488% of the update RMS. All 128 independently generated tokens agree before and after; the update does not change this fixture's greedy sequence. Adapter readback and zero-adapter controls are exact, and both native builds restore the adapted 1024-token prefix with zero work and exact logits after 1, 2 and 128 single-token suffixes. Each native build/control is isolated in a fresh process; initial same-process strict results are superseded. See docs/WEN-CROSS-RUNTIME-NUMERICS.md and validation/wen-precision-20261022/lora-1k128.json. No adapter promotion or BW training gain is asserted.


## Initial BW mixed self-OPD pilots, 2026-10-22

Two real unadapted Wen/BW CLI code-repair/test/finish workflows pass host verification. A separate compact action curriculum passes 15/19 before training. Two four-update rank-8 final-MLP gate/up/down pilots accumulate nine microbatch-one examples per update on one A100; exported candidates are evaluated by native mixed COW on a separate Blackwell host. Both retain 15/19 and repair none of the four writing failures. Neither candidate is promoted. The first pilot exposes misleading teacher execution wording; the revised teacher demonstrates both 37-word write actions and the trainer now gates on those repairs. Student prompts remain identical. Six exported adapter tensors read back exactly equal to PEFT. Original model remains immutable, serving is shut down, and training/inference GPU allocations are released. See docs/WEN-TRAINING.md and validation/wen-precision-20261022/bw-self-opd-pilot.json. This is a private operational prototype, not an integrated production learning service or a general LoRA gain claim.

## 2026-10-23: stack capabilities and recoverable inventory

At `e46921f`, the classified Linux CPU campaign passes 2,039 tests with zero
failures/errors/skips/expected failures; G0 passes 51. BW at `8b821b0` passes 63
focused connection/HTTP/CLI/receipt/retry tests. Historical failed campaigns are
retained; native prerequisites are selected before import, not counted as passes.

Wen 1.1/A100 and Qwen Flash Q4/Blackwell each pass a complete BW repair/test/finish
workflow with the optional features disabled and enabled. The Wen client runs on
a separate LAN host. Completed-workflow replay leaves branch heads unchanged.
Native servers exit cleanly with zero ephemeral session directories. Wen's
ten-location inventory recovers exactly through ten HTTP pages, including exact
duplicate delivery. CPU adversarial checks cover notification overrun, frozen
pages, atomic recovery and avoiding unchanged disk rescans. This qualifies the
bounded A/B increment only; peer transfer, prefill/decode roles, fastokens and
cumulative G1-G5 certification remain separate. See `STACK-UNIFICATION-20261023.json`.
