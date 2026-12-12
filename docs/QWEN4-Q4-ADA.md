# Qwen4 UD-Q4_K_XL on RTX 4090

This worker loads the 40-block packed GGUF, its native Q6_K output head,
the separate BF16 Engram table and the universal Loop adapter. PCC runs
the serial forward/commit loop inside the worker. The model loader,
prefill, CUDA kernels, streamed INT8 KV and speculative verification come
from the pinned Strata source. The worker links them into one executable.
Generation is qualified here. Persistent restore is a later qualification.
[Strata kernel source and MIT license](https://github.com/Niko1221/Strata/tree/209be8e612f987e3f1ccb76f74e2dd16368106eb)

## Build and run

On Linux with Git, CMake 3.24+, Ninja, GNU patch and the CUDA toolkit, run
the following from the PCC checkout. The build selects SM 89. Set
`PCC_STRATA_CHECKOUT` to an existing checkout of the pinned revision for an
offline build. The tested toolkit was CUDA 13.4.

```sh
tools/build_qwen4_q4.sh build-qwen4-q4
python3 tools/qwen4_q4_worker.py --worker build-qwen4-q4/pcc-qwen4-q4 --bundle "$BUNDLE"
```

The bundle contains `model/trunk40.gguf`, `model/pack/`, `model/profile.bin`,
`engram/BF16.gguf`, and `adapter/Qwen4-35B-A3B-Loop.safetensors`. The tested
head is 417,177,600 bytes with SHA-256
`3aca187e11ae144e062f7de1a8873b18e18b39c28a31427256e4f8aeafaccdb1`.
Speculative decoding also uses `model/mtp-rt/`.

The default is `--capacity 400000 --loop-repeats 1 --mtp-depth 0`. One repeat
means two total passes. The worker keeps 20,480 KV cells per QSA layer on the
GPU and allocates 5.51 GiB of pinned system RAM for KV at this capacity.
The Engram table is memory-mapped. The chat caller renders low reasoning
effort with the model tokenizer before sending token IDs.

After `READY`, send `GEN 96 temperature=0 ckpt=0 <prompt token IDs>` on stdin.
Each `T` line contains one generated token. `DONE` reports prefill and decode
milliseconds, generated tokens and offered/accepted drafts. Send `QUIT` to exit.

## Reproduce the deterministic comparison

The reference target builds the same pinned engine with its original decode
loop. Supply the official Qwen4 tokenizer directory containing `tiktoken.model`,
`tokenizer_config.json`, and `encoding_qwen4.py`. The test runs both
executables sequentially, with a cold prompt cache, and checks token IDs.

```sh
cmake --build build-qwen4-q4 --target strata
python3 tools/test_qwen4_q4_decode.py \
  --worker build-qwen4-q4/pcc-qwen4-q4 --reference build-qwen4-q4/strata \
  --bundle "$BUNDLE" --tokenizer "$TOKENIZER"
```

All 384 generated IDs matched across three short prompts and one 24,576-token
prompt. With deterministic routing enabled, short-prompt medians were 102.6
tok/s for PCC and 101.8 tok/s for the same-revision reference.

## Decode throughput

One RTX 4090 with 24 GiB VRAM ran both executables. Low-thinking prompts used
greedy decoding with a 96-token output budget. Reported decode speed counts
the 95 intervals between streamed tokens, after the first token. Short results
are medians over three coding prompts after a warm-up. Each long result is a
single fresh prefill. The reference for speed is the standalone 0.1.75.1
binary used with this weight bundle. The native build used CUDA 13.4.

| Total Loop passes | MTP off | MTP depth 1 | MTP depth 2 |
| ---: | ---: | ---: | ---: |
| 1 | 190.1 tok/s | 267.2 tok/s | 286.3 tok/s |
| 2 | 113.0 tok/s | 175.3 tok/s | 180.0 tok/s |
| 3 | 84.3 tok/s | 127.4 tok/s | 142.6 tok/s |

MTP uses the linked speculative decoder. Its greedy token sequences differed
from the serial outputs on these fixtures. The default profile uses MTP off.
Automatic expert routing can also produce different tokens between runs with
the packaged release and the source build. Use the deterministic test above
for token parity.

| Prompt tokens | Capacity | PCC decode | Standalone decode | PCC time to first token |
| ---: | ---: | ---: | ---: | ---: |
| 51–53 | 4,096 | 113.0 tok/s | 113.4 tok/s | 0.27 s |
| 24,576 | 400,000 | 102.7 tok/s | 101.7 tok/s | 3.61 s |
| 399,872 | 400,000 | 81.2 tok/s | 81.9 tok/s | 66.45 s |

These comparisons used two total Loop passes and MTP off. At 24,576 and
399,872 prompt tokens PCC read 166.3 MiB and 403.9 MiB from host KV during
generation. Both runs produced 96 tokens and reported 23,508 MiB GPU memory
in use after the request.

## Saved project tips on a single Q4 worker

Build the native worker with `tools/build_qwen4_q4.sh`. Apply `native/qwen4_q4/terminal-tip.patch` to the matching terminal's `serve/server.py` and install `tip_cache.py` and `worker_meter.py` from the same revision alongside it. Configure a private checkpoint directory on the model volume and a byte ceiling using `PCC_CHECKPOINT_DIRECTORY` and `PCC_CHECKPOINT_BUDGET_BYTES`. For a 100 GiB pool the value is `107374182400`. The existing engine option `--session-min-free-mib` sets the filesystem free-space floor. `--conversation-cache-mib` and `--conversation-cache-min-free-mib` independently set the parked RAM cache and its free-memory floor.

The gateway supplies trusted, account-scoped keys. A successful seed saves the active slot. A matching side question uses the active slot, restores a compatible file, or processes the supplied history. The journal records the operation under the worker request ID. An optional positive `PCC_CHECKPOINT_MAX_IDLE_SECONDS` makes an inactive disk copy expire. The default is capacity-based LRU eviction. Both policies preserve the transcript on the client. Leave the public slot-management HTTP endpoint disabled when only the internal tip integration uses checkpoints.

A saved tip can first reach a GPU through a side question from another processor. With no local slot file, the Q4 terminal marks the messages through the saved parent as a shared prefix. The normal template and tokenizer determine the matching token boundary. The engine can keep a checkpoint there while it answers different questions. This uses the existing `pin` operation with the default six prompt checkpoints. An existing local slot or an explicitly supplied prefix takes precedence.

In a 96 GB Blackwell rehearsal, the first side question from a one-pass CPU tip evaluated the full 5,542-token log on the two-pass GPU. Earlier, the second question used just 4,553 leading tokens and evaluated the entire log again. With the parent boundary pinned, the second question used 11,173 resident tokens and evaluated 859 new input tokens, covering the whole log from resident state. The CPU and GPU kept their separate numerical profiles. A later restart of the GPU with no local slot file replayed the log successfully. The worker's signed reuse and evaluation counters measure how much input was processed on each turn.

A 24 GB RTX 4090 repeated the CPU-origin experiment. The second GPU question used 11,189 resident tokens and evaluated 859 new tokens, with zero tokens of the saved log reread. In the opposite direction, the GPU declined to save to disk when the host was below its 8 GiB free-memory floor. The saved conversation still opened on the CPU. Its second question evaluated 38 new tokens and reused the entire log.

## Experimental checkpoint sharing

See the [two-pass CPU and GPU handoff lab](../native/qwen4_q4/checkpoint_sharing/README.md) for build instructions, synthetic benchmarks and measured compatibility. The lab runs separately from the serving path.
