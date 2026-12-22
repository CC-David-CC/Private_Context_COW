# Resuming a 50,000-token prompt in PCC

**A resident 50K prefix produced its first token in 196 ms.** Reopening a checkpoint took 770 ms to first token with the model already loaded. Reading the entire prompt into a new PCC store took 6.38 seconds. The largest improvement was the wait before writing. Once writing began, all three paths delivered about 158 tokens/s on the same Python question.

One RTX PRO 6000 Blackwell. [Exact with extended lookup](LONG.md), INT8 draft, 400,000 positions allocated, greedy generation. Each timed request produced 192 tokens.

| Added tokens | Start | First token, s | Decode tokens/s | Last token, s | Request complete, s | Effective tokens/s |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Fresh prefix | 6.375 | 158.15 | 7.576 | 7.770 | 24.71 |
| 0 | Resident snapshot | 0.196 | 157.69 | 1.398 | 1.607 | 119.47 |
| 0 | Checkpoint file | 0.770 | 158.08 | 1.971 | 2.174 | 88.30 |
| 26 | Fresh prefix | 6.414 | 155.74 | 7.635 | 7.830 | 24.52 |
| 26 | Resident snapshot | 0.217 | 155.68 | 1.439 | 1.648 | 116.48 |
| 26 | Checkpoint file | 0.815 | 155.67 | 2.036 | 2.243 | 85.60 |

All 18 requests matched the uncached output tokens and final scores for their respective input boundaries. Across the 12 resumes, the work counters recorded **zero** reprocessed prefix tokens. The 50K resident trials took 182–199 ms to begin writing. The file trials took 768–795 ms. With 26 new input tokens, the resident trials took 217–218 ms. The draft used 105 generation windows for the full snapshot and 107 for the split case.

The 50K checkpoint payload including the frontier occupied 335.99 MiB. Its single measured save took 1.103 s, separate from the resume. The payload excludes the model, the manifest and the canonical history. The smallest sampled free GPU memory during the runs was 23.10 GiB.

## What was measured

The [benchmark](../qualify_pcc_resume.py) uses PCC's `BranchingModel.run_greedy_request` and the [NemoChonk adapter](../pcc_backend.py) with a loaded model. The input is a synthetic repeated color sequence followed by the panel's Python priority queue question. The first case saves the full 50,000 tokens immediately before writing. The second saves 49,974 tokens and appends the final 26-token question after restoring. Every comparison uses identical prompt boundaries within its own case. Splitting the feed can change the result, so evaluate the two cases separately.

- **Fresh prefix** includes creating a PCC root from tokens in a new store, capturing its numerical state and generating from it. This baseline measures PCC's fresh-root workflow. A bare prefill kernel takes a different amount of time.
- **Resident snapshot** restores a validated in-memory image into a new compute session. This includes PCC's checks, scheduling and state copies.
- **Checkpoint file** drops the PCC cache and opens a new branching model against the saved directory with the same loaded backend. Each run checks that the adapter loaded the serialized state exactly once. The operating system may cache the file. This does not measure a reboot, a cold drive or model initialization.

Time starts before prefix creation or the resume request. **First token** and **last token** measure delivery to the local callback. **Decode** uses PCC's generation clock, including draft verification. **Request complete** includes recording the child snapshot, and **effective** divides output tokens by that entire time. Tokenization, network transport, billing, and saving the original checkpoint to disk are outside these times.

The harness rotates the three paths for three trials per case. Each row reports medians. A separate uncached forward pass supplies reference tokens, verification-window counts and a digest of the final logit vector. The benchmark checks every callback token, returned token, window count, final position and logit digest. Backend work counters must account for the new input and verification work with zero reprocessing of a cached prefix. The model stays loaded throughout.

## Reproduce

Use the [qualified long lookup environment](QUALIFICATION.md#extending-lookup-to-long-text) on one isolated GPU. Keep the same Exact receipt, 400,000-position capacity, INT8 proposal head, MTP setting and PCC execution profile. Older numerical checkpoints require their matching runtime and store. A change of profile requires a fresh prefix for this test.

```bash
python -Bu qualify_pcc_resume.py "$MODEL" "$OUT/resume.json"
python -B roofline/resume_report.py "$OUT/resume.json"
```

The scratch stores are private and temporary. Only [aggregate timings and counters](resume306.json) are published. The [offline report](resume_report.py) checks coverage, work counts, storage sizes and timing consistency. The [negative tests](../test_resume_report.py) include missing trials, replayed input, excess work and inconsistent measurements.
