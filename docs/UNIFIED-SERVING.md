# Unified PCC serving

Use `integration/unified-serving` for the common source. Pin deployments to a
reviewed commit. Keep per-machine builds, model files, cache formats and
launch profiles separate.

The branch joins the image policy and 4K default from `cb9ab527c`, native
worker metering from `96c6dbe3a`, and checkpoint sharing from `671afe0f6`.
It retains the granted output limit and side-prefix proofs together. The
existing [Qwen4 Ada build](QWEN4-Q4-ADA.md) targets SM 8.9. A Pascal P4
needs an SM 6.1 build. The Blackwell Nano worker uses a separate backend.
A source merge does not change a running process or qualify a hardware
profile for different GPUs.

## Continue a reply

[Try a partial assistant message](../examples/continue-reply/README.md).
The service changes prompt construction only when the request opts in.
A separate gateway and any external launchers must also support the field.
A newly built native executable alone cannot change a Python chat template.

## Qwen4 cache publication

The pinned engine could append an image and then fail allocating its serial
number. A subsequent lookup could associate a different serial with that
image. The build carries the publication fix from
[Strata #9486](https://github.com/Niko1221/Strata/pull/9486).
It stages the serial first, rolls that append back if inserting the image
throws, and advances the serial counter and byte count only on success.
This covers the paired append in `ConversationCache::put`. It gives no
guarantee about recovering evicted entries, host crashes or storage errors.

[The build hook](../native/qwen4_q4/register.cmake) verifies the exact
original header and writes the patched header under the build directory.
All affected translation units must see that header first. A different
source hash stops configuration for review. Keep the engine checkout clean.
The engine revision, scheduling policy, kernel selection and memory defaults
are unchanged.

### Reproduce on a CPU

Use clean Strata checkouts at `209be8e612f987e3f1ccb76f74e2dd16368106eb`
and `7c98495a367b22cd968bb46f0a474058dbaf377b` (v0.2.37). Supply the two
engine directories to the test driver. It checks the hash of the release
test and compiles it twice with the same C++20 compiler.

```sh
python3 -B -m unittest tools.test_qwen4_cache_overlay
python3 -IBS tools/check_qwen4_cache_publication.py \
  /path/to/pinned/engine /path/to/v0.2.37/engine --cxx g++-14
```

The Linux libstdc++ run with GCC 14 reproduced a mismatch on the second
allocation with 63 entries in the original. The patched version passed
1,120 cases including 147 injected failures. Allocation points can vary with
the standard library. The driver requires the original to reproduce a
failure. These are cache consistency checks and do not measure inference
speed or generation quality.
