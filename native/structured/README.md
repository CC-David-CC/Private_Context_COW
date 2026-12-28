# Validated structured output, version 1

This opt-in library supplies the matcher, token selection, native Qwen4
channel, Nano controller and final validation. A host application handles
routing, model loading and credentials. Installing the library alone leaves
the existing PCC endpoints unchanged.

| Inference path | How the constraint is enforced | Checkpoint scope |
| --- | --- | --- |
| Qwen4 CPU | Mask the full output head before greedy selection | Fresh cursor for the new answer, including after a prompt restore |
| Qwen4 CUDA | One allowed-token mask per serial GEN step | Fresh cursor for the new answer |
| Nano CUDA | Mask both target and tentative MTP rows | Session images bind the format, tokenizer, parser and prompt boundary |

## Request formats

For a compatible Chat Completions gateway send exactly one of these fields
beside the model and messages. For JSON mode, describe the desired object in
the prompt. Include any meaning or units that a field name alone cannot convey.

```json
{"response_format":{"type":"json_object"}}
```

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "decision",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": false
      }
    }
  }
}
```

```json
{"grammar":"root ::= \"allow\" | \"deny\""}
```

In a Responses gateway, use the same schema metadata inside
`text.format` with `type` set to `json_schema`. GBNF uses the gateway's
top-level `grammar` extension. Direct structured generation is greedy,
with one answer, tools and thinking disabled, and no extra stop strings.
Existing tool-based Responses workflows have a separate contract.

The encoded constraint is limited to 16 KiB. Schema support is a closed
object at the root, up to 64 properties per object, all fields required,
and nesting through depth eight. Fields support objects, homogeneous
arrays, strings, numbers, integers, booleans, null and nullable pairs.
Supported bounds include item counts, string lengths and numeric minimum
and maximum. String and numeric fields may use enums. References, regular
expression patterns, conditional schemas and arbitrary unions are outside
this profile. Use the GBNF dialect accepted by the pinned llguidance
compiler with a `root` rule. Check a grammar before admitting work.

## Integration

Install `native/structured/requirements.txt` into the target Python
environment. Add `native/structured` to the Python import path along with
the selected model's modules. CPU selection uses NumPy. Nano additionally
uses its existing PyTorch environment.

1. Call `request_constraint(body)` from `pcc_output` before admission.
   Keep the original format in the request identity. A return value of
   `None` selects the ordinary path. A `ValueError` rejects the request.
2. Bind the canonical spec to the request. If a worker uses a signed
   envelope, `pack(spec, inner)` runs **before** signing and `unpack` runs
   **after** verification. Reserve the prefix and disallow it in client
   input. This encoding supplies no authentication of its own.
3. Generate with the adapters in [serve_output.py](serve_output.py).
   `qwen_cpu` requires full vocabulary scores before argmax. `qwen_gpu`
   takes the pinned [PCC Qwen4 worker](../../docs/QWEN4-Q4-ADA.md) and
   a callback that sends one GEN line and drains through DONE, returning
   every T token including EOS. Use the Strata GGUF tokenizer. The Linux
   adapter checks a same-user local peer, sends a packed bitset, validates
   each returned ID and acknowledges it before publication. A caller must
   propagate engine errors. For Nano, use the inner Tekken tokenizer with
   `nano_session` and `nano_answer`. Pass the exact rendered input length.
4. Collect the complete result. Call `validate_result(spec, result)` before
   persisting success, returning content or emitting any SSE data. Treat a
   length stop as incomplete, even if a prefix parses. Reject invalid
   replies without retrying or returning partial content. Split large
   validated SSE replies into bounded events. The output budget and
   accounting still apply to unsuccessful generation.

JSON is parsed with duplicate-key and non-finite-number rejection and
checked against Draft 2020-12. Grammar output is checked again as UTF-8
bytes using a separate byte vocabulary. This uses the same grammar
compiler. Valid structure cannot establish factual accuracy.

## Carry a partial assistant reply through a proxy

The optional [assistant continuation](../../serve/pcc_continuation.py)
profile uses a private dispatch control to preserve intent when a proxy
drops extension fields. It accepts text history with an optional initial
system message, alternating user and assistant messages and an unfinished
assistant message at the end. It cannot be combined with a grammar, tool
call or fork instruction.

On an enabled route the gateway first checks for an explicit JSON
`continue_final_message: true` and validates the request before admission.
Call `reply_control(request)` on the normalized messages and
`pack(control, cache_key)` **inside** the existing signed dispatch.
Keep the user-supplied cache key outside all reserved namespaces.
The control binds each role and exact text, including trailing spaces.

After verifying the dispatch signature, the worker calls
`unpack(inner, request=request)` before rendering. It recovers the flags
and original cache key and returns no grammar cursor. A changed history,
contradictory flags or a worker that only knows the legacy grammar format
will reject the request. The text digest by itself gives no authorization.
Use the same accounting and token ceilings as a plain turn. The draft is
input and the generated suffix is output.

## Restore and verification

Nano keeps a tentative cursor per speculative window. Only predictions
accepted by the target advance the committed cursor. A session image
stores a versioned binding to the initial controller and replays the
accepted suffix from the authoritative token history. Restore requires
the same profile, prompt boundary, tokenizer and constraint. Publish at
request completion or an explicit checkpoint or fork. No periodic copy
is required. A plain session keeps its previous image layout.

Run the regression suites from the repository root with the dependencies
above, pytest and PyTorch available.

```sh
PYTHONPATH=native/structured python -m unittest discover -s native/structured
PYTHONPATH=native/structured:native/nemochonk python -m pytest -q \
  native/nemochonk/test_continuation.py native/nemochonk/test_structured.py
```

Short real-weight tests covered the three formats on Qwen4 CPU, RTX 4090
and Tesla P4 workers and on Nano on RTX PRO 6000 Blackwell. The Qwen GPU
HTTP checks used isolated accounting. The same unconstrained chat fixture
matched before and after. A separate raw Qwen MTP completion varied across
repetitions even before masking. General bit-exact replay of that path
remains unqualified. Nano produced the same token IDs for the short target,
MTP and serialized-resume cases. Forced proposal rejection and corruption
checks use test doubles. These results do not qualify long structured
outputs, combined image and grammar requests, or every permitted grammar.
