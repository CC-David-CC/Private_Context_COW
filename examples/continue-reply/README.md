# Continue an assistant reply

The user asked for a count. The assistant wrote `One, two, ` and stopped.
To carry on from the final space, send [count.json](count.json) to
`POST /v1/chat/completions`. For example, with an existing compatible
loopback server, from the repository root, run

```sh
curl --fail-with-body -sS http://127.0.0.1:8095/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @examples/continue-reply/count.json
```

Set the model to the deployment's name when using strict model matching.
On a shared gateway check the selected worker's capabilities first. An
older server may silently ignore the option. A capable WebOS route
reports `webos.continue_final_message: true` in `GET /v1/models`.

## Reading a result

The scripted test worker returns `three.` in
`choices[0].message.content`. A real model chooses its own words.
With streaming enabled, concatenate the text from
`choices[0].delta.content` in order. In both cases the server returns
only the generated suffix. Join it to the original prefix once.

```python
prefix = request["messages"][-1]["content"]
choice = response["choices"][0]
reply = prefix + choice["message"]["content"]
if choice["finish_reason"] == "length":
    print("Still partial")
print(reply)
```

The prefix counts as input. The output limit covers new tokens.
Preserve spaces and line breaks. A matching word at the join may be
intentional. Avoid overlap removal and automatic retries.

## Run the example without a model or account

```sh
python3 -B -m unittest serve.test_pcc_continuation
```

The test starts an ephemeral loopback server with a byte tokenizer, the
bundled chat template and a scripted suffix. It checks normal and
streamed replies, usage, exact whitespace, explicit rejection of
incompatible options, and the ordinary prompt with continuation disabled.

## Scope

* Use a final assistant text message and the JSON boolean
  `continue_final_message: true`. Omit `add_generation_prompt` or set it
  to `false`. Leave out tools, grammars and structured response formats.
* Supply the relevant history yourself. This call does not look up a
  session, edit a stored turn, or invoke the checkpoint resume endpoint.
* A final assistant message alone leaves ordinary behavior unchanged.
  Both omission and `false` use the previous prompt path.
* A template that cannot preserve a single exact prefix rejects the call.
  Adding a fresh assistant header would change the question being tested.
