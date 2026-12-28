"""Explicit Chat Completions prefill. This module has no model or server dependencies."""

CONTINUE_KEY = "_pcc_continue"
START = "__PCC_REPLY_START_e15778ed__"
END = "__PCC_REPLY_END_e15778ed__"


def requested(request):
    """Return true only for the explicit JSON boolean. Keep ordinary requests unchanged."""
    enabled = request.get("continue_final_message", False)
    if type(enabled) is not bool:
        raise ValueError("continue_final_message must be true or false")
    if not enabled:
        return False
    if request.get("add_generation_prompt", False) is not False:
        raise ValueError("omit add_generation_prompt or set it to false when continuing a reply")
    if (request.get("tools") or request.get("tool_choice") not in (None, "none", "auto")
            or request.get("strata_mcp") or request.get("parallel_tool_calls")
            or any(key in request for key in ("response_format", "grammar", "qcodex_prepare",
                                              "strata_prefix", "pcc_branch"))):
        raise ValueError("reply continuation requires plain generation without tools, constraints or branch controls")
    raw = request.get("messages")
    if not isinstance(raw, list) or not raw or not isinstance(raw[-1], dict) or raw[-1].get("role") != "assistant":
        raise ValueError("continue_final_message requires a final assistant message")
    if any(raw[-1].get(k) for k in ("tool_calls", "tool_call_id", "function_call", "audio", "refusal")):
        raise ValueError("only a text assistant reply can be continued")
    return True


def final_text(last, *, allow_reasoning=True):
    """Validate normalized messages. Never reinterpret images or tool calls as text."""
    if not isinstance(last, dict) or last.get("role") != "assistant" or last.get("tool_calls"):
        raise ValueError("continue_final_message requires a final assistant message without tool calls")
    text = last.get("content")
    reasoning = last.get("reasoning_content")
    if text is not None and not isinstance(text, str):
        raise ValueError("the unfinished assistant reply must be text only")
    if reasoning is not None and (not isinstance(reasoning, str) or not allow_reasoning):
        raise ValueError("unsupported reasoning_content in unfinished reply")
    if text:
        return "answer", text
    if reasoning:
        return "reasoning", reasoning
    raise ValueError("the unfinished assistant reply is empty")


def mark_continuation(messages, request):
    """Attach the private tag after normalization. No client-supplied tag is trusted."""
    if requested(request):
        if not messages:
            raise ValueError("no assistant message to continue")
        mode, _ = final_text(messages[-1])
        messages[-1][CONTINUE_KEY] = mode


def continuation_of(messages):
    if messages and isinstance(messages[-1], dict):
        return messages[-1].get(CONTINUE_KEY)
    return None


def thinking_after(messages, default):
    mode = continuation_of(messages)
    return default if mode is None else mode == "reasoning"


def render_continuation(render, messages, tools, kwargs, *, thinking):
    """Render exactly one open reply, preserving even whitespace trimmed by Jinja.

    Wrap both ends of the chosen field, after literal control-token escaping.
    Fail if the template drops, repeats or changes any part of the prefix.
    """
    mode = continuation_of(messages)
    if not mode:
        raise ValueError("missing continuation mode")
    if mode == "reasoning" and not thinking:
        raise ValueError("a reasoning-only prefix requires thinking to be enabled")
    last = dict(messages[-1])
    del last[CONTINUE_KEY]
    actual, prefix = final_text(last)
    if actual != mode:
        raise ValueError("the continuation mode changed during normalization")
    if START in prefix or END in prefix:
        raise ValueError("reserved continuation marker in the unfinished reply")
    key = "content" if mode == "answer" else "reasoning_content"
    last[key] = START + prefix + END
    if mode == "reasoning":
        last["content"] = ""
    text = render([*messages[:-1], last], tools, kwargs)
    if (text.count(START) != 1 or text.count(END) != 1 or last[key] not in text):
        raise ValueError("the chat template did not preserve a single exact assistant prefix")
    return text[:text.index(START)] + prefix
