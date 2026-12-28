"""Encode a visible assistant prefix with a Tekken-backed Mistral tokenizer."""


# The instruction encoder strips trailing spaces even for some prefix messages.
# A placeholder lets it choose its own framing, without normalizing the draft.
_ANCHOR = "PCCunfinishedReplyA36B9207"


def encode_prefix(tokenizer, request_type, fields):
    messages = fields.get("messages")
    if not isinstance(messages, list) or not messages or not isinstance(messages[-1], dict):
        raise ValueError("expected a final assistant message")
    last = messages[-1]
    text = last.get("content")
    if (last.get("role") != "assistant" or not isinstance(text, str) or not text
            or fields.get("tools") or last.get("tool_calls") or last.get("reasoning_content")):
        raise ValueError("the Nano prefix must be visible assistant text without tools")
    if any(_ANCHOR in str(m.get("content", "")) for m in messages[:-1]):
        raise ValueError("reserved assistant prefix marker in history")
    marker = {"role": "assistant", "content": _ANCHOR, "prefix": True}
    req = request_type.model_validate({**fields, "messages": [*messages[:-1], marker]})
    encoded = tokenizer.encode_chat_completion(req)
    raw = tokenizer.instruct_tokenizer.tokenizer
    tail = raw.encode(_ANCHOR, bos=False, eos=False)
    if not tail or encoded.tokens[-len(tail):] != tail:
        raise ValueError("tokenizer did not leave the assistant message open")
    prefix = raw.encode(text, bos=False, eos=False)
    if (not prefix or min(prefix) < raw.num_special_tokens
            or b"".join(raw.id_to_byte_piece(i) for i in prefix) != text.encode("utf-8")):
        raise ValueError("tokenizer cannot preserve the supplied assistant text")
    return encoded.tokens[:-len(tail)] + prefix, encoded.images
