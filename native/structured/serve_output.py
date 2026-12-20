"""Adapters for one complete, validated answer. The caller owns admission.

Pass prompt token IDs from the model's own chat template with tools and
thinking disabled. Do not share a mutable session between concurrent calls.
"""
from pcc_output import Alphabet, Cursor, validate_text


def finish(cursor, tokens, decode):
    """Check both the engine events and the final decoded text."""
    if not cursor.done or cursor.history != tokens:
        raise ValueError("Incomplete or inconsistent generation")
    answer = decode(tokens[:-1])
    validate_text(cursor.spec, answer)
    return answer


def qwen_cpu(tokenizer, spec, prompt, limit, prefill_scores, next_scores):
    """The two engine callbacks return full unmodified vocabulary scores."""
    cursor = Cursor(Alphabet.qwen(tokenizer), spec)
    if limit < 1:
        raise ValueError("No output budget")
    scores = prefill_scores(prompt)
    tokens = []
    for i in range(limit):
        token = cursor.choose(scores)
        cursor.consume(token)
        tokens.append(token)
        if cursor.done:
            break
        if i + 1 < limit:
            scores = next_scores(token)
    return finish(cursor, tokens, tokenizer.decode)


def qwen_gpu(tokenizer, spec, prompt, limit, generate):
    """generate(line) must drain one GEN request and return all T IDs including EOS."""
    from pcc_peer import Peer

    cursor = Cursor(Alphabet.qwen(tokenizer), spec)
    if (type(limit) is not int or limit < 1 or not prompt
            or any(type(i) is not int or not 0 <= i < cursor.alphabet.size for i in prompt)):
        raise ValueError("Invalid GEN request")
    peer = Peer(cursor)
    try:
        ids = ",".join(str(i) for i in prompt)
        tokens = list(generate(f"GEN {limit} temperature=0 pcc_mask={peer.name} {ids}"))
        peer.check()
        if len(tokens) > limit:
            raise ValueError("Engine exceeded the output budget")
        return finish(cursor, tokens, tokenizer.decode)
    finally:
        peer.close()


def nano_session(model, draft, profile, tokenizer, spec, prompt_length):
    """tokenizer is the inner Tekken tokenizer. Use None for a target-only run."""
    from continuation import Session

    cursor = Cursor(Alphabet.tekken(tokenizer), spec)
    return Session(model, draft, profile, constraint=cursor, output_start=prompt_length)


def nano_answer(session, tokenizer, prompt, limit):
    """One request. Publish once at the end. Explicit forks can use Session directly."""
    def decode(ids):
        return b"".join(tokenizer.id_to_byte_piece(i) for i in ids).decode("utf-8")

    session.feed(prompt, defer=True)
    try:
        tokens = session.generate(limit, defer=True)
        answer = finish(session.constraint, tokens, decode)
        session.publish()
        return answer
    except Exception:
        session.abort()
        raise
