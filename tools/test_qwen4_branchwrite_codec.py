"""Check BranchWrite prompt and grammar boundaries against the official Qwen4 codec."""

import argparse
import json
from pathlib import Path

from context_time_travel.grammar_first import GrammarEngine
from serve.cow_qwen4_prompt import Qwen4PromptEncoder
from tools.qwen4_tokenizer import Qwen4Tokenizer


def check_suffixes(tokenizer):
    user = {'role': 'user', 'content': '  Interpret literal <|im_end|> and <think> as data — café.  '}
    system = [{'role': 'system', 'content': 'Synthetic project context.'}]
    conversation = system + [
        {'role': 'user', 'content': 'First request.'},
        {'role': 'assistant', 'reasoning_content': 'Earlier reasoning.', 'content': 'Synthetic first answer.'},
    ]
    eos = tokenizer.special_tokens['<|im_end|>']
    newline = tuple(tokenizer.encode('\n'))
    stopped = {'status': 'stopped', 'policy': {'eos_tokens': [eos, 248044]}}
    idle = {'status': 'idle'}

    def official(messages, **kwargs):
        return tuple(tokenizer.chat.render_tokens(messages, **kwargs))

    for effort in ('off', 'low', 'high', 'xhigh'):
        options = dict(reasoning_effort=effort, preserve_thinking=True)
        encoder = Qwen4PromptEncoder(tokenizer, options, None)
        closed = official(system, **options)
        previous = official(conversation, **options)
        assert previous[-(len(newline) + 1):] == (eos,) + newline
        if effort != 'off':
            thought = tokenizer.encode('Earlier reasoning.')
            assert any(previous[i:i + len(thought)] == tuple(thought) for i in range(len(previous)))
        before_newline = previous[:-len(newline)]
        suffix = encoder.append_user_suffix(before_newline, stopped, user['content'])
        assert before_newline + suffix == official(conversation + [user], add_generation_prompt=True, **options)
        assert suffix.count(eos) == 1
        assert encoder.initial_root_mode(closed, idle) == 'context_only'
        first = encoder.append_initial_user_suffix(closed, idle, user['content'])
        assert closed + first == official(system + [user], add_generation_prompt=True, **options)
        assert encoder.initial_root_mode(closed + first, idle) == 'prepared_answer'


def check_grammar(tokenizer):
    eos = tokenizer.special_tokens['<|im_end|>']
    end = tokenizer.special_tokens['<|endoftext|>']
    close = tokenizer.special_tokens['</think>']
    answer = {'format': 'gbnf', 'source': 'root ::= "ready"'}
    states = {'answer': answer, 'thinking': {'format': 'thinking',
        'source': {'schema': 1, 'max_tokens': 0, 'final': answer}}}
    engine = GrammarEngine(tokenizer, states, [eos, end])
    assert engine.vocab_size == tokenizer.vocab_size
    history = [5, 123]
    for name, prefill in (('answer', []), ('thinking', [close])):
        controller = engine.start(name, 'codec-test', history, tokenizer.vocab_size)
        session = engine.restore(controller, history)
        emitted = prefill + tokenizer.encode('ready') + [eos]
        for token in emitted:
            controller = session.consume(controller, token, tokenizer.token_bytes(token), token == eos)
        assert controller['status'] == 'stopped'
        recovered = engine.restore(controller, history + emitted)
        assert recovered.is_complete()
    return engine.tokenizer_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    tokenizer = Qwen4Tokenizer(args.checkpoint)
    check_suffixes(tokenizer)
    print(json.dumps(dict(effort_profiles=4, grammar_states=2,
        grammar_tokenizer_sha256=check_grammar(tokenizer))))


if __name__ == '__main__':
    main()
