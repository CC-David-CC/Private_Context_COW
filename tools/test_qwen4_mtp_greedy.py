"""Compare committed tokens and the final frontier at Qwen4 MTP depths 0–4."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from qwen4_tokenizer import Qwen4Tokenizer


def run(binary, checkpoint, plan, path, prompt, eos, depth, limit):
    frontier = path.with_suffix('.f32')
    command = [binary, '--qwen4-greedy-probe', checkpoint, plan, frontier, str(limit), str(depth)]
    for token in eos:
        command.extend(('--eos', str(token)))
    command.extend(map(str, prompt))
    with path.with_suffix('.stderr.log').open('w') as log:
        text = subprocess.check_output(command, text=True, stderr=log, timeout=900)
    report = json.loads(text)
    data = frontier.read_bytes()
    if len(data) != 248_320 * 4:
        raise AssertionError('Wrong vocabulary extent in native frontier')
    report['frontier_sha256'] = hashlib.sha256(data).hexdigest()
    report['decode_tokens_per_second'] = len(report['tokens']) / report['decode_seconds']
    if report['prefix_trunk_forwards'] != len(prompt) or not 1 <= len(report['tokens']) <= limit:
        raise AssertionError('Wrong committed context or token count')
    if report['eos'] != (report['tokens'][-1] in eos) or any(token in eos for token in report['tokens'][:-1]):
        raise AssertionError('The native verifier advanced beyond EOS')
    if report['decode_trunk_forwards'] < len(report['tokens']) or any(
            accepted > offered for accepted, offered in zip(report['accepted'], report['offered'], strict=True)):
        raise AssertionError('Invalid native verification work receipt')
    path.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'plan', 'binary', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--limit', type=int, default=192)
    parser.add_argument('--fixture', choices=('short', 'coding', 'both'), default='both')
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    tokenizer = Qwen4Tokenizer(args.checkpoint)
    coding = tokenizer.chat.render_tokens([{'role': 'user', 'content': (
        'Write a single Python function named run_tool_call that validates a JSON command with name and arguments, '
        'dispatches only to the supplied dictionary of functions, and returns a structured result. '
        'Include annotations, a docstring, complete error handling, and two unittest cases.'
    )}], add_generation_prompt=True, reasoning_effort='off', preserve_thinking=True)
    eos = json.loads((args.checkpoint / 'generation_config.json').read_text())['eos_token_id']
    fixtures = {'short': ([5, 123, 123, 248044, 88, 248044, 248044, 88, 1045, 248319], []),
                'coding': (coding, eos)}
    for name, (prompt, stop) in fixtures.items():
        if args.fixture not in ('both', name):
            continue
        baseline = None
        for depth in range(5):
            report = run(args.binary, args.checkpoint, args.plan, args.output / f'{name}-{depth}',
                         prompt, stop, depth, args.limit)
            signature = (report['tokens'], report['frontier_sha256'])
            if baseline is None:
                baseline = signature
            elif signature != baseline:
                raise AssertionError(f'{name} depth {depth} changed the committed greedy sequence or frontier')
            print(json.dumps({**report, 'tokens': len(report['tokens']), 'fixture': name, 'depth': depth}), flush=True)


if __name__ == '__main__':
    main()
