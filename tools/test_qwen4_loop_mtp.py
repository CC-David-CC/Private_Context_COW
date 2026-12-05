"""Compare native speculative Loop decoding with the serial Loop across interruption and disk restore."""

import argparse
import json
from pathlib import Path

from qwen4_tokenizer import Qwen4Tokenizer
from test_qwen4_cow import file_digest
from test_qwen4_prefill import worker


def feed(request, tokens):
    request('feed ' + ' '.join(map(str, tokens)))


def generate(request, limit, stop_at=None):
    count = stop_at or limit
    event = request(f'generate {limit} 0', 'token')
    tokens = [event['token']]
    for _ in range(1, count):
        tokens.append(request('advance', 'token')['token'])
    receipt = request('cancel' if stop_at else 'advance')
    assert receipt['count'] == count
    return tokens, receipt


def frontier(request, path):
    result = request('logits ' + json.dumps(str(path)))
    assert result['bytes'] == path.stat().st_size == 248320 * 4
    return file_digest(path)


def snapshot(request, path):
    result = request('write ' + json.dumps(str(path)))
    assert result['bytes'] == path.stat().st_size
    return file_digest(path)


def run(command, directory, prefix, depth):
    directory.mkdir()
    hot, cold = directory / 'hot', directory / 'cold'
    hot.mkdir()
    cold.mkdir()
    cases = {}
    with worker(command, hot) as request:
        feed(request, prefix)
        open_branch = request('capture')['handle']
        for closed in (True, False):
            side = 'closed' if closed else 'open'
            request(f'restore {open_branch}')
            if closed:
                feed(request, [248069])
            start = request('capture')['handle']
            # Stop a window after its first emitted token, while proposals can be outstanding.
            interrupted, receipt = generate(request, 8, stop_at=1)
            boundary = directory / side
            row = frontier(request, boundary.with_suffix('.f32'))
            interrupted_state = snapshot(request, boundary.with_suffix('.state'))
            ids = prefix + ([248069] if closed else []) + interrupted
            boundary.with_suffix('.ids').write_text(' '.join(map(str, ids)) + '\n')
            continuation, receipt = generate(request, 24)
            final = frontier(request, hot / f'{side}-continued.f32')
            final_state = snapshot(request, hot / f'{side}-continued.state')
            if depth:
                assert receipt['operator'] == 'mtp-verified-decode'
                assert receipt['offered_draft_tokens'] > 0
            request(f'restore {start}')
            feed(request, interrupted)
            assert frontier(request, hot / f'{side}-forced.f32') == row
            assert snapshot(request, hot / f'{side}-forced.state') == interrupted_state
            feed(request, continuation)
            assert frontier(request, hot / f'{side}-forced-final.f32') == final
            assert snapshot(request, hot / f'{side}-forced-final.state') == final_state
            cases[side] = dict(interrupted=interrupted, continued=continuation, boundary=row, final=final,
                               state=final_state, receipt=receipt)
    with worker(command, cold) as request:
        for side, case in cases.items():
            boundary = directory / side
            before = request('stats')
            files = [boundary.with_suffix(ext) for ext in ('.state', '.ids', '.f32')]
            request('load ' + ' '.join(json.dumps(str(path)) for path in files))
            after = request('stats')
            assert before['forward_tokens'] == after['forward_tokens']
            assert before.get('draft_forward_tokens') == after.get('draft_forward_tokens')
            assert frontier(request, cold / f'{side}-restored.f32') == case['boundary']
            tokens, _ = generate(request, 24)
            assert tokens == case['continued']
            assert frontier(request, cold / f'{side}-continued.f32') == case['final']
            assert snapshot(request, cold / f'{side}-continued.state') == case['state']
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint', 'plan', 'binary', 'adapter', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir()
    tokenizer = Qwen4Tokenizer(args.checkpoint)
    prefix = tokenizer.chat.render_tokens([{'role': 'user', 'content':
        'Write a Python function that sums integers. Include tests.'}],
        add_generation_prompt=True, reasoning_effort='high', preserve_thinking=True)
    assert 248069 not in prefix
    command = [str(args.binary.resolve()), '--qwen4-native', str(args.checkpoint.resolve()), str(args.plan.resolve()),
               '256', '--loop-adapter', str(args.adapter.resolve()), '2', 'universal']
    results = {}
    for depth in (0, 1, 2):
        options = ['--mtp-depth', str(depth)] if depth else []
        cases = run(command + options, output / f'depth-{depth}', prefix, depth)
        if depth:
            for side in cases:
                for field in ('interrupted', 'continued', 'boundary', 'final'):
                    assert cases[side][field] == results[0][side][field], (depth, side, field)
        results[depth] = cases
        (output / 'report.json').write_text(json.dumps(results, indent=2) + '\n')
        print(f'passed depth {depth}', flush=True)


if __name__ == '__main__':
    main()
