"""Exercise Qwen4 target and draft state through the native hot and cold paths."""

import argparse
import json
from pathlib import Path

from test_qwen4_cow import file_digest
from test_qwen4_prefill import worker


def exercise(command, output, prefix, suffix):
    def paths(*items):
        return ' '.join(json.dumps(str(item)) for item in items)

    def feed(request, tokens, consumed):
        report = request('feed ' + ' '.join(map(str, tokens)))
        assert report['consumed'] == consumed

    def work(request):
        stats = request('stats')
        return stats['forward_tokens'], stats['draft_forward_tokens']

    def checkpoint(request, name):
        state = output / f'{name}.state'
        logits = output / f'{name}.f32'
        assert request('write ' + paths(state))['bytes'] == state.stat().st_size
        assert request('logits ' + paths(logits))['bytes'] == logits.stat().st_size == 248_320 * 4
        return state, logits

    def verify_same(expected, observed):
        assert tuple(map(file_digest, observed)) == tuple(map(file_digest, expected))

    ids = output / 'root.ids'
    ids.write_text(' '.join(map(str, prefix)) + '\n')
    incompatible = {'ordinary': command}
    if '--nvfp4-kv' in command:
        incompatible['fp16'] = [item for item in command if item != '--nvfp4-kv'] + ['--mtp-state']
    if '--fp8-indexer' in command:
        incompatible['f32-indexer'] = [item for item in command if item != '--fp8-indexer'] + ['--mtp-state']
    for name in ('hot', 'cold', *incompatible):
        (output / name).mkdir()

    with worker(command + ['--mtp-state'], output / 'hot') as request:
        feed(request, prefix, len(prefix))
        assert work(request) == (len(prefix), len(prefix) - 1)
        parent = request('capture')['handle']
        root = checkpoint(request, 'root')
        before = work(request)
        feed(request, suffix, len(prefix) + len(suffix))
        assert work(request) == tuple(value + len(suffix) for value in before)
        expected = checkpoint(request, 'hot-suffix')
        before = work(request)
        assert request('restore ' + str(parent))['consumed'] == len(prefix)
        assert work(request) == before
        verify_same(root, checkpoint(request, 'hot-restored'))
        feed(request, [70, 88], len(prefix) + 2)
        request('restore ' + str(parent))
        feed(request, suffix, len(prefix) + len(suffix))
        verify_same(expected, checkpoint(request, 'hot-repeated'))

    with worker(command + ['--mtp-state'], output / 'cold') as request:
        assert work(request) == (0, 0)
        assert request('load ' + paths(root[0], ids, root[1]))['consumed'] == len(prefix)
        assert work(request) == (0, 0)
        verify_same(root, checkpoint(request, 'cold-restored'))
        feed(request, suffix, len(prefix) + len(suffix))
        assert work(request) == (len(suffix), len(suffix))
        verify_same(expected, checkpoint(request, 'cold-suffix'))

    for name, other in incompatible.items():
        with worker(other, output / name) as request:
            request('load ' + paths(root[0], ids, root[1]), 'error')
            stats = request('stats')
            assert stats['consumed'] == stats['forward_tokens'] == stats['loaded_file_bytes'] == 0

    return dict(prefix=len(prefix), suffix=len(suffix), native_bytes=root[0].stat().st_size,
                exact_checkpoint_bytes=True, exact_final_logits=True, hot_prefix_forwards=0, cold_prefix_forwards=0,
                incompatible_profile_refused=True)


def exercise_speculation(command, output, prefix, depth):
    def paths(*items):
        return ' '.join(json.dumps(str(item)) for item in items)

    def generate(request, limit, cut=None):
        before = request('stats')['forward_tokens']
        prompt = 'generate ' + str(limit) + ' 0'
        ids = []
        for _ in range(cut or limit):
            result = request(prompt, 'token')
            assert result['consumed'] == len(prefix) + len(ids) + 1
            ids.append(result['token'])
            prompt = 'advance'
        result = request('cancel' if cut else 'advance')
        assert result['consumed'] == len(prefix) + len(ids)
        assert result['generated'] == len(ids)
        assert result['forward_tokens'] == request('stats')['forward_tokens']
        if result['operator'] == 'mtp-verified-decode':
            assert result['forward_tokens'] - before == result['verified_target_tokens']
            assert result['verified_target_tokens'] >= len(ids)
        return ids, result

    def frontier(request, name):
        path = output / f'{name}.f32'
        request('logits ' + paths(path))
        return file_digest(path)

    limit = 2 * (depth + 1) + 1
    boundaries = [*range(1, depth + 2), None]
    for name in ('serial', 'speculative', 'reopened'):
        (output / name).mkdir()
    expected = {}
    text = ' '.join(map(str, prefix))
    with worker(command, output / 'serial') as request:
        request('feed ' + text)
        parent = request('capture')['handle']
        for cut in boundaries:
            request('restore ' + str(parent))
            ids, _ = generate(request, limit, cut)
            expected[cut] = (ids, frontier(request, f'serial-{cut}'))

    state = output / 'source.state'
    raw_logits = output / 'source.f32'
    raw_ids = output / 'source.ids'
    raw_ids.write_text(text + '\n')
    speculative = command + ['--mtp-depth', str(depth)]
    rejected = 0
    with worker(speculative, output / 'speculative') as request:
        request('feed ' + text)
        request('write ' + paths(state))
        request('logits ' + paths(raw_logits))
        parent = request('capture')['handle']
        for cut in boundaries:
            request('restore ' + str(parent))
            ids, result = generate(request, limit, cut)
            assert result['operator'] == 'mtp-verified-decode'
            rejected += result['verified_target_tokens'] - len(ids)
            assert (ids, frontier(request, f'speculative-{cut}')) == expected[cut]
    with worker(speculative, output / 'reopened') as request:
        request('load ' + paths(state, raw_ids, raw_logits))
        restored = request('stats')
        assert restored['forward_tokens'] == restored['draft_forward_tokens'] == 0
        ids, _ = generate(request, limit)
        assert (ids, frontier(request, 'reopened-final')) == expected[None]
    assert rejected > 0
    return dict(depth=depth, prefix=len(prefix), cancelled_boundaries=len(boundaries) - 1,
                actual_discarded_target_forwards=rejected, exact_greedy_tokens=True,
                exact_full_logits=True, reopened_zero_prefix_forwards=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'mtp_plan', 'binary', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--nvfp4-kv', action='store_true')
    parser.add_argument('--fp8-indexer', action='store_true')
    parser.add_argument('--prefix', type=int, default=2051)
    parser.add_argument('--speculation-depth', type=int, choices=range(1, 5))
    args = parser.parse_args()
    suffix = [924, 541, 18, 248044]
    if args.prefix < 1 or args.prefix + len(suffix) > 4096:
        parser.error('The recovery fixture admits 1 to 4092 prefix tokens')
    args.output.mkdir(mode=0o700)
    pattern = [5, 123, 123, 248044, 88, 248044, 1045, 248319, 2096, 400, 493]
    prefix = (pattern * ((args.prefix + len(pattern) - 1) // len(pattern)))[:args.prefix]
    command = [args.binary.resolve(strict=True), '--qwen4-native', args.checkpoint.resolve(strict=True),
               args.mtp_plan.resolve(strict=True), '4096', '--prefill-chunk', '32']
    if args.nvfp4_kv:
        command.append('--nvfp4-kv')
    if args.fp8_indexer:
        command.append('--fp8-indexer')
    if args.speculation_depth:
        report = exercise_speculation(command, args.output.resolve(), prefix, args.speculation_depth)
    else:
        report = exercise(command, args.output.resolve(), prefix, suffix)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
