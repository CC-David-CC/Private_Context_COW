"""Check disk-state identity using independently persisted dual-coda cases."""

import argparse
import hashlib
import json
from pathlib import Path

from context_time_travel.store import Store
from test_qwen4_cow import file_digest
from test_qwen4_prefill import worker


def unpack(directory, output):
    case = json.loads((directory / 'report.json').read_bytes())['cases']['open']
    snapshot = case['snapshot']
    store = directory / 'store'
    history = Store(store).lineage(snapshot)[1]
    checkpoints = store / 'checkpoints'
    manifest = json.loads((checkpoints / f'{snapshot}.json').read_bytes())['manifest']
    output.mkdir()
    data = (checkpoints / (manifest['payload_sha256'] + '.state')).read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest['payload_sha256']
    state, ids, frontier = [output / name for name in ('native.state', 'ids', 'frontier')]
    state.write_bytes(data[:manifest['state_bytes']])
    ids.write_text(' '.join(map(str, history)) + '\n')
    frontier.write_bytes(data[manifest['state_bytes']:])
    assert len(history) == manifest['consumed'] and file_digest(frontier) == case['frontier']
    return ('load ' + ' '.join(json.dumps(str(p)) for p in (state, ids, frontier)),
            len(history), case['frontier'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile', 'matching', 'different_pass', 'different_bank', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_bytes())
    output = args.output.resolve()
    output.mkdir()
    first, length, expected = unpack(args.matching, output / 'match')
    refusals = {}
    with worker(profile['execution']['sut_command'], output) as request:
        assert request(first)['consumed'] == length
        for key in ('different_pass', 'different_bank'):
            command, _, _ = unpack(getattr(args, key), output / key)
            before = request('stats')
            message = request(command, 'error')['message']
            # A larger pass count can exceed the codec's geometry bound before header decoding.
            assert ('invalid or mismatched header' in message or
                    (key == 'different_pass' and message == 'session file: size is outside the allowed range')), message
            after = request('stats')
            for counter in ('consumed', 'loaded_file_bytes', 'forward_tokens'):
                assert before[counter] == after[counter]
            target = output / f'{key}.f32'
            request('logits ' + json.dumps(str(target)))
            assert file_digest(target) == expected
            refusals[key] = message
        forwards = request('stats')['forward_tokens']
        assert forwards == 0
    print(json.dumps(dict(refusals=refusals, prefix_forwards=forwards,
                          retained_frontier_sha256=expected)))


if __name__ == '__main__':
    main()
