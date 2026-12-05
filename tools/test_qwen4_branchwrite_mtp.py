"""Check BranchWrite fork and restart on a pinned native MTP or dual-coda text profile."""

import argparse
from contextlib import closing, contextmanager
import json
from pathlib import Path
import secrets
import selectors
import signal
import struct
import subprocess
import sys

from branchwrite.cow_client import CowClient, OperationJournal
from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError, Store


@contextmanager
def service(profile_path, profile, output, label, key):
    command = [sys.executable, '-m', 'serve.cow_http', '--profile', profile_path, '--store', output / 'store',
               '--host', '127.0.0.1', '--port', '0', '--text', f'--api-key={key}', '--grammar-store', output / 'grammars',
               '--cache-inventory', '--pool-trace-output', output / f'{label}.trace.json']
    log_path = output / f'{label}.server.log'
    with log_path.open('wb') as log, subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1) as process:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                if not selector.select(300):
                    raise TimeoutError('The native PCC text profile did not start')
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f'PCC closed its startup pipe. See {log_path}')
            ready = json.loads(line)
            if ready.get('event') != 'ready':
                raise RuntimeError(f'Unexpected PCC startup event {ready}')
            endpoint = f'http://127.0.0.1:{ready["address"][1]}'
            yield CowClient.http(endpoint, api_key=key, endpoint_pin=profile['execution_profile_id'],
                                 journal=OperationJournal(output / f'{label}-journal'))
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=15)


def rebuild_evicted(profile, output, snapshot):
    def raw_frontier(model):
        vector = model.next_logits(snapshot)
        return struct.pack(f'<{len(vector)}f', *vector)

    with closing(BranchingModel.load_backend(profile)) as backend:
        model = BranchingModel(output / 'store', backend, profile)
        restored = model.restore_checkpoint(snapshot)
        assert restored['forward_tokens'] == 0
        frontier = raw_frontier(model)
        controller = model.controller(snapshot)
        history = model.history(snapshot)
        manifest = model.checkpoint_directory / f'{snapshot}.json'
        parked = output / 'evicted-manifest.json'
        manifest.rename(parked)
        try:
            model.cache.pop(snapshot, None)
            before = backend.work_counters()['forward_tokens']
            try:
                model.restore_checkpoint(snapshot)
            except IntegrityError:
                assert backend.work_counters()['forward_tokens'] == before
            else:
                raise AssertionError('Strict restore accepted an evicted checkpoint')
            rebuilt = model.rebuild_materialization(snapshot)
            assert rebuilt['forward_tokens'] == len(history)
            assert raw_frontier(model) == frontier and model.controller(snapshot) == controller
            assert model.history(snapshot) == history
            model.checkpoint(snapshot)
        finally:
            if manifest.exists():
                parked.unlink()
            else:
                parked.rename(manifest)
    return rebuilt['forward_tokens']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    profile_path = args.profile.resolve(strict=True)
    profile = json.loads(profile_path.read_text())
    depth = profile['execution'].get('speculative_depth', 0)
    loop = profile['execution'].get('loop_adapter')
    if not depth and loop is None:
        parser.error('Expected a native MTP or dual-coda profile')
    greedy_operator = 'mtp-verified-decode' if depth else 'direct-decode'
    output = args.output.resolve()
    output.mkdir(mode=0o700)
    key = secrets.token_urlsafe(32)
    ready_grammar = {'schema': 1, 'states': {'answer': {'format': 'gbnf', 'source': 'root ::= "ready"'}}}

    def schedule(snapshot):
        manifest = json.loads((output / 'store' / 'checkpoints' / f'{snapshot}.json').read_bytes())['manifest']
        assert manifest['execution_profile_id'] == profile['execution_profile_id']
        return manifest['execution_schedule']

    with service(profile_path, profile, output, 'first', key) as client:
        caps = client.require_capabilities(profile['model_contract_id'], profile['execution_profile_id'],
                                           required=('text', 'inline_grammars') + (('greedy_mtp',) if depth else ()))
        native = caps['workers'][0]['native']
        if depth:
            assert native['speculative_depth'] == depth
        else:
            assert native['state_format'] == profile['execution']['state_format']
        namespace = client.create_namespace('Synthetic MTP task', 'mtp-namespace')['namespace_id']
        root = client.prepare('mtp-root', namespace,
            'Write a Python function named total that sums a list of integers. Include two examples.',
            'mtp-prepare').receipt.branch
        left = client.fork(root.name, root.tip, 'mtp-greedy', 'mtp-fork-greedy')
        right = client.fork(root.name, root.tip, 'mtp-grammar', 'mtp-fork-grammar')
        greedy = client.answer(left.name, left.revision, 'mtp-greedy-answer', 24)
        grammar = client.register_grammars(ready_grammar, 'mtp-grammar-register')['states']['answer']
        constrained = client.answer(right.name, right.revision, 'mtp-grammar-answer', 8, grammar_state=grammar)
        assert greedy.answer['text'] and constrained.answer['text'] == 'ready'
        assert client.head(root.name) == root
        assert greedy.receipt.snapshot != constrained.receipt.snapshot
        event = schedule(greedy.receipt.snapshot)[-1]
        assert event['operator'] == greedy_operator and 1 <= event['count'] <= 24
        assert all(1 <= count <= depth + 1 for _, count in event['chunks'])
        assert schedule(constrained.receipt.snapshot)[-1]['operator'] == 'direct-decode'

    with service(profile_path, profile, output, 'restart', key) as client:
        source = client.head('mtp-greedy')
        assert source.tip == greedy.receipt.snapshot
        controller = Store(output / 'store').get_snapshot(source.tip)['controller']
        if controller['status'] == 'active':
            resumed = client.continue_(source.name, source.revision, 'mtp-after-restart', 16)
        else:
            resumed = client.append_user(source.name, source.revision, 'mtp-after-restart',
                                         'Explain what the Python sum function returns.', 16)
        assert resumed.answer['text']
        assert schedule(resumed.receipt.snapshot)[-1]['operator'] == greedy_operator
        assert client.head('mtp-grammar').tip == constrained.receipt.snapshot

    trace = json.loads((output / 'restart.trace.json').read_text())
    acquired = [item for item in trace['events'] if item.get('event') == 'request_source_acquired'
                and item.get('operation_id') == 'mtp-after-restart']
    assert len(acquired) == 1 and acquired[0]['source_kind'] == 'shared_pool', acquired
    rebuilt = rebuild_evicted(profile, output, resumed.receipt.snapshot)
    print(json.dumps(dict(depth=depth, loop_passes=loop['passes'] if loop else None, greedy_tokens=event['count'], greedy_windows=len(event['chunks']),
                          constrained_controller=True, durable_resume_source=acquired[0]['source_kind'],
                          source_immutable=True, rebuilt_trunk_forwards=rebuilt)))


if __name__ == '__main__':
    main()
