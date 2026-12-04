"""Exercise real Qwen4 checkpoint recovery after terminating the native worker."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time

from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError, InvalidOperation, _json_bytes
from test_qwen4_cow import fresh_frontiers


class InjectedInterruption(Exception):
    pass


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


def frontier_digest(model, snapshot):
    values = model.next_logits(snapshot)
    return hashlib.sha256(struct.pack(f'<{len(values)}f', *values)).hexdigest()


def must_raise(operation, exception):
    try:
        operation()
    except exception as error:
        return str(error)
    raise AssertionError(f'Expected {exception.__name__}')


def persist(model, directory):
    pattern = [5, 123, 123, 248044, 88, 248044, 1045, 248319, 2096, 400, 493]
    prefix_length = 2051
    prefix = (pattern * ((prefix_length + len(pattern) - 1) // len(pattern)))[:prefix_length]
    root = model.create(prefix)
    root_bytes = model.snapshot_bytes(root)

    root_frontier = frontier_digest(model, root)
    before_park = model.backend.work_counters()['forward_tokens']
    parked = model.park_checkpoint(root)
    assert parked['tier'] == 'host-serialized' and parked['forward_tokens'] == 0
    assert isinstance(model.cache[root].blob, bytes)
    assert frontier_digest(model, root) == root_frontier
    assert model.backend.work_counters()['forward_tokens'] == before_park

    def save_checkpoint(snapshot):
        began = time.perf_counter()
        files = model.checkpoint(snapshot)
        elapsed = time.perf_counter() - began
        return dict(snapshot=snapshot, manifest=str(files['manifest_path']),
            payload=str(files['payload_path']), bytes=files['payload_path'].stat().st_size,
            save_seconds=elapsed, frontier=frontier_digest(model, snapshot),
            controller=model.controller(snapshot), history=list(model.history(snapshot)))

    cases = {'root': save_checkpoint(root)}
    b = model.feed(root, [180, 5, 29484, 350, 55])
    cases['b'] = save_checkpoint(b)
    primed = model.start_generation(root, dict(allowed=[5, 22, 88, 123],
        temperature=1.0, eos_tokens=[]), 'cold-sampled-v1')
    a = model.generate(primed, 4).snapshot_id
    assert model.controller(a)['next_draw'] > 0
    cases['a'] = save_checkpoint(a)

    root_manifest = Path(cases['root']['manifest']).read_bytes()
    assert model.checkpoint(root)['manifest_path'].read_bytes() == root_manifest
    expected = model.generate(a, 3)
    uninterrupted = dict(snapshot=expected.snapshot_id, tokens=list(expected.accepted_tokens),
        frontier=frontier_digest(model, expected.snapshot_id), controller=model.controller(expected.snapshot_id),
        history=list(model.history(expected.snapshot_id)))
    assert root_bytes == model.snapshot_bytes(root)

    model.store.grant(root, 'read-only-recovery-test', {'read'})
    interrupted = model.feed(root, [77, 81])

    def interrupt(point):
        if point == 'before_manifest_publish':
            raise InjectedInterruption(point)

    model._checkpoint_fault = interrupt
    try:
        assert must_raise(lambda: model.checkpoint(interrupted),
            InjectedInterruption) == 'before_manifest_publish'
    finally:
        model._checkpoint_fault = lambda point: None
    assert model.history(interrupted) == tuple(prefix + [77, 81])
    assert not (model.checkpoint_directory / f'{interrupted}.json').exists()
    write_json(directory / 'saved.json', dict(pid=model.backend.process.pid, cases=cases,
        uninterrupted=uninterrupted, interrupted=interrupted, host_bytes=parked['state_bytes'],
        host_restore_forward_tokens=0))
    model.backend.process.kill()
    assert model.backend.process.wait(timeout=10) == -signal.SIGKILL


def check_disk_refusals(model, item, interrupted):
    snapshot = item['snapshot']
    assert must_raise(lambda: model.restore_checkpoint(interrupted), IntegrityError)
    assert len(model.history(interrupted)) == len(item['history']) + 2
    guest = model.for_principal('read-only-recovery-test')
    assert guest.history(snapshot) == tuple(item['history'])
    assert must_raise(lambda: guest.restore_checkpoint(snapshot), PermissionError)
    assert must_raise(lambda: guest.checkpoint(snapshot), PermissionError)

    payload = Path(item['payload'])
    with payload.open('r+b') as stream:
        stream.seek(-8, os.SEEK_END)
        tail = stream.read()
        start = stream.tell() - len(tail)
        try:
            stream.seek(start)
            stream.write(bytes([tail[0] ^ 128]))
            stream.flush()
            assert must_raise(lambda: model.restore_checkpoint(snapshot), IntegrityError)
            stream.truncate(start)
            stream.flush()
            assert must_raise(lambda: model.restore_checkpoint(snapshot), IntegrityError)
        finally:
            stream.seek(start)
            stream.write(tail)

    envelope = read_json(Path(item['manifest']))
    for field in ('model_contract_id', 'execution_profile_id', 'schedule_sha256'):
        changed = dict(envelope['manifest'], **{field: '0' * 64})
        resigned = dict(manifest=changed, checksum=hashlib.sha256(_json_bytes(changed)).hexdigest())
        assert must_raise(lambda: model.validate_checkpoint_envelope(snapshot, resigned), IntegrityError)


def raw_state(model, directory, item, foreign):
    manifest = read_json(Path(item['manifest']))['manifest']
    state_bytes = manifest['state_bytes']
    combined = Path(item['payload']).read_bytes()
    state = directory / 'native.state'
    frontier = directory / 'frontier.f32'
    history = directory / 'history.txt'
    state.write_bytes(combined[:state_bytes])
    frontier.write_bytes(combined[state_bytes:])
    history.write_text(' '.join(map(str, item['history'])) + '\n')

    def load(source):
        paths = [source / 'native.state', source / 'history.txt', source / 'frontier.f32']
        return model.backend._request('load ' + ' '.join(json.dumps(str(path)) for path in paths))

    before = model.backend.work_counters()
    if foreign is not None:
        assert 'invalid or mismatched header' in must_raise(lambda: load(foreign), IntegrityError)
        after = model.backend.work_counters()
        for key in ('consumed', 'forward_tokens', 'loaded_file_bytes'):
            assert after[key] == before[key]
    assert load(directory)['consumed'] == len(item['history'])
    assert model.backend.work_counters()['forward_tokens'] == before['forward_tokens']
    model.backend._request('reset')


def recover(model, directory, foreign):
    saved = read_json(directory / 'saved.json')
    assert saved['pid'] != model.backend.process.pid

    def work():
        return model.backend.work_counters()['forward_tokens']

    root, a, b = (saved['cases'][key] for key in ('root', 'a', 'b'))
    assert work() == 0
    check_disk_refusals(model, root, saved['interrupted'])
    raw_state(model, directory, root, foreign)
    assert work() == 0

    comparisons = {}
    for name, item in saved['cases'].items():
        snapshot = item['snapshot']
        result = model.restore_checkpoint(snapshot)
        assert result['forward_tokens'] == 0
        assert result['consumed'] == len(item['history'])
        assert model.history(snapshot) == tuple(item['history'])
        assert frontier_digest(model, snapshot) == item['frontier']
        assert model.controller(snapshot) == item['controller']
        comparisons[name] = dict(tokens=result['consumed'], restore_seconds=result['seconds'],
            disk_bytes=item['bytes'], save_seconds=item['save_seconds'], forward_tokens=0)
    assert work() == 0
    after = model.generate(a['snapshot'], 3)
    expected = saved['uninterrupted']
    assert after.snapshot_id == expected['snapshot']
    assert list(after.accepted_tokens) == expected['tokens']
    assert model.controller(after.snapshot_id) == expected['controller']
    assert frontier_digest(model, after.snapshot_id) == expected['frontier']

    before = work()
    snapshot = b['snapshot']
    manifest = Path(b['manifest'])
    removed = directory / 'evicted-manifest.json'
    manifest.rename(removed)
    try:
        model.cache.pop(snapshot, None)
        assert must_raise(lambda: model.restore_checkpoint(snapshot), IntegrityError)
        assert must_raise(lambda: model.next_logits(snapshot), IntegrityError)
        assert work() == before
        assert model.history(snapshot) == tuple(b['history'])
        assert model.controller(snapshot) == b['controller']
        rebuilt = model.rebuild_materialization(snapshot)
        assert rebuilt['source_kind'] == 'recomputed-history'
        assert rebuilt['forward_tokens'] == work() - before == len(b['history'])
        assert rebuilt['frontier_sha256'] == frontier_digest(model, snapshot) == b['frontier']
        assert model.controller(snapshot) == b['controller']
        assert not manifest.exists()
        assert must_raise(lambda: model.rebuild_materialization(snapshot), InvalidOperation)
    finally:
        removed.rename(manifest)

    return dict(restored=comparisons, sampled_resume_exact=True, host_bytes=saved['host_bytes'],
        host_restore_forward_tokens=saved['host_restore_forward_tokens'],
        reconstruction_tokens=rebuilt['forward_tokens'], reconstruction_seconds=rebuilt['seconds'],
        disk_faults_refused=True, wrong_raw_model_refused=foreign is not None)


def compare_fresh(profile, directory):
    saved = read_json(directory / 'saved.json')
    items = saved['cases'] | {'sampled_continuation': saved['uninterrupted']}
    binary, _, checkpoint, plan = profile['execution']['oracle_command']
    frontiers = fresh_frontiers(binary, checkpoint, plan, directory, [],
        {key: value['history'] for key, value in items.items()}, profile['execution']['GPU'][0])
    assert frontiers == {key: value['frontier'] for key, value in items.items()}


def reconcile_inventory(profile, directory):
    from context_time_travel.backend_registry import load_backend
    from context_time_travel.coordinator import ContextCoordinator
    from context_time_travel.pools import PoolConfig

    saved = read_json(directory / 'saved.json')
    store = directory / 'store'
    config = PoolConfig(gpus=tuple(profile['execution']['GPU']), cache_inventory=True)

    def worker(gpu):
        return BranchingModel(store, load_backend(profile, gpu_id=gpu), profile)

    with closing(ContextCoordinator(store, config, worker)) as coordinator:
        coordinator.ready()
        rows = coordinator.cache_inventory()['entries']
    expected = {item['snapshot']: item['bytes'] for item in saved['cases'].values()}
    assert len(rows) == len(expected)
    assert {row['snapshot']: row['bytes'] for row in rows} == expected
    assert all(row['tier'] == 'disk' and row['model'] == profile['model_contract_id']
        and row['execution'] == profile['execution_profile_id'] for row in rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--foreign-results', type=Path)
    parser.add_argument('--phase', choices=['persist', 'recover'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = args.results.resolve()
    profile = read_json(args.profile)
    if args.phase:
        with closing(BranchingModel.load_backend(profile)) as backend:
            model = BranchingModel(directory / 'store', backend, profile)
            if args.phase == 'persist':
                persist(model, directory)
            else:
                write_json(directory / 'report.json', recover(model, directory, args.foreign_results))
        return

    directory.mkdir()
    command = [sys.executable, str(Path(__file__).resolve()), str(args.profile.resolve()), str(directory)]
    subprocess.run(command + ['--phase', 'persist'], check=True)
    compare_fresh(profile, directory)
    foreign = [] if args.foreign_results is None else ['--foreign-results', str(args.foreign_results.resolve())]
    subprocess.run(command + ['--phase', 'recover', *foreign], check=True)
    report = read_json(directory / 'report.json')
    report['independent_full_history_frontiers'] = 4
    report['disk_inventory_after_restart'] = reconcile_inventory(profile, directory)
    write_json(directory / 'report.json', report)
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
