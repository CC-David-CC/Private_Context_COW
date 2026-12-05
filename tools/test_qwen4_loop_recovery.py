"""Exercise real dual-coda PCC forks across the closing token and a cold worker restart."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import signal
import subprocess

from context_time_travel.real import BranchingModel
from test_qwen4_cow import file_digest
from test_qwen4_recovery import frontier_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_bytes())
    execution = profile['execution']
    loop = execution['loop_adapter']
    out = args.output.resolve()
    out.mkdir()
    prefix = [5, 123, 88, 400] * 16 + [5, 123, 7]
    siblings = {'closed': [248069, 400], 'open': [88, 400]}
    store = out / 'store'
    cases = {}
    with closing(BranchingModel.load_backend(profile)) as backend:
        model = BranchingModel(store, backend, profile)
        pid = backend.process.pid
        root = model.create(prefix)
        root_logits = frontier_digest(model, root)
        root_image = model.cache[root].blob
        pages = backend.audit(root_image)
        model.checkpoint(root)
        root_disk_restores = 0
        base_work = backend.work_counters()['forward_tokens']
        assert base_work == len(prefix)
        for name, ids in siblings.items():
            if root not in model.cache:
                assert model.restore_checkpoint(root)['forward_tokens'] == 0
                root_disk_restores += 1
            fork = model.feed(root, ids)
            fork = model.start_generation(fork, {'temperature': 1., 'allowed': [5, 22, 88, 123],
                                                  'eos_tokens': []}, 'dual-coda-sampled-v1')
            frontier = frontier_digest(model, fork)
            files = model.checkpoint(fork)
            continued = model.generate(fork, 3)
            cases[name] = dict(snapshot=fork, frontier=frontier, continuation=list(continued.accepted_tokens),
                               final=frontier_digest(model, continued.snapshot_id),
                               controller=model.controller(continued.snapshot_id),
                               disk_bytes=files['payload_path'].stat().st_size)
        hot_work = backend.work_counters()['forward_tokens'] - base_work
        assert hot_work == sum(map(len, siblings.values())) + 3 * len(siblings)
        if root not in model.cache:
            assert model.restore_checkpoint(root)['forward_tokens'] == 0
            root_disk_restores += 1
        assert frontier_digest(model, root) == root_logits
        assert backend.audit(root_image)['sha256'] == pages['sha256']
        backend.process.kill()
        assert backend.process.wait(timeout=15) == -signal.SIGKILL

    with closing(BranchingModel.load_backend(profile)) as backend:
        model = BranchingModel(store, backend, profile)
        cold_pid = backend.process.pid
        assert cold_pid != pid
        restore_work = 0
        for name in reversed(siblings):
            item = cases[name]
            before = backend.work_counters()['forward_tokens']
            restored = model.restore_checkpoint(item['snapshot'])
            assert restored['consumed'] == len(prefix) + len(siblings[name])
            assert item['frontier'] == frontier_digest(model, item['snapshot'])
            work = backend.work_counters()['forward_tokens'] - before
            assert restored['forward_tokens'] == work == 0
            restore_work += work
            cont = model.generate(item['snapshot'], 3)
            assert list(cont.accepted_tokens) == item['continuation']
            assert frontier_digest(model, cont.snapshot_id) == item['final']
            assert model.controller(cont.snapshot_id) == item['controller']
            assert backend.work_counters()['forward_tokens'] - before == 3

    for name, ids in siblings.items():
        item = cases[name]
        for phase, suffix in [('frontier', []), ('final', item['continuation'])]:
            command = execution['oracle_command']
            path = out / f'{name}-{phase}.f32'
            tokens = prefix + ids + suffix
            work = json.loads(subprocess.check_output(
                [*command[:4], str(path), *command[4:], '--last', *map(str, tokens)], text=True))
            assert work['forward_tokens'] == len(tokens) and path.stat().st_size == 248320 * 4
            assert file_digest(path) == item[phase]

    report = dict(checkpoint=Path(profile['model_path']).name, passes=loop['passes'], coda=loop['coda'],
                  prefix_tokens=len(prefix), hot_suffix_forwards=hot_work, restore_forwards=restore_work,
                  root_disk_restores=root_disk_restores, fresh_workers=[pid, cold_pid], cases=cases)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
