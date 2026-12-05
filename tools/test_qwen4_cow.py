"""Verify real Qwen4 hot forks against separate full-history worker processes."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from test_qwen4_prefill import worker


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def fresh_frontiers(binary, checkpoint, plan, directory, prefix, suffixes, gpu, nvfp4=False, options=()):
    frontiers = {}
    for name,suffix in suffixes.items():
        path = directory/(name+'.oracle.f32')
        ids = prefix+suffix
        command = [binary, '--qwen4-logits', checkpoint, plan, str(path), '--last', '--gpu', str(gpu)]
        command.extend(options)
        if nvfp4:
            command.append('--nvfp4-kv')
        result = subprocess.run([*command, *map(str, ids)],
                                check=True,stdout=subprocess.PIPE,text=True)
        work = json.loads(result.stdout)
        assert work == dict(forward_tokens=len(ids), consumed=len(ids),
                            position_max=len(ids)-1, logits_bytes=248320*4)
        assert path.stat().st_size == work['logits_bytes']
        frontiers[name] = file_digest(path)
    return frontiers


def run_forks(command, directory, prefix, suffixes, fresh):
    with worker(command, directory) as request:
        size = len(prefix)

        def feed(tokens, consumed):
            result = request('feed '+' '.join(map(str,tokens)))
            assert result['consumed'] == consumed

        def capture():
            return request('capture')['handle']

        def audit(handle, name):
            path = directory/(name+'.audit')
            report = request('audit '+str(handle)+' '+json.dumps(str(path)))
            assert report['bytes'] == path.stat().st_size
            return file_digest(path),report

        def restore(handle, consumed):
            before = request('stats')['forward_tokens']
            assert request('restore '+str(handle))['consumed'] == consumed
            assert request('stats')['forward_tokens'] == before

        def compare(name, tokens, consumed, label=''):
            before = request('stats')
            feed(tokens,consumed+len(tokens))
            after = request('stats')
            assert after['forward_tokens']-before['forward_tokens'] == len(tokens)
            path = directory/(name+label+'.f32')
            request('logits '+json.dumps(str(path)))
            assert file_digest(path) == fresh[name], name
            return after['copied_bytes']-before['copied_bytes']

        def pages(report):
            return {row['allocation_id']:row for row in report['regions'] if row['allocation_id']}

        feed(prefix,size)
        before_capture = request('stats')
        root,clone = capture(),capture()
        after_capture = request('stats')
        for counter in ('allocations','live_bytes','copied_bytes','forward_tokens'):
            assert after_capture[counter] == before_capture[counter]
        root_hash,root_audit = audit(root,'root-before')
        clone_hash,clone_audit = audit(clone,'clone-before')
        root_pages,clone_pages = pages(root_audit),pages(clone_audit)
        assert root_hash == clone_hash and root_pages.keys() == clone_pages.keys()
        assert root_pages

        copied_a = compare('a',suffixes['a'],size)
        assert copied_a > 0
        a = capture()
        _,audit_a = audit(a,'a')
        a_pages = pages(audit_a)
        shared_a = root_pages.keys() & a_pages.keys()
        assert shared_a and all(root_pages[i]['filled_prefix_bytes'] == root_pages[i]['bytes'] for i in shared_a)
        assert all(a_pages[i]['owners'] >= 2 for i in shared_a)

        restore(root,size)
        copied_b = compare('b',suffixes['b'],size)
        assert copied_b > 0
        b = capture()
        _,audit_b = audit(b,'b')
        b_pages = pages(audit_b)
        assert root_pages.keys() & b_pages.keys() == shared_a
        assert all(b_pages[i]['owners'] >= 3 for i in shared_a)

        restore(a,size+len(suffixes['a']))
        compare('nested',suffixes['nested'][len(suffixes['a']):],size+len(suffixes['a']))
        restore(root,size)
        compare('b',suffixes['b'],size,'-reordered')
        restore(clone,size)
        compare('a',suffixes['a'],size,'-reordered')
        restore(root,size)
        compare('root',suffixes['root'],size)
        assert audit(root,'root-after')[0] == root_hash
        assert audit(clone,'clone-after')[0] == clone_hash

        before = request('stats')
        request('restore 99999999','error')
        after = request('stats')
        assert (after['consumed'],after['forward_tokens']) == (before['consumed'],before['forward_tokens'])
        for handle in (b,a,clone,root):
            request('drop '+str(handle))
        request('reset')
        end = request('stats')
        assert end['live_bytes'] == end['handle_live_entries'] == end['snapshot_live_images'] == 0
        return dict(prefix_tokens=size, root_physical_pages=len(root_pages), shared_pages=len(shared_a),
                    allocation_page_bytes=root_audit['allocation_page_bytes'],
                    copied_bytes_a=copied_a,copied_bytes_b=copied_b, compared_frontiers=6,
                    prefix_forward_work=0,root_unchanged=True,live_bytes_after_release=end['live_bytes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','model_plan','strata_branch','results'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--prefix',type=int)
    parser.add_argument('--nvfp4-kv',action='store_true')
    parser.add_argument('--loop-adapter', type=Path)
    parser.add_argument('--loop-passes', type=int, choices=(2, 3), default=2)
    parser.add_argument('--loop-coda', choices=('universal', 'compact'), default='universal')
    args = parser.parse_args()
    if args.loop_adapter and args.nvfp4_kv:
        parser.error('Loop uses FP16 K/V')
    loop = (['--loop-adapter', str(args.loop_adapter.resolve(strict=True)), str(args.loop_passes),
             args.loop_coda] if args.loop_adapter else [])
    checkpoint, plan, binary = map(str,(args.checkpoint.resolve(),args.model_plan.resolve(),args.strata_branch.resolve()))
    directory = args.results.resolve()
    directory.mkdir()
    count = args.prefix if args.prefix is not None else (8197 if args.nvfp4_kv else 2051)
    if count < 1:
        parser.error('The fixture needs a nonempty prefix')
    pattern = [5,123,123,248044,88,248044,1045,248319,2096,400,493]
    prefix = (pattern*((count+len(pattern)-1)//len(pattern)))[:count]
    a = [924,541,18,248044]
    suffixes = dict(a=a,b=[180,5,29484,350,55],nested=a+[1045,123],root=[70])
    if loop:
        suffixes['b'][0] = 248069
    frontiers = fresh_frontiers(binary, checkpoint, plan, directory, prefix, suffixes,
                                args.gpu, args.nvfp4_kv, loop)
    capacity = str(max(4096, count + max(map(len, suffixes.values()))))
    command = [binary,'--qwen4-native',checkpoint,plan,capacity,'--prefill-chunk', '1' if loop else '32',
               '--gpu',str(args.gpu), *loop]
    if args.nvfp4_kv:
        command.append('--nvfp4-kv')
    report = run_forks(command,directory,prefix,suffixes,frontiers)
    if loop:
        report.update(passes=args.loop_passes, coda=args.loop_coda)
    encoded = json.dumps(report)
    (directory/'report.json').write_text(encoded+'\n')
    print(encoded)


if __name__ == '__main__':
    main()
