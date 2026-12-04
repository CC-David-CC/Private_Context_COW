"""Reuse a frozen near-limit FP8 checkpoint across four exact COW continuations."""

import argparse
import json
from pathlib import Path

from test_qwen4_long_context import sha
from test_qwen4_prefill import worker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','plan','binary','saved_prefix','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--capacity',type=int,default=1048576)
    parser.add_argument('--prefill-chunk',type=int,default=32)
    parser.add_argument('--recurrent-graphs',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(mode=0o700)
    prefix=args.saved_prefix.resolve()
    paths=[prefix.with_suffix(suffix) for suffix in ('.state','.ids','.f32')]
    count=len(paths[1].read_text().split())
    if not 8<=args.capacity-count<=512:
        parser.error('Expected a saved prefix with eight to 512 positions remaining')
    command=[args.binary.resolve(),'--qwen4-native',args.checkpoint.resolve(),args.plan.resolve(),str(args.capacity),
             '--prefill-chunk',str(args.prefill_chunk),'--fp8-indexer','--defer-branch-pools']
    if args.recurrent_graphs:
        command.append('--recurrent-graphs')
    state_load='load '+' '.join(json.dumps(str(path)) for path in paths)
    suffixes=((5,123,1045,248044),(88,493,2096,18),(123,924,541,248319),(81,130,12,18))
    expected={}

    def run(label,order):
        output=args.output.resolve()/label
        output.mkdir(mode=0o700)
        with worker(command,output) as request:
            assert request(state_load)['consumed']==count and request('stats')['forward_tokens']==0
            original=request('capture')['handle']
            root={page[0]:page for page in request('pages')['pages']}
            assert root and all(page[3]==2*1024**2 for page in root.values())
            created=[]; result=[]
            for i in order:
                assert request('restore '+str(original))['consumed']==count
                before=request('stats')
                for token in suffixes[i]:
                    request('decode '+str(token))
                output_tokens=[];next_command='generate 4 0'
                for step in range(4):
                    progress=request(next_command,'token')
                    assert progress['consumed']==count+len(suffixes[i])+step+1
                    output_tokens.append(progress['token']);next_command='advance'
                assert request(next_command)['generated']==4
                created.append(request('capture')['handle'])
                frame={page[0]:page for page in request('pages')['pages']}
                shared=root.keys()&frame.keys()
                assert shared and all(frame[p][2]>=2 for p in shared)
                after=request('stats')
                assert after['forward_tokens']-before['forward_tokens']==8
                logits=output/f'branch-{i}.f32'
                request('logits '+json.dumps(str(logits)))
                digest=sha(logits)
                recorded=(digest,output_tokens)
                if i in expected: assert recorded==expected[i]
                else: expected[i]=recorded
                result.append(dict(branch=i,shared_pages=len(shared),copied_pages=after['cow_pages']-before['cow_pages'],
                                   new_forwards=8,logits_sha256=digest))
            request('restore '+str(original))
            root_logits=output/'retained-root.f32'
            request('logits '+json.dumps(str(root_logits)))
            assert sha(root_logits)==sha(paths[2]) and request('stats')['forward_tokens']==32
            for handle in (*created,original):
                request('drop '+str(handle))
            request('reset')
            assert request('stats')['live_bytes']==0
            print(json.dumps(dict(load=label,root_tokens=count,root_pages=len(root),branches=result,
                                  prefix_forwards=0,all_pages_released=True)),flush=True)

    run('initial',range(4))
    run('reordered',reversed(range(4)))


if __name__=='__main__':
    main()
