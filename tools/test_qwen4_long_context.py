"""Exercise progressive native context admission, checkpoint and exact continuation."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import time

from qwen4_tokenizer import Qwen4Tokenizer
from test_qwen4_prefill import worker


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def gpu_memory():
    row=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
    return int(row.splitlines()[0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','plan','binary','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--capacity',type=int,default=1048576)
    parser.add_argument('--feed-count',type=int,default=4096)
    parser.add_argument('--prefill-chunk',type=int,default=32)
    parser.add_argument('--output-budget',type=int,default=512)
    parser.add_argument('--fp8-indexer',action='store_true')
    parser.add_argument('--defer-branch-pools',action='store_true')
    parser.add_argument('--milestone-files',action='store_true')
    parser.add_argument('--resume-prefix',type=Path,help='Stem of a checkpoint written by the same fixture and worker')
    parser.add_argument('--nvfp4-kv',action='store_true')
    args=parser.parse_args()
    if not 128 < args.output_budget < args.capacity or not 1 <= args.prefill_chunk <= args.feed_count:
        parser.error('The context must hold a nonempty prompt, reserved output and a valid prefill chunk')
    args.output.mkdir(mode=0o700)
    out=args.output.resolve()
    for label in ('initial','reopened'):
        (out/label).mkdir(mode=0o700)
    tokenizer=Qwen4Tokenizer(args.checkpoint)
    encode=tokenizer.encode
    opening=encode('<|im_start|>user\nConsult the operations notes below. Retain the three inspection codes.\n',True)
    filler=encode('The common warehouse index covers inventory, bins, loading manifests, scanner records, packaging and repair logs. Each shift verifies the previous register.\n')
    entries=(
        encode('Inspection entry at the start of the archive. The label Orchard uses the code 6839.\n'),
        encode('Inspection entry in the middle of the archive. The label Cape uses the code 7413.\n'),
        encode('Inspection entry near the end of the archive. The label Basin uses the code 2951.\n'),
    )
    prefix_count=args.capacity-args.output_budget
    prompt_close=encode('List the three inspection codes for Orchard, Cape, and Basin, and describe each entry in a sentence.'
                       '<|im_end|>\n<|im_start|>assistant\n',True)
    offsets=(len(opening),prefix_count//2,prefix_count-len(prompt_close)-len(entries[-1])-1)
    tokens=list(opening)
    def fill(target):
        length=target-len(tokens)
        count,remainder=divmod(length,len(filler))
        assert count>=0
        tokens.extend(filler*count+filler[:remainder])
    for offset,entry in zip(offsets,entries):
        fill(offset)
        tokens.extend(entry)
    fill(prefix_count-len(prompt_close)); tokens.extend(prompt_close)
    assert len(tokens)==prefix_count
    ids=out/'prefix.ids'
    ids.write_text(' '.join(map(str,tokens))+'\n')
    state=out/'prefix.state'; frontier=out/'prefix.f32'; terminal=out/'finished.f32'
    checkpoints=set(x for x in (4096,16384,65536,131072,262144,524288) if x<prefix_count)
    checkpoints.add(prefix_count)
    command=[args.binary.resolve(),'--qwen4-native',args.checkpoint.resolve(),args.plan.resolve(),str(args.capacity),
             '--prefill-chunk',str(args.prefill_chunk)]
    if args.fp8_indexer: command.append('--fp8-indexer')
    if args.nvfp4_kv: command.append('--nvfp4-kv')
    if args.defer_branch_pools: command.append('--defer-branch-pools')
    (out/'run-config.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint.resolve()),
        model_plan=str(args.plan.resolve()),model_plan_sha256=sha(args.plan),
        binary=str(args.binary.resolve()),binary_sha256=sha(args.binary),capacity=args.capacity,
        prefill_chunk=args.prefill_chunk,feed_count=args.feed_count,output_budget=args.output_budget,
        fp8_indexer=args.fp8_indexer,nvfp4_kv=args.nvfp4_kv,defer_branch_pools=args.defer_branch_pools),
        sort_keys=True)+'\n')
    baseline=gpu_memory()
    def generate(request, budget):
        output=[]
        timer=time.monotonic()
        next_request=f'generate {budget} 0'
        for i in range(budget):
            progress=request(next_request,'token')
            assert progress['consumed']==prefix_count+i+1
            output.append(progress['token'])
            next_request='advance'
        complete=request(next_request)
        assert complete['generated']==budget and complete['consumed']==prefix_count+budget
        return output,time.monotonic()-timer
    with worker(command,out/'initial') as request:
        started=time.monotonic()
        consumed=0
        if args.resume_prefix:
            resume=args.resume_prefix.resolve(strict=False)
            state_path,ids_path,logit_path=(resume.with_suffix(suffix) for suffix in ('.state','.ids','.f32'))
            restored=list(map(int,ids_path.read_text().split()))
            assert 0 < len(restored) < prefix_count and restored==tokens[:len(restored)]
            loaded=request('load '+' '.join(json.dumps(str(p)) for p in (state_path,ids_path,logit_path)))
            consumed=len(restored)
            assert loaded['consumed']==consumed and request('stats')['forward_tokens']==0
            print(json.dumps(dict(event='resume',consumed=consumed,prefix_forwards=0,frontier_sha256=sha(logit_path))),flush=True)
        resumed=consumed
        for milestone in sorted(mark for mark in checkpoints if mark>consumed):
            while consumed<milestone:
                next_consumed=min(consumed+args.feed_count,milestone)
                before=time.monotonic()
                reply=request('feed '+' '.join(map(str,tokens[consumed:next_consumed])))
                assert reply['consumed']==next_consumed
                assert reply['position'] == consumed
                stats=request('stats')
                assert stats['forward_tokens']==next_consumed-resumed
                print(json.dumps(dict(event='prefill',consumed=next_consumed,new_tokens=next_consumed-consumed,
                    chunk_seconds=time.monotonic()-before,elapsed_seconds=time.monotonic()-started,
                    live_page_bytes=stats['live_bytes'],gpu_mib=gpu_memory(),milestone=next_consumed==milestone)),flush=True)
                consumed=next_consumed
            if args.milestone_files and 16384 <= consumed < prefix_count:
                stage=out/f'prefix-{consumed}'
                durable=stage.with_suffix('.state')
                frontier_stage=stage.with_suffix('.f32')
                token_stage=stage.with_suffix('.ids')
                token_stage.write_text(' '.join(map(str,tokens[:consumed]))+'\n')
                st=time.monotonic()
                assert request('write '+json.dumps(str(durable)))['bytes']==durable.stat().st_size
                request('logits '+json.dumps(str(frontier_stage)))
                print(json.dumps(dict(event='milestone-file',prefix=consumed,bytes=durable.stat().st_size,
                    seconds=time.monotonic()-st,frontier_sha256=sha(frontier_stage))),flush=True)
        before_state=time.monotonic()
        assert request('write '+json.dumps(str(state)))['bytes']==state.stat().st_size
        request('logits '+json.dumps(str(frontier)))
        print(json.dumps(dict(event='checkpoint',bytes=state.stat().st_size,seconds=time.monotonic()-before_state,
            frontier_sha256=sha(frontier),prefix=prefix_count,positions=offsets)),flush=True)
        expected, seconds=generate(request,args.output_budget)
        request('logits '+json.dumps(str(terminal)))
        request('decode 5','error')
        assert request('stats')['consumed']==args.capacity
        (out/'output.ids').write_text(json.dumps(expected)+'\n')
        answer=tokenizer.decode(expected)
        (out/'output.txt').write_text(answer)
        codes={label:bool(re.search(r'(?<![0-9])'+code+r'(?![0-9])',answer))
               for label,code in (('Orchard','6839'),('Cape','7413'),('Basin','2951'))}
        print(json.dumps(dict(event='capacity',cap=args.capacity,consumed=args.capacity,
            generated=args.output_budget,seconds=seconds,excess_rejected=True,retrieved_codes=codes,
            gpu_mib=gpu_memory(),baseline_gpu_mib=baseline)),flush=True)
    with worker(command,out/'reopened') as request:
        start=time.monotonic()
        handle=request('load '+' '.join(json.dumps(str(p)) for p in (state,ids,frontier)))
        assert handle['consumed']==prefix_count
        assert request('stats')['forward_tokens']==0
        restored=time.monotonic()-start
        observed,seconds=generate(request,args.output_budget)
        assert observed==expected
        checkpoint_copy=out/'reopened.f32'
        request('logits '+json.dumps(str(checkpoint_copy)))
        assert sha(checkpoint_copy)==sha(terminal)
        request('decode 5','error')
        assert request('stats')['consumed']==args.capacity
        print(json.dumps(dict(event='complete',cap=args.capacity,restore_seconds=restored,restored_prefix_work=0,
            continuation_seconds=seconds,exact_final_logits=True,exact_token_ids=True,excess_rejected=True)),flush=True)


if __name__=='__main__':
    main()
