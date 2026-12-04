"""Verify restart, stale revisions, cancellation and bounded host admission on a prior 16K HTTP campaign."""
import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
from threading import Event, Thread
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from context_time_travel.coordinator import ContextCoordinator
from context_time_travel.pools import PoolConfig, PoolFull, PoolTransitionTrace
from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError
from context_time_travel.strata_backend import StrataBackend
from serve.cow_adapter import CowAdapter
from serve.cow_http import make_server
from test_qwen4_recovery import frontier_digest, must_raise
from qwen4_tokenizer import Qwen4Tokenizer


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('profile','earlier','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    scope=args.output.resolve()
    scope.mkdir(mode=0o700)
    store=scope/'store'
    def copy_file(source,destination):
        if str(source).endswith('.state'):
            os.link(source,destination)
            return destination
        return shutil.copy2(source,destination)
    shutil.copytree(args.earlier/'store',store,copy_function=copy_file)
    profile=json.loads(args.profile.read_text())
    key=secrets.token_urlsafe(32)
    trace=PoolTransitionTrace('16k-pressure')
    budgets=PoolConfig(gpus=(0,),ram_bytes=2*1024**3,disk_bytes=128*1024**3,min_available_bytes=8*1024**3)
    context=ContextCoordinator(store,budgets,lambda gpu:BranchingModel(store,StrataBackend(profile,gpu_id=gpu),profile),
                               transition_trace=trace)
    class Capture(CowAdapter):
        def generate(self,*args,**kwargs):
            self.last=super().generate(*args,**kwargs)
            return self.last
    try:
        context.ready()
        model=context._workers[0]['model']
        prefill_started=Event()
        native_consume=model.backend.consume
        def observe_prefill(lease,ids):
            if len(ids)>=256:
                prefill_started.set()
            return native_consume(lease,ids)
        model.backend.consume=observe_prefill
        adapter=Capture(context)
        with make_server(adapter,api_key=key) as server:
            thread=Thread(target=server.serve_forever,daemon=True)
            thread.start()
            url=f'http://127.0.0.1:{server.server_port}'
            def call(route,body=None):
                request=Request(url+route,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},
                                data=None if body is None else json.dumps(body).encode())
                try:
                    with urlopen(request,timeout=180) as response:
                        if response.headers.get('Content-Type')=='application/x-ndjson':
                            return response.status,[json.loads(line) for line in response]
                        return response.status,json.load(response)
                except HTTPError as error:
                    return error.code,json.load(error)
            def ok(route,body=None):
                status,content=call(route,body)
                if status!=200:raise RuntimeError(f'{route} returned {status}: {content}')
                return content
            try:
                root=ok('/cow/head?branch=warehouse-root'); snap=root['tip']
                prefix=list(model.history(snap)); assert len(prefix)==16384
                good=ok('/cow/fork',dict(name='pressure-probe',snapshot=snap))
                head=ok('/cow/head?branch=pressure-probe')
                assert good['tip']==head['tip']==snap
                tokenizer=Qwen4Tokenizer(profile['model_path'])
                suffix=tokenizer.encode('\nQuestion. What is the precise inspection code for Copper?\nAnswer. ')
                request=dict(branch='pressure-probe',revision=head['revision'],rendered_token_ids=prefix+suffix,
                             max_tokens=64,stream=False)
                forwards=lambda:model.backend.work_counters()['forward_tokens']
                first=forwards()
                status,_=call('/cow/generate',dict(request,revision=head['revision']+1,operation_id='stale-pressure'))
                assert status in (400,409) and forwards()==first
                excess=prefix+[5]*(profile['execution']['capacity']-len(prefix))
                status,_=call('/cow/generate',dict(request,rendered_token_ids=excess,operation_id='capacity-pressure'))
                assert status in (400,409) and forwards()==first
                must_raise(lambda:context.pool.reserve(budgets.ram_bytes+1),PoolFull)
                assert ok('/cow/head?branch=pressure-probe')==head
                print(json.dumps(dict(event='refusals',stale=True,capacity=True,ram=True,forwards=0)),flush=True)

                operation='cancel-pressure-prefill'
                cancelled=dict(request,rendered_token_ids=prefix+[5]*8192,max_tokens=64,operation_id=operation,stream=True)
                with ThreadPoolExecutor(max_workers=1) as client:
                    future=client.submit(call,'/cow/generate',cancelled)
                    if not prefill_started.wait(30):
                        if future.done():raise AssertionError(f'Prefill ended before work: {future.result()}')
                        raise AssertionError('Long prefill never became active')
                    assert any(event['event']=='request_source_acquired' and event.get('operation_id')==operation
                               for event in trace.snapshot()['events'])
                    time.sleep(1)
                    timing=ok('/cow/cancel',dict(operation_id=operation))
                    assert timing['active'] and timing['cancel_requested']
                    future.result(timeout=90)
                handle=adapter.last
                must_raise(lambda:handle.durable.result(30),CancelledError)
                cancelled_forwards=forwards()-first
                assert ok('/cow/head?branch=pressure-probe')==head
                print(json.dumps(dict(event='cancel',discarded_forwards=cancelled_forwards,branch_tip_unchanged=True)),flush=True)
                assert 0<cancelled_forwards<8192, f'Cancelled prefill forwarded {cancelled_forwards}/8192 tokens'
                finished=ok('/cow/generate',dict(request,operation_id='after-pressure'))
                answer=finished['answer']; out=answer['tokens']
                reference=next(row for row in json.loads((args.earlier/'trial-0.json').read_text()) if row['agent']=='Copper')
                assert out==reference['output'] and answer['counter_deltas']['forward_tokens']==80
                assert ok('/cow/head?branch=warehouse-root')==root
                status=ok('/cow/status')
                assert status['ram']['resident_bytes']<=budgets.ram_bytes
                report=dict(prefix=len(prefix),cancelled_prefix_new_forwards=cancelled_forwards,
                            retry_new_forwards=80,output_tokens=len(out),stale_and_cap_refused=True,
                            RAM_budget_bytes=budgets.ram_bytes,original_root_retained=True)
                print(json.dumps(report),flush=True)
            finally:
                server.shutdown();thread.join(5)
    finally:
        context.close()

    with closing(BranchingModel.load_backend(profile)) as backend:
        model=BranchingModel(store,backend,profile)
        target=answer['snapshot']
        restored=model.restore_checkpoint(target)
        assert restored['forward_tokens']==0
        before=frontier_digest(model,target)
        path=model.checkpoint_directory/(target+'.json'); parked=scope/'retained-manifest.json'
        path.rename(parked)
        try:
            model.cache.pop(target,None)
            must_raise(lambda:model.restore_checkpoint(target),IntegrityError)
            assert backend.work_counters()['forward_tokens']==0
            rebuilt=model.rebuild_materialization(target)
            assert rebuilt['forward_tokens']==len(model.history(target))
            assert frontier_digest(model,target)==before
            model.checkpoint(target)
        finally:
            if not path.exists():parked.rename(path)
    print(json.dumps(dict(rebuild_forwards=rebuilt['forward_tokens'],exact_logits=True,strict_restore_forwards=0)),flush=True)


if __name__=='__main__':
    main()
