"""Four authenticated COW clients continue one deterministic long prefix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import selectors
import signal
import subprocess
import sys
from threading import Barrier
import time
import urllib.error
import urllib.request

from qwen4_tokenizer import Qwen4Tokenizer


@contextmanager
def service(profile, output, key):
    command=[sys.executable,'-m','serve.cow_http','--profile',str(profile),'--store',str(output/'store'),
             '--host','127.0.0.1','--port','0',f'--api-key={key}','--pool-trace-output',str(output/'pool.json')]
    with (output/'worker.log').open('w') as log, subprocess.Popen(command, text=True,stdout=subprocess.PIPE,
              stderr=log,start_new_session=True) as process:
        try:
            with selectors.DefaultSelector() as check:
                check.register(process.stdout,selectors.EVENT_READ)
                if not check.select(300): raise TimeoutError('PCC startup timed out')
            ready=json.loads(process.stdout.readline())
            assert ready['event']=='ready'
            yield f'http://127.0.0.1:{ready["address"][1]}'
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try: process.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    process.terminate(); process.wait(timeout=15)


def make_prompt(tokenizer, length):
    first=tokenizer.encode('Synthetic warehouse journal. The key for Orchard is 6839 and the key for Tulip is 2118.\n')
    filler=tokenizer.encode('One shelf record was checked against the previous ledger before dispatch.\n')
    middle=tokenizer.encode('Mid-journal inspection codes. Cape uses 7413 and Strata uses 4091.\n')
    last=tokenizer.encode('Closing inspection codes. Basin uses 2951 and Copper uses 5027.\n')
    sequence=list(first)
    def fill(target):
        count,remainder=divmod(target-len(sequence),len(filler))
        sequence.extend(filler*count+filler[:remainder])
    fill(length//2); sequence.extend(middle)
    fill(length-len(last)); sequence.extend(last)
    assert len(sequence)==length
    return sequence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--prefix',type=int,default=16384)
    parser.add_argument('--generated',type=int,default=64)
    parser.add_argument('--repeat',type=int,default=1)
    args=parser.parse_args()
    if args.prefix<4096 or args.generated<2 or args.repeat<1: parser.error('Invalid fixture extent')
    args.output.mkdir(mode=0o700)
    out=args.output.resolve()
    profile=json.loads(args.profile.read_text())
    tokenizer=Qwen4Tokenizer(profile['model_path'])
    prefix=make_prompt(tokenizer,args.prefix)
    key=secrets.token_urlsafe(32)
    labels=('Orchard','Cape','Basin','Copper')
    expected_words=('6839','7413','2951','5027')
    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
    with service(args.profile.resolve(),out,key) as endpoint:
        def query(path, body=None, stream=False):
            req=urllib.request.Request(endpoint+path,headers=headers,
                data=None if body is None else json.dumps(body).encode())
            try:
                with urllib.request.urlopen(req,timeout=600) as reply:
                    if not stream: return json.load(reply)
                    terminal=None; observed=[]; first=None
                    for line in reply:
                        event=json.loads(line)
                        if event['event']=='token':
                            if first is None: first=time.monotonic()
                            observed.append(event['token'])
                        if event['event']=='complete': terminal=event
                        if event['event']=='error': raise RuntimeError(event)
                    if terminal is None: raise RuntimeError('PCC client completed without a durable terminal receipt')
                    assert terminal['answer']['tokens']==observed
                    return terminal,first
            except urllib.error.HTTPError as error:
                raise RuntimeError(f'{path} HTTP {error.code}: {error.read().decode()}') from error

        root_started=time.monotonic()
        created=query('/cow/create',dict(branch='warehouse-root',token_ids=prefix,operation_id='prepare-warehouse',stream=False))
        root=query('/cow/head?branch=warehouse-root')
        assert created['answer']['snapshot']==root['tip']
        elapsed=time.monotonic()-root_started
        print(json.dumps(dict(event='root',tokens=len(prefix),seconds=elapsed,
            work=created['answer'].get('counter_deltas',{}))),flush=True)
        for trial in range(args.repeat):
            names=[f'worker-{label.lower()}-{trial}' for label in labels]
            for name in names:
                query('/cow/fork',dict(name=name,snapshot=root['tip']))
            heads=[query('/cow/head?branch='+name) for name in names]
            barrier=Barrier(4)
            def task(index):
                name,label=names[index],labels[index]
                suffix=tokenizer.encode(f'\nQuestion. What is the precise inspection code for {label}?\nAnswer. ')
                barrier.wait(timeout=30)
                started=time.monotonic()
                event,first=query('/cow/generate',dict(branch=name,rendered_token_ids=prefix+suffix,
                    revision=heads[index]['revision'],operation_id=name+'-request',max_tokens=args.generated,stream=True),True)
                answer=event['answer']; generated=answer['tokens']; work=answer['counter_deltas']
                assert generated and first and work['forward_tokens']==len(suffix)+len(generated)
                assert query('/cow/head?branch='+name)['tip']==answer['snapshot']
                text=tokenizer.decode(generated)
                return dict(agent=label,suffix_tokens=len(suffix),output_tokens=len(generated),matched_code=expected_words[index] in text,
                    first_token_seconds=first-started,elapsed_seconds=time.monotonic()-started,work=work,
                    prefix_recomputed=work['forward_tokens']-len(suffix)-len(generated),suffix=suffix,
                    output=generated,answer=text,snapshot=answer['snapshot'])
            with ThreadPoolExecutor(max_workers=4) as pool:
                results=list(pool.map(task,range(4)))
            assert len({row['snapshot'] for row in results})==4
            assert query('/cow/head?branch=warehouse-root')==root
            (out/f'trial-{trial}.json').write_text(json.dumps(results)+'\n')
            print(json.dumps(dict(event='trial',trial=trial+1,clients=4,prefix=len(prefix),retained_root=True,
                matched_codes=sum(row['matched_code'] for row in results),shared_trunk_forwards=len(prefix),
                independent_prefix_forwards=len(prefix)*4,
                clients_data=[{k:v for k,v in row.items() if k not in ('suffix','output','answer','work','snapshot')} for row in results])),flush=True)
        with (out/'status.json').open('w') as report:
            json.dump(query('/cow/status'),report)


if __name__=='__main__':
    main()
