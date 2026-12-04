"""Capture frozen BF16 Qwen4 head features and register an immutable LoRA candidate."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from context_time_travel.strata_backend import _validate_execution, _validate_model
from tools.pcc_native_training import finalize_candidate, read_optimizer_state, sha256
from tools.qwen4_profile import write_json


TRAIN_PROFILE='qwen4-bf16-head-lora-v1'


def checked_base(path):
    profile=json.loads(path.read_bytes())
    execution=profile['execution']
    command=execution['oracle_command']
    if (profile['backend']!='strata' or profile['model_contract']['architecture']!='qwen4_moe'
            or profile['model_contract']['adapters'] or execution.get('speculative_depth')
            or execution['kv_dtype']!='fp16' or execution.get('indexer_dtype','fp32')!='fp32'
            or execution['state_format']!='qwen4-gdn-qsa-ple-v1' or len(command)!=4
            or command[1:3]!=['--qwen4-logits',profile['model_path']]):
        raise ValueError('Expected the pinned unadapted native Qwen4 text profile')
    with Path(command[3]).open() as stream:
        if stream.readline().split()!=['strata-qwen4-model-v1','bf16']:
            raise ValueError('Qwen4 head training uses BF16 source weights')
    _validate_execution(profile)
    _validate_model(profile)
    return profile


def capture(profile_path, examples_path, output):
    profile_path=profile_path.resolve(strict=True)
    profile=checked_base(profile_path)
    examples=json.loads(examples_path.read_bytes())
    if type(examples) is not list or not 1<=len(examples)<=8:
        raise ValueError('One to eight examples required')
    for example in examples:
        if (type(example) is not dict or set(example)!={'tokens','target'} or type(example['tokens']) is not list
                or not 1<=len(example['tokens'])<=128 or any(type(token) is not int or not 0<=token<248320
                    for token in [*example['tokens'],example['target']])):
            raise ValueError('Examples need a bounded token prefix and one valid target')
    output=output.resolve()
    output.mkdir(mode=0o700)
    command=profile['execution']['oracle_command']
    gpu,=profile['execution']['GPU']
    features=[]
    for i, example in enumerate(examples):
        logits=output/f'{i}-logits.f32'; hidden=output/f'{i}-hidden.f32'
        result=subprocess.run([*command,str(logits),'--last','--head-input',str(hidden),'--gpu',str(gpu),
            *map(str,example['tokens'])],check=True,capture_output=True,text=True,timeout=300)
        record=json.loads(result.stdout)
        if (record['forward_tokens']!=len(example['tokens']) or record['consumed']!=len(example['tokens'])
                or logits.stat().st_size!=248320*4 or hidden.stat().st_size!=2048*4):
            raise ValueError('Frozen Qwen4 forward did not produce its complete head inputs')
        features.append(dict(example,logits=dict(path=str(logits),sha256=sha256(logits)),
            hidden=dict(path=str(hidden),sha256=sha256(hidden))))
    _validate_model(profile)
    write_json(output/'features.json', dict(schema=1,model_profile=str(profile_path),
        model_profile_sha256=sha256(profile_path),model_weights_sha256=profile['model_weights_sha256'],examples=features))
    return dict(features=str(output/'features.json'),examples=len(features),frozen_base_sha256=profile['model_weights_sha256'])


def train(manifest, executable, output, *, steps, learning_rate, budget, parent=None):
    data=json.loads(manifest.read_bytes())
    path=Path(data['model_profile'])
    if data['schema']!=1 or sha256(path)!=data['model_profile_sha256']:
        raise ValueError('Frozen Qwen4 model profile changed since feature capture')
    profile=checked_base(path)
    base=profile['model_weights_sha256']
    if base!=data['model_weights_sha256'] or not math.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError('Expected the original base and a positive finite learning rate')
    output=output.resolve()
    executable=executable.resolve(strict=True)
    request=dict(sequence_profile=TRAIN_PROFILE,mode='lora',rank=8,target='output.weight',optimizer='adamw',
        source_precision='bf16',base_sha256=base,host_budget_bytes=budget,steps=steps,learning_rate=learning_rate,
        optimizer_state_mode='fresh',output_directory=str(output/'native'),examples=data['examples'])
    if parent is not None:
        version=json.loads(parent.read_bytes())
        if (version['schema']!=1 or version['mode']!='lora' or version['base_sha256']!=base
                or version['promoted'] is not False or sha256(version['candidate_path'])!=version['candidate_sha256']):
            raise ValueError('Expected an immutable unpromoted candidate on the same BF16 base')
        state=read_optimizer_state(version['optimizer_state_path'],version['optimizer_state_sha256'])
        if state['model_sha256']!=version['candidate_sha256']:
            raise ValueError('Parent optimizer belongs to different weights')
        request.update(optimizer_state_mode='resume',initial_adapter=version['candidate_path'],
            initial_adapter_sha256=version['candidate_sha256'],initial_optimizer_state=version['optimizer_state_path'],
            initial_optimizer_state_sha256=version['optimizer_state_sha256'],example_cursor=state['example_cursor'])
    output.mkdir(mode=0o700)
    request_path=output/'request-private.json'
    write_json(request_path,request)
    write_json(output/'launch.json',dict(schema=1,executable_sha256=sha256(executable),
        request_sha256=sha256(request_path),feature_manifest_sha256=sha256(manifest),base_sha256=base))
    with (output/'native.log').open('xb') as log:
        result=subprocess.run([executable,'--train',request_path],stdout=subprocess.PIPE,stderr=log,
            check=True,text=True,timeout=75,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
    report=json.loads(result.stdout)
    _validate_model(profile)
    if (report['status']!='MECHANICS_EXECUTED' or report['promoted'] is not False
            or report['candidate']!=str(output/'native'/'adapter.gguf') or len(report['steps'])!=steps):
        raise ValueError('Native Qwen4 job returned an incomplete candidate')
    write_json(output/'result.json',report)
    candidate=finalize_candidate(output/'versions',profile['model_path'],report['candidate'],'lora',report,
        checkpoint_weights_sha256=base)
    return dict(candidate_sha256=candidate['candidate_sha256'],optimizer_state_sha256=candidate['optimizer_state_sha256'],
        completed_steps=candidate['optimizer_completed_steps'],promoted=False,
        version=str(output/'versions'/(candidate['candidate_sha256']+'.json')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest='command',required=True)
    features=modes.add_parser('capture')
    for name in ('model_profile','examples','output'):
        features.add_argument(name,type=Path)
    job=modes.add_parser('train')
    for name in ('features','executable','output'):
        job.add_argument(name,type=Path)
    job.add_argument('--steps',type=int,required=True,choices=range(1,17))
    job.add_argument('--learning-rate',type=float,required=True)
    job.add_argument('--host-budget-mib',type=int,default=384)
    job.add_argument('--parent',type=Path)
    args=parser.parse_args()
    if args.command=='capture': result=capture(args.model_profile,args.examples,args.output)
    else:
        result=train(args.features,args.executable,args.output,steps=args.steps,learning_rate=args.learning_rate,
                     budget=args.host_budget_mib*1024**2,parent=args.parent)
    print(json.dumps(result))


if __name__=='__main__':
    main()
