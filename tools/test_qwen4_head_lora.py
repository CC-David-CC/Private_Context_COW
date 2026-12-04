"""Compare the bounded PCC Qwen4 head update and serving against an independent Torch reference."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError
from tools.gguf_reader import GGUFFile
from test_qwen4_recovery import frontier_digest,must_raise


def tensor_factors(path):
    artifact=GGUFFile(path)
    factors={}
    for tensor in artifact.tensors:
        assert tensor.type_name=='F32'
        data=np.fromfile(path,dtype='<f4',count=tensor.elements,offset=artifact.data_start+tensor.offset)
        factors[tensor.name.rsplit('_',1)[-1]]=torch.from_numpy(data.reshape(tuple(reversed(tensor.shape)))).double()
    return factors['a'],factors['b']


def input_tensor(record):
    return torch.from_numpy(np.fromfile(record['path'],dtype='<f4')).double()


def reference(examples,one,two):
    first,two_steps=(json.loads((path/'result.json').read_bytes()) for path in (one,two))
    a,b=tensor_factors(first['candidate'])
    assert first['steps'][0]['gradients'][0]['l2']==0
    a=a.requires_grad_()
    b=torch.zeros_like(b,requires_grad=True)
    recipe=two_steps['optimizer_checkpoint']['config']
    assert recipe['weight_decay']==0
    optimizer=torch.optim.AdamW([a,b],lr=recipe['learning_rate'],betas=(recipe['beta1'],recipe['beta2']),eps=recipe['epsilon'])
    loss_diff=[];factor_diff=[];gradient_diff=[]
    for i,record in enumerate(two_steps['steps']):
        example=examples[i%len(examples)]
        hidden=input_tensor(example['hidden']); logits=input_tensor(example['logits'])
        target=torch.tensor([example['target']])
        def loss(): return torch.nn.functional.cross_entropy((logits+b@(a@hidden)).unsqueeze(0),target)
        optimizer.zero_grad(set_to_none=True)
        before=loss();before.backward()
        for factor,native in zip((a,b),record['gradients']):
            actual=float(torch.linalg.vector_norm(factor.grad))
            gradient_diff.append(abs(actual-native['l2'])/max(actual,1e-12))
        optimizer.step()
        with torch.no_grad():
            loss_diff.extend((abs(float(before)-record['before']),abs(float(loss())-record['after'])))
            candidate=first['candidate'] if i==0 else two_steps['candidate']
            for expected,native in zip((a,b),tensor_factors(candidate)):
                factor_diff.append(float((expected-native).abs().max()))
    assert max(loss_diff)<=1e-4 and max(gradient_diff)<=2e-3 and max(factor_diff)<=4e-5
    return dict(max_loss_error=max(loss_diff),max_relative_gradient_norm_error=max(gradient_diff),
                max_factor_error=max(factor_diff))


def serving(output,example,base,adapted,two):
    output.mkdir(mode=0o700)
    tokens=example['tokens'];a,b=tensor_factors(two['candidate'])
    expected=input_tensor(example['logits'])+b@(a@input_tensor(example['hidden']))
    with closing(BranchingModel.load_backend(adapted)) as backend:
        model=BranchingModel(output/'store',backend,adapted)
        root=model.create(tokens)
        logits=torch.tensor(model.next_logits(root),dtype=torch.float64)
        assert expected.shape==logits.shape
        difference=(expected-logits).abs()
        maximum=float(difference.max()); rms=float(difference.square().mean().sqrt())
        assert maximum<=1e-4 and int(expected.argmax())==int(logits.argmax())
        assert set(expected.topk(5).indices.tolist())==set(logits.topk(5).indices.tolist())
        assert float((logits-input_tensor(example['logits'])).abs().max())>0
        before=frontier_digest(model,root)
        first=model.feed(root,[123,248044]);second=model.feed(root,[5,88])
        assert first!=second and frontier_digest(model,root)==before
        child=frontier_digest(model,first)
        model.checkpoint(root);model.checkpoint(first);model.checkpoint(second)
    with closing(BranchingModel.load_backend(adapted)) as backend:
        model=BranchingModel(output/'store',backend,adapted)
        assert model.restore_checkpoint(first)['forward_tokens']==0
        assert frontier_digest(model,first)==child
        assert tuple(model.history(first))==tuple(tokens+[123,248044])
    with closing(BranchingModel.load_backend(base)) as backend:
        model=BranchingModel(output/'store',backend,base)
        must_raise(lambda:model.restore_checkpoint(first),IntegrityError)
        root=model.create(tokens)
        assert torch.equal(torch.tensor(model.next_logits(root),dtype=torch.float64),input_tensor(example['logits']))
    binary=adapted['execution']['oracle_command']
    subprocess.run([*binary[:4],str(output/'fresh.f32'),*binary[4:],'--last',*map(str,tokens+[123,248044])],
                   check=True,capture_output=True,timeout=300)
    from tools.pcc_native_training import sha256
    assert sha256(output/'fresh.f32')==child
    return dict(max_attached_logit_error=maximum,rms_attached_logit_error=rms,logits=len(expected),
        strict_prefix_forwards=0,distinct_adapter_contract=True,fresh_sibling_exact=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('features','one_step','two_steps','resumed'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--serving',type=Path,nargs=3,metavar=('HOLDOUT','ADAPTED_PROFILE','OUTPUT'))
    args=parser.parse_args()
    torch.set_num_threads(2)
    data=json.loads(args.features.read_bytes())
    complete=json.loads((args.two_steps/'result.json').read_bytes())
    resumed=json.loads((args.resumed/'result.json').read_bytes())
    for key in ('candidate_sha256','sha256','dataset_sha256','example_cursor','completed_steps'):
        assert complete['optimizer_checkpoint'][key]==resumed['optimizer_checkpoint'][key]
    result=reference(data['examples'],args.one_step,args.two_steps)
    if args.serving:
        holdout,adapted,output=args.serving
        result.update(serving(output,json.loads(holdout.read_bytes())['examples'][0],
            json.loads(Path(data['model_profile']).read_bytes()),json.loads(adapted.read_bytes()),complete))
    print(json.dumps(dict(result,adapter_and_optimizer_resume_exact=True)))


if __name__=='__main__':
    main()
