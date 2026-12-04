"""Time the native consumed worker using the same token IDs for every arm."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from qwen4_tokenizer import Qwen4Tokenizer
from test_qwen4_prefill import worker


def execute(request, ids, budget):
    request('reset')
    started = time.monotonic()
    assert request('feed ' + ' '.join(map(str, ids)))['consumed'] == len(ids)
    fed = time.monotonic()
    command = f'generate {budget} 0'
    observed = []
    arrivals = []
    for i in range(budget):
        reply = request(command, 'token')
        arrivals.append(time.monotonic())
        assert reply['consumed'] == len(ids) + i + 1
        observed.append(reply['token'])
        command = 'advance'
    receipt = request(command)
    completed = time.monotonic()
    assert receipt['generated'] == budget
    assert receipt['consumed'] == len(ids) + budget
    output_sha = hashlib.sha256(json.dumps(observed).encode()).hexdigest()
    return dict(prompt_tokens=len(ids), generated_tokens=budget, prefill_seconds=fed-started,
                ttft_ms=1000*(arrivals[0]-started), decode_tps=(budget-1)/(arrivals[-1]-arrivals[0]),
                e2e_tps=budget/(completed-started), tokens_after_first=budget-1,
                median_intertoken_ms=1000*statistics.median(b-a for a,b in zip(arrivals,arrivals[1:])),
                operator=receipt['operator'], accepted=receipt.get('chunks'),
                offered=receipt.get('offered_draft_tokens'), verified=receipt.get('verified_target_tokens'),
                output_sha256=output_sha, eos_count=sum(token in (248044,248046) for token in observed))


def prompts(tokenizer):
    templates = (
        'Write a comprehensive tutorial about how a freight rail network works. Use detailed sections and examples.\n',
        'Write a comprehensive guide to designing a rainwater collection system for a large community garden.\n',
        'Write a long opening chapter about an archivist exploring an abandoned observatory. Include dialogue.\n',
        'Write a long and detailed guide to restoring a historic mechanical clock. Cover every stage with examples.\n',
        'Write a long chapter about a crew exploring an unfamiliar archipelago. Describe their first three discoveries.\n',
    )
    return [[5, *tokenizer.encode(prompt)] for prompt in templates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('plan',type=Path)
    parser.add_argument('binary',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--depth', type=int, choices=range(5), default=0)
    parser.add_argument('--nvfp4', action='store_true')
    parser.add_argument('--recurrent-graphs', action='store_true')
    args=parser.parse_args()
    args.output.mkdir(mode=0o700)
    all_ids=prompts(Qwen4Tokenizer(args.checkpoint))
    (args.output/'prompts.json').write_text(json.dumps(all_ids)+'\n')
    command = [args.binary,'--qwen4-native',args.checkpoint,args.plan,'4096','--prefill-chunk','32']
    if args.depth:
        command.extend(['--mtp-depth',str(args.depth)])
    if args.nvfp4:
        command.append('--nvfp4-kv')
    if args.recurrent_graphs:
        command.append('--recurrent-graphs')
    with worker(command,args.output) as request:
        execute(request, all_ids[0], 32)
        samples=[]
        for trial, ids in enumerate(all_ids,1):
            result=execute(request, ids, 512)
            samples.append(result)
            print(json.dumps(dict(trial=trial,**result)),flush=True)
        print(json.dumps({key:statistics.median(row[key] for row in samples)
                          for key in ('decode_tps','e2e_tps','ttft_ms','prefill_seconds')}),flush=True)


if __name__=='__main__':
    main()
