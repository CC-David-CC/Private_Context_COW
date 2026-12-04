"""Compare fresh serial and layer-major Qwen4 prefill on the native PCC worker."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from qwen4_tokenizer import Qwen4Tokenizer


@contextmanager
def worker(command, directory):
    with (directory/'worker.log').open('w') as log, subprocess.Popen(command, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=1) as proc:
        def receive(status):
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError('Native worker closed its pipe')
            result = json.loads(line)
            if result['status'] != status:
                raise RuntimeError(result)
            return result

        def request(line, status='ok'):
            proc.stdin.write(line + '\n')
            proc.stdin.flush()
            return receive(status)

        receive('ready')
        try:
            yield request
            request('quit', 'closed')
            if proc.wait(timeout=10):
                raise RuntimeError('Native worker failed')
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def evaluate(command, tokens, segments, chunk, directory, vocabulary):
    directory.mkdir()
    with worker(command + ['--prefill-chunk', str(chunk)], directory) as request:
        pos = 0
        started = time.perf_counter()
        for count in segments:
            result = request('feed ' + ' '.join(map(str, tokens[pos:pos+count])))
            expected = [[pos+i, min(chunk,count-i)] for i in range(0,count,chunk)]
            operator = 'serial-prefill' if chunk == 1 else 'layer-prefill'
            if (result['operator'] != operator or result['chunks'] != expected or
                    result['consumed'] != pos+count):
                raise AssertionError('Native prefill receipt differs from the requested schedule')
            pos += count
        path = directory/'frontier.f32'
        request('logits ' + json.dumps(str(path)))
        end = time.perf_counter()
        raw = path.read_bytes()
        if len(raw) != vocabulary*4:
            raise AssertionError('Native worker returned an incomplete logit frontier')
        request('decode 5', 'error')
        state = request('stats')
        if state['consumed'] != len(tokens) or state['forward_tokens'] != len(tokens):
            raise AssertionError('Requested and executed token counts differ')
        return raw, end-started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','model_plan','strata_branch'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--context',type=int,default=4096)
    parser.add_argument('--chunk',type=int,default=32)
    args = parser.parse_args()
    if args.context < 2054 or not 2 <= args.chunk <= args.context:
        parser.error('The test crosses the 2,048-token sparse boundary and requires a multi-token chunk')

    tokenizer = Qwen4Tokenizer(args.checkpoint)
    prompt = tokenizer.chat.render_tokens([
        {'role':'user','content':'Explain the role of a reference count in copy-on-write.'}
    ], enable_thinking=False, add_generation_prompt=True)
    pattern = prompt + [5,123,123,248044,88,1045,248319]
    repetitions = (args.context+len(pattern)-1)//len(pattern)
    tokens = (pattern*repetitions)[:args.context]
    command = [str(args.strata_branch.resolve()), '--qwen4-native', str(args.checkpoint.resolve()),
               str(args.model_plan.resolve()), str(args.context)]
    with tempfile.TemporaryDirectory(prefix='qwen4-prefill-') as scratch:
        base = Path(scratch)
        serial, serial_secs = evaluate(command,tokens,[args.context],1,base/'serial',tokenizer.vocab_size)
        layer, layer_secs = evaluate(command,tokens,[2047,6,args.context-2053],args.chunk,
                                     base/'layer',tokenizer.vocab_size)
        if layer != serial:
            raise AssertionError('Serial and layer-major prefill produced different full-vocabulary logits')
    print(json.dumps(dict(context=args.context, chunk=args.chunk, serial_seconds=serial_secs,
        layer_seconds=layer_secs, logits_sha256=hashlib.sha256(layer).hexdigest(), byte_exact=True)))


if __name__ == '__main__':
    main()
