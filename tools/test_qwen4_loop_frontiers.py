"""Qualify native Loop prefill, cached single-token continuation and cold disk restore."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from test_qwen4_prefill import worker


def require(condition, message):
    if not condition:
        raise ValueError(message)


def emit_row(request, path):
    request('logits ' + json.dumps(str(path)))
    row = path.read_bytes()
    if len(row) != 248320 * 4:
        raise ValueError(f'Incomplete native frontier in {path}')
    return row


def continue_rows(request, suffix, consumed, directory):
    rows = []
    for index, token in enumerate(suffix, 1):
        require(request(f'feed {token}')['consumed'] == consumed + index, f'Incorrect position after append {index}')
        rows.append(emit_row(request, directory / f'append-{index}.f32'))
    return rows


def compare(reference, row_file, tokens, options):
    result = subprocess.run([*reference, row_file, *map(str, tokens), *options],
                            stdout=subprocess.PIPE, text=True)
    if result.returncode not in (0, 1) or not result.stdout.strip():
        raise RuntimeError(f'Torch reference failed before reporting a gate for {row_file}')
    data = json.loads(result.stdout)
    require(data['loop_gate_pass'] == (result.returncode == 0), 'Torch return code disagrees with its report')
    return {key: data[key] for key in ('loop_gate_pass', 'logits', 'nonfinite', 'max_abs', 'rms',
                                       'reference_argmax', 'native_argmax')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'plan', 'worker', 'adapter', 'prefix_ids', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--append', type=int, nargs='+', required=True)
    parser.add_argument('--passes', type=int, choices=(2, 3), default=2)
    parser.add_argument('--coda', choices=('compact', 'universal'), default='universal')
    args = parser.parse_args()
    prefix = [int(word) for word in args.prefix_ids.read_text().split()]
    if not prefix:
        parser.error('Expected a nonempty prefix')
    out = args.output.resolve()
    out.mkdir()
    hot = out / 'uninterrupted'
    hot.mkdir()
    command = [str(args.worker.resolve()), '--qwen4-native', str(args.checkpoint.resolve()), str(args.plan.resolve()),
               str(len(prefix) + len(args.append)), '--loop-adapter', str(args.adapter.resolve()),
               str(args.passes), args.coda]
    root_row, image = hot / 'prefix.f32', out / 'prefix.state'
    with worker(command, hot) as request:
        require(request('feed ' + ' '.join(map(str, prefix)))['consumed'] == len(prefix), 'Incomplete hot prefill')
        root = emit_row(request, root_row)
        image_bytes = request('write ' + json.dumps(str(image)))['bytes']
        require(image_bytes == image.stat().st_size and image_bytes > 0, 'Incomplete disk checkpoint')
        suffix = continue_rows(request, args.append, len(prefix), hot)
        require(request('stats')['forward_tokens'] == len(prefix) + len(suffix), 'Unexpected hot forward count')
    rows = hot / 'rows.f32'
    rows.write_bytes(root + b''.join(suffix))
    reference = [sys.executable, Path(__file__).with_name('test_qwen4_text_reference.py'), args.checkpoint]
    model_options = ['--loop-adapter', str(args.adapter), '--loop-passes', str(args.passes), '--loop-coda', args.coda]
    prefill_ref, cached_ref = out / 'torch-prefill.f32', out / 'torch-cached.f32'
    prefill = compare(reference, root_row, prefix, [*model_options, '--last', '--save-reference', prefill_ref])
    appended = compare(reference, rows, prefix + args.append,
                       [*model_options, '--decode-tail', str(len(suffix)), '--save-reference', cached_ref])
    with cached_ref.open('rb') as stream:
        same_prefill = prefill_ref.read_bytes() == stream.read(len(root))
    accuracy_pass = prefill['loop_gate_pass'] and appended['loop_gate_pass'] and same_prefill
    report = dict(prefix_tokens=len(prefix), appended_tokens=args.append, standalone_prefill=prefill,
                  cached_frontiers=appended, torch_prefill_bytes_equal=same_prefill,
                  accuracy_pass=accuracy_pass, native_rows_sha256=hashlib.sha256(rows.read_bytes()).hexdigest(),
                  cold_restore='pending' if accuracy_pass else 'requires passing accuracy')
    report_path = out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    if not accuracy_pass:
        return 1

    cold = out / 'cold'
    cold.mkdir()
    with worker(command, cold) as request:
        require(request('stats')['forward_tokens'] == 0, 'Cold worker executed prefix forwards')
        paths = (image, args.prefix_ids.resolve(), root_row)
        restored = request('load ' + ' '.join(json.dumps(str(p)) for p in paths))
        require(restored['consumed'] == len(prefix), 'Cold restore returned the wrong prefix length')
        require(emit_row(request, cold / 'prefix.f32') == root, 'Restored prefix logits differ')
        require(request('stats')['forward_tokens'] == 0, 'Cold worker executed prefix forwards')
        require(continue_rows(request, args.append, len(prefix), cold) == suffix, 'Restored continuation logits differ')
        require(request('stats')['forward_tokens'] == len(suffix), 'Unexpected cold continuation work')
    report['cold_restore'] = dict(prefix_forwards=0, continuation_forwards=len(suffix),
                                  disk_bytes=image_bytes, exact_rows=1 + len(suffix))
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
