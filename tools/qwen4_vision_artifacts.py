"""Build the native still-image projector, vocabulary metadata, and PCC encoder config."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from qwen4_checkpoint import Qwen4Checkpoint
from qwen4_profile import file_sha, write_json


def checkpoint_view(snapshot, view, config, overrides=None):
    view.mkdir()
    overrides = {} if overrides is None else overrides
    for item in snapshot.iterdir():
        if item.name != 'config.json' and item.name not in overrides:
            (view / item.name).symlink_to(item, target_is_directory=item.is_dir())
    for name, item in overrides.items():
        (view / name).symlink_to(item)
    (view / 'config.json').write_text(json.dumps(config) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'llama_source', 'strata_vision', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--use-gpu', action='store_true')
    args = parser.parse_args()
    snapshot, llama, encoder = (path.resolve(strict=True) for path in
        (args.checkpoint, args.llama_source, args.strata_vision))
    converter = llama / 'convert_hf_to_gguf.py'
    if args.threads < 1 or not encoder.is_file() or not os.access(encoder, os.X_OK) or not converter.is_file():
        parser.error('Expected a positive thread count, the native encoder, and its pinned llama.cpp source')
    model = Qwen4Checkpoint(snapshot)
    config = json.loads((snapshot / 'config.json').read_text())
    if config.get('architectures') != ['Qwen4MoeForConditionalGeneration']:
        parser.error('Unsupported Qwen4 source architecture')
    # The pinned converter registers this shared Qwen3-VL tower under Qwen4Exp.
    # Restrict the alias to the temporary view of the checked official snapshot.
    config['architectures'] = ['Qwen4ExpForConditionalGeneration']
    compat_dir = snapshot / 'tokenizer-compat'
    compat = {name: (compat_dir / name).resolve(strict=True) for name in
        ('tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json', 'chat_template.jinja')}

    output = args.output.resolve()
    output.mkdir(mode=0o700)
    projector = output / 'qwen4-vision-f32.gguf'
    vocabulary = output / 'qwen4-vocabulary.gguf'
    environment = dict(os.environ, HF_HUB_OFFLINE='1')
    pythonpath = str(llama / 'gguf-py')
    if environment.get('PYTHONPATH'):
        pythonpath += os.pathsep + environment['PYTHONPATH']
    environment['PYTHONPATH'] = pythonpath
    with tempfile.TemporaryDirectory(prefix='.converter-', dir=output) as directory:
        scratch = Path(directory)
        source_view, vocab_view = scratch / 'projector', scratch / 'vocabulary'
        checkpoint_view(snapshot, source_view, config)
        checkpoint_view(snapshot, vocab_view, config, compat)
        subprocess.run([sys.executable, converter, source_view, '--mmproj',
            '--outtype', 'f32', '--outfile', scratch / projector.name], env=environment, check=True)
        subprocess.run([sys.executable, converter, vocab_view, '--vocab-only',
            '--outfile', scratch / vocabulary.name], env=environment, check=True)
        (scratch / projector.name).rename(projector)
        (scratch / vocabulary.name).rename(vocabulary)
    files = {str(path): file_sha(path) for path in (encoder, projector, vocabulary)}
    write_json(output / 'encoder.json', dict(schema=1, executable=str(encoder), projector=str(projector),
        encoder_model=str(vocabulary), embedding_width=model.geometry.hidden, pinned_sha256=files,
        original_bytes_limit=64 * 1024**2, max_rows=1024, min_rows=64,
        threads=args.threads, use_gpu=args.use_gpu, flash_attn='off'))


if __name__ == '__main__':
    main()
