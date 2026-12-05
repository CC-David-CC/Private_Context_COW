"""Build a local PCC execution profile for the official Qwen4 text checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from qwen4_checkpoint import DUAL_CODA_SHA256, IDENTITY_FILES, Qwen4Checkpoint


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def record(path):
    before = path.stat()
    hashed = file_sha(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f'File changed while hashing: {path}')
    return dict(bytes=after.st_size, mtime_ns=after.st_mtime_ns, ctime_ns=after.st_ctime_ns, sha256=hashed)


def write_json(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'model_plan', 'strata_branch', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--capacity', type=int, default=4096)
    parser.add_argument('--prefill-chunk', type=int, default=1)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--reasoning-effort', choices=('off', 'low', 'high', 'xhigh'), default='off')
    parser.add_argument('--defer-branch-pools', action='store_true', help='Let branch pages own attention cache allocations')
    parser.add_argument('--durable-token-stream', action='store_true',
                        help='Save each direct Python stream boundary before yielding it')
    parser.add_argument('--fp8-indexer', action='store_true', help='Use unscaled E4M3 for QSA indexer queries and pooled keys')
    parser.add_argument('--nvfp4-kv', action='store_true', help='Use Blackwell NVFP4 attention K/V')
    parser.add_argument('--recurrent-graphs', action='store_true', help='Capture recurrent segments for direct CUDA text decode')
    parser.add_argument('--images', action='store_true', help='Pin the explicit image input and restore protocol')
    parser.add_argument('--videos', action='store_true', help='Enable two-frame MP4 input on the image profile')
    parser.add_argument('--head-lora', type=Path, help='Attach an approved BF16 Qwen4 output-head adapter')
    parser.add_argument('--loop-adapter', type=Path, help='Use the released Strata dual-coda adapter')
    parser.add_argument('--loop-passes', type=int, choices=(2, 3))
    parser.add_argument('--loop-coda', choices=('universal', 'compact'))
    parser.add_argument('--mtp-depth', type=int, choices=range(1, 5), help='Pin greedy MTP verification depth')
    parser.add_argument('--revision', required=True)
    args = parser.parse_args()
    if not args.loop_adapter and (args.loop_coda or args.loop_passes):
        parser.error('--loop-coda and --loop-passes require --loop-adapter')
    if args.loop_adapter and (args.reasoning_effort == 'off' or args.prefill_chunk != 1
            or args.images or args.head_lora or args.recurrent_graphs
            or args.nvfp4_kv or args.fp8_indexer):
        parser.error('Loop requires thinking enabled, serial text and the base cache formats')
    if not 1 <= args.prefill_chunk <= args.capacity:
        parser.error('--prefill-chunk must be within the context capacity')
    if args.videos and not args.images:
        parser.error('--videos requires --images')
    if args.recurrent_graphs and (args.images or args.mtp_depth):
        parser.error('--recurrent-graphs requires text without MTP')
    if args.images and (args.mtp_depth or args.nvfp4_kv or args.fp8_indexer):
        parser.error('MTP and compressed cache profiles currently support native text input')
    if args.head_lora and (args.images or args.mtp_depth or args.nvfp4_kv or args.fp8_indexer):
        parser.error('Qwen4 head LoRA requires the BF16 text profile with the base cache formats')
    if args.head_lora and (args.images or args.mtp_depth or args.nvfp4_kv or args.fp8_indexer):
        parser.error('Head LoRA uses the BF16 base text operators')
    root = Path(__file__).resolve().parents[1]
    checkpoint = args.checkpoint.resolve(strict=True)
    plan = args.model_plan.resolve(strict=True)
    binary = args.strata_branch.resolve(strict=True)
    output = args.output.resolve()
    receipt = output.with_suffix('.model-hashes.json')
    if output == receipt or output.exists() or receipt.exists():
        raise ValueError('Profile output and model hash receipt require fresh paths')
    model = Qwen4Checkpoint(checkpoint)
    if args.gpu < 0 or not 0 < args.capacity <= model.geometry.context:
        raise ValueError('Invalid GPU ordinal or model context capacity')
    with plan.open(encoding='utf-8') as stream:
        if stream.readline().split() != ['strata-qwen4-model-v1', model.precision]:
            raise ValueError('Model plan precision differs from the source checkpoint')
        if args.mtp_depth:
            placements = {line.split()[1] for line in stream if line.startswith('mtp/')}
            if placements != {'device'}:
                raise ValueError('MTP profiles require a model plan written with --mtp-device')

    metadata = set(IDENTITY_FILES) | {'model.safetensors.index.json'}
    files = {checkpoint/name for name in metadata} | {tensor.path for tensor in model.source_tensors.values()}
    model_files = {str(path): record(path) for path in sorted(files)}
    weights = digest({name: dict(bytes=item['bytes'],sha256=item['sha256']) for name,item in model_files.items()})
    tokens = json.loads((checkpoint/'generation_config.json').read_text())['eos_token_id']
    architecture = json.loads((checkpoint/'config.json').read_text())['text_config']
    build = dict(revision=args.revision, sha256={str(path): file_sha(path) for path in (binary,plan)})
    runtime = ('serve/cow_http.py', 'serve/cow_qwen4_prompt.py', 'serve/cow_prompt_encoder.py',
               'serve/cow_text_adapter.py', 'serve/cow_grammar.py', 'serve/cow_grammar_disk.py',
               'tools/qwen4_tokenizer.py', 'tools/safetensors_source.py',
               *(f'experimental/branching_context/src/context_time_travel/{name}.py' for name in (
                   'strata_backend', 'real', 'capabilities', 'execution_receipt', 'grammar_first',
                   'thinking_grammar', 'coordinator')))
    build['selected_runtime_source_closure'] = dict(source_commit=args.revision,
        files_sha256={name: file_sha(root/name) for name in runtime})
    command = [str(binary),'--qwen4-native',str(checkpoint),str(plan),str(args.capacity)]
    if args.prefill_chunk > 1:
        command += ['--prefill-chunk',str(args.prefill_chunk)]
    if args.images:
        command.append('--vision')
    if args.mtp_depth:
        command.extend(['--mtp-depth', str(args.mtp_depth)])
    execution = dict(sut_command=command,
        oracle_command=[str(binary),'--qwen4-logits',str(checkpoint),str(plan)],
        capacity=args.capacity, GPU=[args.gpu], kv_dtype='fp16', prefill_chunk=args.prefill_chunk,
        prefill_operator='serial-prefill' if args.prefill_chunk == 1 else 'layer-prefill', generated_operator='direct-decode',
        state_format='qwen4-gdn-qsa-ple-v1',
        rotary_table='fp32-device',
        resume_contract='identical-direct-operators-v1', native_request_protocol='consumed-greedy-ack-v1',
        selected_token_protocol='consumed-selected-receipt-v1', grammar_selection_protocol='finite-mask-argmax-v1',
        sampling_protocol='full-vocab-adaptive-p-u53-v7', eos_tokens=tokens,
        text_template_kwargs=dict(enable_thinking=args.reasoning_effort != 'off',
            reasoning_effort=args.reasoning_effort, preserve_thinking=True), environment={k:v for k,v in os.environ.items()
            if k.startswith(('STRATA_', 'CUDA_', 'NVIDIA_', 'GGML_'))})
    contract = dict(weights_sha256=weights, architecture='qwen4_moe', positions='absolute-zero-based',
        rope_base=str(architecture['rope_parameters']['rope_theta']), yarn='model-default',
        tokenizer_identity=weights, template_identity='exact-token-ids/no-template',
        input_kind='token_ids', adapters=[], attention='causal-qsa-indexed', state_kind='qwen4-gdn-qsa-ple-v1')
    if args.mtp_depth:
        execution.update(state_format='qwen4-gdn-qsa-ple-mtp-v1',
            speculative_operator='mtp-verified-decode', speculative_depth=args.mtp_depth)
        contract['state_kind'] = execution['state_format']
    if args.images:
        execution.update(state_format='qwen4-gdn-qsa-ple-mrope-v1',
            resume_contract='identical-mixed-native-operators-v1',
            vision_protocol='explicit-image-rows-mrope-v3', embedding_width=model.geometry.hidden)
        contract.update(positions='qwen-image-grid-mrope-v1', input_kind='canonical-mixed-spans-v1',
            state_kind=execution['state_format'])
        for name in ('cow_vision', 'cow_vision_encoder', 'cow_vision_preparer'):
            path = f'serve/{name}.py'
            build['selected_runtime_source_closure']['files_sha256'][path] = file_sha(root/path)
        for name in ('input_spans', 'input_schedule_projection', 'vision_artifacts', 'vision_execution'):
            path = f'experimental/branching_context/src/context_time_travel/{name}.py'
            build['selected_runtime_source_closure']['files_sha256'][path] = file_sha(root/path)
    if args.videos:
        from serve.cow_vision import VIDEO_PROTOCOL
        execution['video_protocol']=VIDEO_PROTOCOL
    if args.nvfp4_kv:
        command.append('--nvfp4-kv')
        execution['oracle_command'].append('--nvfp4-kv')
        execution['kv_dtype'] = 'nvfp4'
        execution['state_format'] = execution['state_format'].removesuffix('-v1') + '-nvfp4-v1'
        contract['state_kind'] = execution['state_format']
    if args.fp8_indexer:
        command.append('--fp8-indexer')
        execution['oracle_command'].append('--fp8-indexer')
        execution['indexer_dtype'] = 'fp8'
        execution['state_format'] = execution['state_format'].removesuffix('-v1') + '-fp8-indexer-v1'
        contract['state_kind'] = execution['state_format']
    if args.defer_branch_pools:
        command.append('--defer-branch-pools')
        execution['defer_branch_pools'] = True
    if args.recurrent_graphs:
        command.append('--recurrent-graphs')
        execution['oracle_command'].append('--recurrent-graphs')
        execution['recurrent_graphs'] = True
    if args.durable_token_stream:
        execution['durable_token_stream'] = True
    if args.loop_adapter:
        adapter = args.loop_adapter.resolve(strict=True)
        if file_sha(adapter) != DUAL_CODA_SHA256:
            parser.error('Loop adapter differs from the pinned dual-coda artifact')
        passes, coda = args.loop_passes or 2, args.loop_coda or 'universal'
        build['sha256'][str(adapter)] = DUAL_CODA_SHA256
        options = ['--loop-adapter', str(adapter), str(passes), coda]
        command.extend(options)
        execution['oracle_command'].extend(options)
        execution['loop_adapter'] = dict(path=str(adapter), sha256=DUAL_CODA_SHA256,
                                         passes=passes, coda=coda)
        draft = '-mtp' if args.mtp_depth else ''
        execution['state_format'] = f'qwen4-gdn-qsa-ple-dual-coda-{passes}-{coda}{draft}-v1'
        contract.update(adapters=[DUAL_CODA_SHA256], state_kind=execution['state_format'])
    if args.head_lora:
        from gguf_reader import GGUFFile
        adapter = args.head_lora.resolve(strict=True)
        if model.precision != 'bf16' or adapter.stat().st_size > 9*1024**2:
            parser.error('Expected a bounded head adapter on the BF16 source checkpoint')
        meta = GGUFFile(adapter).metadata
        if (meta.get('general.architecture'), meta.get('general.type'), meta.get('adapter.type'),
                meta.get('adapter.lora.alpha'), meta.get('pcc.training.base_sha256')) != (
                    'qwen4_moe', 'adapter', 'lora', 8.0, weights):
            parser.error('Adapter metadata differs from the rank-eight BF16 head profile')
        adapter_hash = file_sha(adapter)
        build['sha256'][str(adapter)] = adapter_hash
        command.extend(['--head-lora', str(adapter), weights])
        execution['oracle_command'].extend(['--head-lora', str(adapter), weights])
        execution['head_lora'] = dict(path=str(adapter), sha256=adapter_hash, rank=8, target='output.weight')
        contract['adapters'] = [adapter_hash]
    hardware = subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total',
                                        '--format=csv,noheader'], text=True).strip()
    write_json(receipt, dict(model_files=model_files))
    write_json(output, dict(backend='strata', model_path=str(checkpoint), model_files=model_files,
        model_hash_receipt=str(receipt), model_hash_receipt_sha256=file_sha(receipt), model_weights_sha256=weights,
        model_contract=contract, model_contract_id=digest(contract), execution=execution, hardware=hardware,
        native_build=build, backend_revision=args.revision, numerical_gate_qualified=False,
        execution_profile_id=digest(dict(build=build,execution=execution,hardware=hardware))))


if __name__ == '__main__':
    main()
