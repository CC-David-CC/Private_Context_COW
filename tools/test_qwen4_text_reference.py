"""Compare native full-vocabulary token frontiers against a streamed Torch reference."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.qwen4_exp import modeling_qwen4_exp as reference
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer, Qwen4ExpTextGatedResidual, Qwen4ExpTextRotaryEmbedding,
)

def nvfp4_kv(values):
    """Independent Qwen4 NVFP4 quantization, returned as exact dequantized F32."""
    blocks = values.reshape(*values.shape[:-1], -1, 16)
    magnitudes = blocks.abs()
    scales = (magnitudes.amax(dim=-1, keepdim=True) * (1 / 6)).clamp(2**-9, 448)
    scales = scales.to(torch.float8_e4m3fn).float()
    levels = values.new_tensor((0, 0.5, 1, 1.5, 2, 3, 4, 6))
    nearest = torch.zeros_like(blocks, dtype=torch.long)
    for index, midpoint in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5)):
        boundary = scales * midpoint
        nearest += (magnitudes >= boundary if index % 2 else magnitudes > boundary)
    return (levels[nearest] * scales).copysign(blocks).reshape_as(values)


def fp8_indexer_select(indexer, hidden_states, position_embeddings, attention_mask, cache=None):
    """Independent E4M3 indexer reference for a complete causal text prefix."""
    if cache is not None:
        raise ValueError("FP8 indexer probe expects a complete prefix")
    batch, count, _ = hidden_states.shape
    group = indexer.compress_ratio
    dim, heads = indexer.index_head_dim, indexer.index_n_heads
    positions = torch.arange(count, device=hidden_states.device)
    causal = positions[None, :] <= positions[:, None]
    visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    if not torch.equal(visible, causal.expand_as(visible)):
        raise ValueError("FP8 indexer probe requires contiguous text positions")
    if count <= indexer.token_budget:
        return visible
    cosine, sine = position_embeddings
    projection = indexer.index_qk_proj(hidden_states).reshape(batch, count, heads + 1, dim)
    query = indexer.q_layernorm(projection[:, :, :heads])
    query = reference.apply_rotary_pos_emb(query, cos=cosine, sin=sine, unsqueeze_dim=2)
    rows = count // group
    raw_key = projection[:, :rows * group, heads].bfloat16().float()
    mean = raw_key.reshape(batch, rows, group, dim).mean(dim=2).bfloat16().float()
    key = indexer.k_layernorm(mean).unsqueeze(2)
    key = reference.apply_rotary_pos_emb(key, cos=cosine[:, :rows * group:group],
                                         sin=sine[:, :rows * group:group], unsqueeze_dim=2).squeeze(2)
    query, key = [value.to(torch.float8_e4m3fn).float() for value in (query, key)]
    scores = torch.einsum('bthd,bkd->bthk', query, key).relu().sum(dim=2)
    count_completed = (positions + 1) // group
    completed = torch.arange(rows, device=positions.device)[None, :] < count_completed[:, None]
    ranked = scores.masked_fill(~completed, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    chosen = ranked[:, :, :indexer.block_topk]
    blocks = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, chosen, chosen < count_completed[None, :, None])
    selected = torch.nn.functional.pad(blocks.repeat_interleave(group, dim=-1), (0, count % group))
    tail = positions[None, :] >= (count_completed * group)[:, None]
    return (selected | tail).unsqueeze(1) & visible


class DualCodaReference:
    """Evaluate the released adapter with Torch linear operations on full sequences."""

    def __init__(self, path, passes, coda, tokens):
        from safetensors.torch import load_file
        self.weights = {k: v.float() for k, v in load_file(path, device='cuda').items()}
        self.passes = passes
        self.coda = coda
        self.closed = (tokens == 248069).cumsum(dim=1).bool().unsqueeze(-1)
        self.row_start = 0

    def mix(self, index, hidden, previous):
        import torch.nn.functional as F
        prefix = f'mixers.{index}.'
        weights = self.weights
        delta = F.rms_norm(previous - hidden, (hidden.shape[-1],), weights[prefix + 'norm.weight'] + 1, 1e-6)
        inner = F.silu(F.linear(delta, weights[prefix + 'mix_a.weight']))
        return hidden + weights[prefix + 'gate.weight'].flatten().sigmoid() * F.linear(inner, weights[prefix + 'mix_b.weight'])

    def attach(self, layer, index, step):
        import torch.nn.functional as F
        if step:
            prefix = f'core_lora.pass_{step}.{index}.'
            scale = 0.25
        elif index >= 28:
            prefix = f'coda_lora.{self.coda}.{index}.'
            cd = self.weights['meta.cd_omega'].flatten()[index - 28].clamp(0, 1)
            scale = 0.25 * torch.where(self.closed, cd, 1.)
        else:
            return

        def projection(role):
            a = self.weights[prefix + role + '_a.weight']
            b = self.weights[prefix + role + '_b.weight']

            def add(module, inputs, output):
                row_scale = (scale[:, self.row_start:self.row_start + inputs[0].shape[1]]
                             if isinstance(scale, torch.Tensor) else scale)
                delta = F.linear(F.linear(inputs[0], a) * row_scale, b)
                if isinstance(output, tuple):
                    return (output[0] + delta, *output[1:])
                return output + delta
            return add

        attn = layer.linear_attn if layer.layer_type == 'linear_attention' else layer.self_attn
        attn.register_forward_hook(projection('attn'))
        layer.mlp.register_forward_hook(projection('mlp'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("native_logits", type=Path)
    parser.add_argument("tokens", type=int, nargs="+")
    parser.add_argument("--fp8-indexer", action="store_true", help="quantize indexer queries and pooled keys to E4M3")
    parser.add_argument("--nvfp4-kv", action="store_true", help="use Qwen4 E2M1 cache with E4M3 group scales")
    parser.add_argument("--last", action="store_true", help="compare only the last token frontier")
    parser.add_argument("--decode-tail", type=int, metavar="N",
                        help="compare the prefill frontier and N subsequent single-token cached forwards")
    parser.add_argument("--save-reference", type=Path, help="also write the independent FP32 frontier rows")
    parser.add_argument("--medium-gate", action="store_true", help="require the frozen 2,055-token frontier limits")
    parser.add_argument("--draft-tail", type=int, help="compare MTP with this many final recurrent draft steps")
    parser.add_argument("--loop-adapter", type=str)
    parser.add_argument("--loop-passes", type=int, choices=(2, 3), default=2)
    parser.add_argument("--loop-coda", choices=("compact", "universal"), default="universal")
    args = parser.parse_args()
    if args.medium_gate and (not args.last or len(args.tokens) != 2055):
        parser.error("--medium-gate requires --last and a 2,055-token input")
    if args.draft_tail is not None and (args.last or not 1 <= args.draft_tail < len(args.tokens)):
        parser.error("--draft-tail needs a positive depth, a trunk prefix, and full draft frontiers")
    if args.loop_adapter and args.draft_tail:
        parser.error("Loop reference uses the text target")
    if args.decode_tail is not None:
        if not 1 <= args.decode_tail < len(args.tokens) or args.last or args.draft_tail or args.fp8_indexer:
            parser.error("--decode-tail requires a nonempty prefill and ordinary text attention")
    checkpoint = args.checkpoint
    tokens = torch.tensor([args.tokens], device="cuda")
    meta = json.loads((checkpoint / "config.json").read_text())
    configuration = meta["text_config"]
    configuration["layer_types"] = [t.replace("full_attention", "indexed_attention")
                                   for t in configuration["layer_types"]]
    config = Qwen4ExpTextConfig.from_dict(configuration)
    config._attn_implementation = "eager"
    dtype = torch.float32
    language = "model.language_model."
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    torch.backends.cuda.matmul.allow_tf32 = False
    eager = reference.eager_attention_forward

    cached = nvfp4_kv if args.nvfp4_kv else lambda rows: rows.half().float()

    def with_cache_precision(attention, query, key, value, mask, **kwargs):
        return eager(attention, query, cached(key), cached(value), mask, **kwargs)

    reference.eager_attention_forward = with_cache_precision
    if args.fp8_indexer:
        reference.Qwen4ExpTextQSAIndexer.forward = fp8_indexer_select
    config._experts_implementation = "eager"

    with ExitStack() as stack, torch.inference_mode():
        stores = {shard: stack.enter_context(safe_open(checkpoint / shard, framework="pt"))
                  for shard in set(weight_map.values())}
        def cpu(key, slice_=None):
            store = stores[weight_map[key]]
            return store.get_tensor(key) if slice_ is None else store.get_slice(key)[slice_]

        def place(module, prefix, skip=()):
            for name, _ in list(module.named_parameters()):
                if name.startswith(skip):
                    continue
                current, _, param = name.rpartition(".")
                holder = module.get_submodule(current)
                value = cpu(prefix + name).to(device="cuda", dtype=dtype)
                setattr(holder, param, torch.nn.Parameter(value, requires_grad=False))

        def lexical_forward(module, prefix):
            for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                setattr(module, name, cpu(prefix + name).to("cuda"))
            table_prefix = prefix + "ngram_embedding."
            part_rows = stores[weight_map[table_prefix + "shard_0.weight"]].get_slice(table_prefix + "shard_0.weight").get_shape()[0]
            table_scale = cpu(table_prefix + "weight_scale").item() if table_prefix + "weight_scale" in weight_map else 1.0
            def lookup(ids):
                embeddings = []
                for identifier in ids.flatten().tolist():
                    part, row = divmod(identifier, part_rows)
                    embeddings.append(cpu(f"{table_prefix}shard_{part}.weight", slice(row, row + 1)).float())
                rows = torch.cat(embeddings).reshape(*ids.shape, -1) * table_scale
                return rows.to(device=ids.device, dtype=dtype)
            # Keep the official hash and cached token-history update. Only the large
            # sharded embedding table needs an on-demand row reader.
            module.ngram_embedding.forward = lookup

        def expert_forward(prefix):
            def linear(name, expert):
                key = f"{prefix}{expert}.{name}_proj.weight"
                values = cpu(key).to(device="cuda", dtype=torch.float32)
                scales = cpu(key + "_scale_inv").to(device="cuda", dtype=torch.float32)
                scales = scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
                return (values * scales[: values.shape[0], : values.shape[1]]).to(dtype)
            def forward(hidden, ids, weights):
                output = torch.zeros_like(hidden)
                for expert in torch.unique(ids).tolist():
                    index, slot = torch.where(ids == expert)
                    x = hidden[index]
                    gate = torch.nn.functional.linear(x, linear("gate", expert))
                    up = torch.nn.functional.linear(x, linear("up", expert))
                    out = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, linear("down", expert))
                    output.index_add_(0, index, out * weights[index, slot, None])
                return output
            return forward

        def decoder(layer_idx, prefix):
            with torch.device("meta"):
                layer = Qwen4ExpTextDecoderLayer(config, layer_idx).eval()
            skip = ("ple.ple_embedding.",)
            if "quantization_config" in meta:
                skip += ("mlp.experts.",)
                layer.mlp.experts.forward = expert_forward(prefix + "mlp.experts.")
            place(layer, prefix, skip)
            if layer.ple is not None:
                lexical_forward(layer.ple.ple_embedding, prefix + "ple.ple_embedding.")
            return layer

        embedding_key = language + "embed_tokens.weight"
        embeddings = torch.cat([cpu(embedding_key, slice(i, i + 1)) for i in tokens.flatten().tolist()])
        embeddings = embeddings.unsqueeze(0).to(device="cuda", dtype=dtype)
        prefix = tokens.shape[1] - (args.draft_tail or 0)
        trunk_tokens = tokens[:, :prefix]
        hidden = embeddings[:, :prefix]
        rotary = Qwen4ExpTextRotaryEmbedding(config=config).cuda()
        positions = torch.arange(tokens.shape[1], device="cuda")[None, None, :].expand(3, 1, -1)
        mask = torch.zeros((1, 1, tokens.shape[1], tokens.shape[1]), device="cuda", dtype=dtype)
        mask.masked_fill_(torch.ones_like(mask, dtype=torch.bool).triu(1), torch.finfo(dtype).min)
        hidden = hidden.repeat(1, 1, config.hc_count)
        loop = DualCodaReference(args.loop_adapter, args.loop_passes, args.loop_coda, tokens) if args.loop_adapter else None
        prefill = prefix - (args.decode_tail or 0)
        segments = [(0, prefill)] + [(i, i + 1) for i in range(prefill, prefix)]
        # Indexed attention needs rotary values for every visible key, including
        # the prefix when the current query is a single decoded token.
        positions_by_segment = [rotary(hidden[:, :end], positions[..., :end]) for _, end in segments]

        def run_layers(hidden, indices, step=0, previous=None):
            for i in indices:
                layer = decoder(i, f"{language}layers.{i}.")
                if loop:
                    loop.attach(layer, i, step)
                cache = reference.DynamicCache(config=config) if args.decode_tail else None
                outputs = []
                for (start, end), position_embeddings in zip(segments, positions_by_segment):
                    rows = hidden[:, start:end]
                    if previous is not None:
                        rows = loop.mix(i, rows, previous[:, start:end])
                    if loop:
                        loop.row_start = start
                    outputs.append(layer(rows, position_embeddings=position_embeddings, cache=cache,
                                         attention_mask=mask[..., start:end, :end], ple_input_ids=trunk_tokens[:, start:end]))
                hidden = torch.cat(outputs, dim=1) if len(outputs) > 1 else outputs[0]
                del layer
            return hidden

        if loop:
            anchor = run_layers(hidden, range(12))
            hidden = run_layers(anchor, range(12, 28))
            for step in range(1, loop.passes):
                hidden = run_layers(anchor, range(12, 28), step, hidden)
            hidden = run_layers(hidden, range(28, config.num_hidden_layers))
        else:
            hidden = run_layers(hidden, range(config.num_hidden_layers))
        mixer_prefix = language
        if args.draft_tail is not None:
            from torch.nn.functional import linear

            def tensor(role):
                return cpu(f"mtp.{role}.weight").to(device="cuda", dtype=dtype)

            def norm(inputs, gamma):
                return inputs * torch.rsqrt(inputs.square().mean(dim=-1, keepdim=True) + config.rms_norm_eps) * (gamma + 1)

            embedding_gamma = tensor("pre_fc_norm_embedding")
            hidden_gamma = tensor("pre_fc_norm_hidden")
            embedding_projection = linear(norm(embeddings[:, 1:], embedding_gamma), tensor("fc_embedding"))
            hidden_matrix = tensor("fc_hidden")

            def fuse(residual, token_projection):
                rows = norm(residual, hidden_gamma).unflatten(-1, (config.hc_count, config.hidden_size))
                return (linear(rows, hidden_matrix) + token_projection.unsqueeze(-2)).flatten(-2)

            qsa_layer = max(i for i, kind in enumerate(config.layer_types) if kind == "indexed_attention")
            layer = decoder(qsa_layer, "mtp.layers.0.")
            assert layer.ple is None
            draft_inputs = fuse(hidden, embedding_projection[:, :prefix])
            for count in range(prefix, tokens.shape[1]):
                hidden = layer(draft_inputs, position_embeddings=rotary(draft_inputs, positions[..., :count]),
                               attention_mask=mask[..., :count, :count])
                if count < tokens.shape[1] - 1:
                    appended = fuse(hidden[:, -1:], embedding_projection[:, count:count + 1])
                    draft_inputs = torch.cat((draft_inputs, appended), dim=1)
            mixer_prefix = "mtp."
        with torch.device("meta"):
            mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        place(mixer, mixer_prefix + "hyper_connection_mixer.")
        if args.last:
            hidden = hidden[:, -1:]
        head = cpu("lm_head.weight").to(device="cuda", dtype=dtype)
        if args.decode_tail:
            logits = torch.cat([torch.nn.functional.linear(mixer(hidden[:, i:i + 1])[0], head)
                                for i in range(prefill - 1, prefix)]).float().cpu()
        else:
            logits = torch.nn.functional.linear(mixer(hidden)[0], head).float().cpu()
        raw = torch.frombuffer(bytearray(args.native_logits.read_bytes()), dtype=torch.float32).reshape_as(logits)
        if args.save_reference:
            with args.save_reference.open("xb") as output:
                logits.contiguous().numpy().tofile(output)
        errors = (raw - logits).to(torch.float64)
        ref_top = logits.topk(5, dim=-1).indices
        native_top = raw.topk(5, dim=-1).indices
        overlap = (ref_top[:, :, None] == native_top[:, None, :]).any(dim=-1).sum(dim=-1)
        report = {
            "tokens": args.tokens, "logits": logits.numel(),
            "reference_argmax": ref_top[:, 0].tolist(), "native_argmax": native_top[:, 0].tolist(),
            "top5_overlap": overlap.tolist(),
            "mean_abs": errors.abs().mean(dim=-1).tolist(),
            "max_abs": errors.abs().amax(dim=-1).tolist(),
            "rms": errors.square().mean(dim=-1).sqrt().tolist(),
            "nonfinite": (torch.count_nonzero(~torch.isfinite(raw)) +
                          torch.count_nonzero(~torch.isfinite(logits))).item(),
        }
        if args.loop_adapter:
            expected_rows = len(args.tokens) if not args.last else 1
            if args.decode_tail:
                expected_rows = args.decode_tail + 1
            report['loop_gate_pass'] = (report['logits'] == 248320 * expected_rows
                and report['nonfinite'] == 0 and report['reference_argmax'] == report['native_argmax']
                and max(report['max_abs']) <= 0.05 and max(report['rms']) <= 0.005)
            report.update(loop_passes=loop.passes, coda=loop.coda)
        if args.medium_gate:
            report['medium_gate_pass'] = (report['logits'] == 248320 and report['nonfinite'] == 0
                and report['reference_argmax'] == report['native_argmax']
                and max(report['max_abs']) <= 0.05 and max(report['rms']) <= 0.005)
        print(json.dumps(report), flush=True)
        if report.get('loop_gate_pass') is False or report.get('medium_gate_pass') is False:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
