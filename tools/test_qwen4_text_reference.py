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

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("native_logits", type=Path)
    parser.add_argument("tokens", type=int, nargs="+")
    parser.add_argument("--last", action="store_true", help="compare only the last token frontier")
    parser.add_argument("--medium-gate", action="store_true", help="require the frozen 2,055-token frontier limits")
    args = parser.parse_args()
    if args.medium_gate and (not args.last or len(args.tokens) != 2055):
        parser.error("--medium-gate requires --last and a 2,055-token input")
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

    def with_f16_kv(attention, query, key, value, mask, **kwargs):
        return eager(attention, query, key.half().float(), value.half().float(), mask, **kwargs)

    reference.eager_attention_forward = with_f16_kv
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
            def lookup(input_ids, cache):
                history = torch.nn.functional.pad(input_ids, (config.ngram_size - 1, 0), value=config.eos_token_id)
                shifted = [module._shift_right_ignore_eos(history, i) for i in range(config.ngram_size)]
                mixed = shifted[0] * module.layer_multipliers[0]
                columns = []
                for i in range(1, config.ngram_size):
                    mixed = mixed ^ (shifted[i] * module.layer_multipliers[i])
                    heads = slice((i - 1) * config.heads_per_ngram, i * config.heads_per_ngram)
                    slots = mixed[..., None].remainder(module.ngram_heads_vocab_sizes[heads])
                    columns.append(slots + module.ngram_heads_offsets[heads])
                ids = torch.cat(columns, -1)[:, -input_ids.shape[1]:]
                embeddings = []
                for identifier in ids.flatten().tolist():
                    part, row = divmod(identifier, part_rows)
                    embeddings.append(cpu(f"{table_prefix}shard_{part}.weight", slice(row, row + 1)).float())
                return (torch.cat(embeddings).reshape(*input_ids.shape, -1) * table_scale).to(device="cuda", dtype=dtype)
            module.forward = lookup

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

        embedding_key = language + "embed_tokens.weight"
        hidden = torch.cat([cpu(embedding_key, slice(i, i + 1)) for i in tokens.flatten().tolist()])
        hidden = hidden.unsqueeze(0).to(device="cuda", dtype=dtype)
        rotary = Qwen4ExpTextRotaryEmbedding(config=config).cuda()
        positions = torch.arange(tokens.shape[1], device="cuda")[None, None, :].expand(3, 1, -1)
        pos = rotary(hidden, positions)
        mask = torch.zeros((1, 1, tokens.shape[1], tokens.shape[1]), device="cuda", dtype=dtype)
        mask.masked_fill_(torch.ones_like(mask, dtype=torch.bool).triu(1), torch.finfo(dtype).min)
        hidden = hidden.repeat(1, 1, config.hc_count)
        for i in range(config.num_hidden_layers):
            with torch.device("meta"):
                layer = Qwen4ExpTextDecoderLayer(config, i).eval()
            prefix = f"{language}layers.{i}."
            skip = ("ple.ple_embedding.",)
            if "quantization_config" in meta:
                skip += ("mlp.experts.",)
                layer.mlp.experts.forward = expert_forward(prefix + "mlp.experts.")
            place(layer, prefix, skip)
            if layer.ple is not None:
                lexical_forward(layer.ple.ple_embedding, prefix + "ple.ple_embedding.")
            hidden = layer(hidden, position_embeddings=pos, attention_mask=mask, ple_input_ids=tokens)
            del layer
        with torch.device("meta"):
            mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        place(mixer, language + "hyper_connection_mixer.")
        if args.last:
            hidden = hidden[:, -1:]
        logits = torch.nn.functional.linear(mixer(hidden)[0],
            cpu("lm_head.weight").to(device="cuda", dtype=dtype)).float().cpu()
        raw = torch.frombuffer(bytearray(args.native_logits.read_bytes()), dtype=torch.float32).reshape_as(logits)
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
        if args.medium_gate:
            report['medium_gate_pass'] = (report['logits'] == 248320 and report['nonfinite'] == 0
                and report['reference_argmax'] == report['native_argmax']
                and max(report['max_abs']) <= 0.05 and max(report['rms']) <= 0.005)
        print(json.dumps(report), flush=True)
        if args.medium_gate and not report['medium_gate_pass']:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
