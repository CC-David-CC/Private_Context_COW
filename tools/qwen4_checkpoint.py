"""Map the official Qwen4-35B-A3B sources to Strata's native tensor roles.

Source byte ranges keep fused BF16 slices and FP8 weights with their scales in
the original shards. The importer can materialize bounded ranges as needed.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

from safetensors_source import TensorRange, indexed_tensors, json_object


@dataclass(frozen=True)
class Geometry:
    hidden: int = 2048
    trunk_layers: int = 40
    mtp_layers: int = 1
    qsa_interval: int = 4
    query_heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    index_heads: int = 4
    index_dim: int = 128
    gdn_key_heads: int = 16
    gdn_value_heads: int = 32
    gdn_head_dim: int = 128
    conv_kernel: int = 4
    residual_streams: int = 4
    residual_rank: int = 256
    experts: int = 256
    experts_used: int = 8
    expert_width: int = 512
    ple_layer: int = 1  # config uses one-based layer IDs
    ngram_size: int = 3
    ngram_heads: int = 8
    ngram_parts: int = 128
    ngram_part_rows: int = 1_250_028
    ngram_vocab_alignment: int = 512
    vocab: int = 248_320
    context: int = 1_048_576

    def is_qsa_layer(self, layer):
        return (layer + 1) % self.qsa_interval == 0


GEOMETRY = Geometry()
FP8_WEIGHT_BLOCK = (128, 128)


@dataclass(frozen=True)
class Weight:
    values: TensorRange
    scale: TensorRange | None = None
    scale_block: tuple[int, int] | None = None


def _validate_fields(config, expected, label):
    for key, wanted in expected.items():
        actual = config.get(key)
        if actual != wanted or type(actual) is not type(wanted):
            raise ValueError(f"{label}.{key}: expected {wanted!r}, got {actual!r}")


def _validate_config(config, g):
    _validate_fields(config, {"model_type": "qwen4_moe", "tie_word_embeddings": False,
                              "image_token_id": 248056, "video_token_id": 248057}, "config")
    text = config["text_config"]
    _validate_fields(text, {
        "hidden_size": g.hidden, "num_hidden_layers": g.trunk_layers,
        "mtp_num_hidden_layers": g.mtp_layers, "full_attention_interval": g.qsa_interval,
        "layer_types": ["full_attention" if g.is_qsa_layer(i) else "linear_attention"
                        for i in range(g.trunk_layers)],
        "num_attention_heads": g.query_heads, "num_key_value_heads": g.kv_heads,
        "head_dim": g.head_dim, "indexer_n_heads": g.index_heads, "indexer_head_dim": g.index_dim,
        "indexer_kv_heads": 1, "indexer_compress_ratio": 4, "indexer_budget": 2048,
        "linear_num_key_heads": g.gdn_key_heads, "linear_num_value_heads": g.gdn_value_heads,
        "linear_key_head_dim": g.gdn_head_dim, "linear_value_head_dim": g.gdn_head_dim,
        "linear_conv_kernel_dim": g.conv_kernel, "hc_count": g.residual_streams,
        "hc_lowrank": g.residual_rank, "num_experts": g.experts, "num_experts_per_tok": g.experts_used,
        "moe_intermediate_size": g.expert_width, "shared_expert_intermediate_size": g.expert_width,
        "ple_layer_ids": [g.ple_layer + 1], "ple_conv_kernel_size": g.conv_kernel,
        "ple_embed_dim": g.hidden, "ngram_size": g.ngram_size, "heads_per_ngram": g.ngram_heads,
        "split_ngram_parts": g.ngram_parts, "vocab_size": g.vocab, "max_position_embeddings": g.context,
        "make_ngram_vocab_size_divisible_by": g.ngram_vocab_alignment,
        "bos_token_id": 248044, "eos_token_id": 248044, "output_gate_type": "sigmoid",
        "attention_bias": False, "hidden_act": "silu", "mamba_ssm_dtype": "float32",
        "rms_norm_eps": 1e-6, "mtp_use_dedicated_embeddings": False,
    }, "text_config")
    _validate_fields(text["mtp"], {"num_hidden_layers": g.mtp_layers, "layer_types": ["full_attention"],
                                  "hybrid": True, "rope_theta": 10_000_000}, "text_config.mtp")
    _validate_fields(text["rope_parameters"], {"rope_type": "default", "partial_rotary_factor": 0.25,
                                               "mrope_interleaved": True, "mrope_section": [11, 11, 10],
                                               "rope_theta": 10_000_000}, "text_config.rope_parameters")
    _validate_fields(config["vision_config"], {
        "depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_heads": 16,
        "out_hidden_size": g.hidden, "patch_size": 16, "spatial_merge_size": 2,
        "temporal_patch_size": 2, "in_channels": 3, "num_position_embeddings": 2304,
    }, "vision_config")
    if "quantization_config" not in config:
        return "bf16"
    _validate_fields(config["quantization_config"], {
        "quant_method": "fp8", "weight_block_size": list(FP8_WEIGHT_BLOCK),
        "activation_scheme": "dynamic", "weight_per_tensor": False, "act_per_tensor": False,
    }, "quantization_config")
    return "fp8"


def _expert_rows(tensor, expert, start, count):
    """Select rows of an expert from an [experts, out, in] source, without copying."""
    expert_view = tensor.rows(expert, 1)
    matrix = TensorRange(expert_view.path, expert_view.offset, tensor.shape[1:], tensor.dtype)
    return matrix.rows(start, count)


class Qwen4Checkpoint:
    def __init__(self, directory):
        directory = Path(directory)
        inputs = indexed_tensors(directory)
        self.source_tensors = inputs.copy()
        self.geometry = GEOMETRY
        self.precision = _validate_config(json_object((directory / "config.json").read_bytes()), self.geometry)
        self.trunk = {}
        self.mtp = {}
        self.vision = {}
        self.ngram = {}
        self._map(inputs)
        if inputs:
            raise ValueError(f"unexpected Qwen4 tensors: {sorted(inputs)[:8]}")
        self.ngram_metadata = self._read_ngram_metadata()

    def _map(self, inputs):
        g = self.geometry
        h, residual, rank = g.hidden, g.hidden * g.residual_streams, g.residual_rank
        key_width, value_width = g.gdn_key_heads * g.gdn_head_dim, g.gdn_value_heads * g.gdn_head_dim
        channels = 2 * key_width + value_width
        index_query = g.index_heads * g.index_dim

        def take(name, shape, dtype="BF16"):
            tensor = inputs.pop(name, None)
            if tensor is None:
                raise ValueError(f"missing Qwen4 tensor {name}")
            if (tensor.shape, tensor.dtype) != (shape, dtype):
                raise ValueError(f"{name}: expected {dtype} {shape}, got {tensor.dtype} {tensor.shape}")
            return tensor

        def put(selection, source, target, specs):
            for src, dst, shape in specs:
                selection[target + dst] = Weight(take(source + src, shape))

        def hc(selection, source, target, inject):
            put(selection, source, target, [
                ("input_mix_weight_down.weight", "down.weight", (rank, residual)),
                ("input_mix_weight_up.weight", "up.weight", (residual, rank)),
                ("hc_norm.weight", "norm.weight", (residual,)),
            ])
            if inject:
                put(selection, source, target, [
                    ("block_inject_weight.weight", "inject.weight", (g.residual_streams, residual)),
                ])

        def layer(selection, source, target, qsa):
            hc(selection, source + "attn_hyper_connection.", target + "hc_attn_", True)
            hc(selection, source + "mlp_hyper_connection.", target + "hc_ffn_", True)
            put(selection, source, target, [
                ("mlp.gate.weight", "ffn_gate_inp.weight", (g.experts, h)),
                ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight", (1, h)),
                ("mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight", (g.expert_width, h)),
                ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight", (g.expert_width, h)),
                ("mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight", (h, g.expert_width)),
            ])
            if qsa:
                put(selection, source + "self_attn.", target, [
                    ("q_proj.weight", "attn_q.weight", (2 * g.query_heads * g.head_dim, h)),
                    ("k_proj.weight", "attn_k.weight", (g.kv_heads * g.head_dim, h)),
                    ("v_proj.weight", "attn_v.weight", (g.kv_heads * g.head_dim, h)),
                    ("o_proj.weight", "attn_output.weight", (h, g.query_heads * g.head_dim)),
                    ("q_norm.weight", "attn_q_norm.weight", (g.head_dim,)),
                    ("k_norm.weight", "attn_k_norm.weight", (g.head_dim,)),
                    ("indexer.q_layernorm.weight", "indexer.q_norm.weight", (g.index_dim,)),
                    ("indexer.k_layernorm.weight", "indexer.k_norm.weight", (g.index_dim,)),
                ])
                qk = take(source + "self_attn.indexer.index_qk_proj.weight", (index_query + g.index_dim, h))
                selection[target + "indexer.q_proj.weight"] = Weight(qk.rows(0, index_query))
                selection[target + "indexer.k_proj.weight"] = Weight(qk.rows(index_query, g.index_dim))
            else:
                put(selection, source + "linear_attn.", target, [
                    ("in_proj_qkv.weight", "attn_qkv.weight", (channels, h)),
                    ("in_proj_z.weight", "attn_gate.weight", (value_width, h)),
                    ("out_proj.weight", "ssm_out.weight", (h, value_width)),
                    ("conv1d.weight", "ssm_conv1d.weight", (channels, 1, g.conv_kernel)),
                    ("in_proj_a.weight", "ssm_alpha.weight", (g.gdn_value_heads, h)),
                    ("in_proj_b.weight", "ssm_beta.weight", (g.gdn_value_heads, h)),
                    ("A_log", "ssm_a", (g.gdn_value_heads,)),
                    ("dt_bias", "ssm_dt.bias", (g.gdn_value_heads,)),
                    ("norm.weight", "ssm_norm.weight", (g.gdn_head_dim,)),
                ])
            experts(selection, source + "mlp.experts.", target)

        def experts(selection, source, target):
            ff = g.expert_width
            roles = {"gate": (ff, h), "up": (ff, h), "down": (h, ff)}
            if self.precision == "bf16":
                gate_up = take(source + "gate_up_proj", (g.experts, 2 * ff, h))
                down = take(source + "down_proj", (g.experts, h, ff))
                sources = {"gate": (gate_up, 0), "up": (gate_up, ff), "down": (down, 0)}
            for role, (rows, cols) in roles.items():
                matrices = []
                for expert in range(g.experts):
                    if self.precision == "bf16":
                        tensor, start = sources[role]
                        matrices.append(Weight(_expert_rows(tensor, expert, start, rows)))
                    else:
                        prefix = f"{source}{expert}.{role}_proj."
                        br, bc = FP8_WEIGHT_BLOCK
                        scale_shape = ((rows + br - 1) // br, (cols + bc - 1) // bc)
                        matrices.append(Weight(take(prefix + "weight", (rows, cols), "F8_E4M3"),
                                               take(prefix + "weight_scale_inv", scale_shape, "F32"),
                                               FP8_WEIGHT_BLOCK))
                selection[f"{target}ffn_{role}_exps.weight"] = tuple(matrices)

        language = "model.language_model."
        put(self.trunk, "", "", [("lm_head.weight", "output.weight", (g.vocab, h))])
        put(self.trunk, language, "", [("embed_tokens.weight", "token_embd.weight", (g.vocab, h))])
        hc(self.trunk, language + "hyper_connection_mixer.", "output_hc_", False)
        for i in range(g.trunk_layers):
            layer(self.trunk, f"{language}layers.{i}.", f"blk.{i}.", g.is_qsa_layer(i))
        ple_source = f"{language}layers.{g.ple_layer}.ple."
        put(self.trunk, ple_source, f"blk.{g.ple_layer}.ple_", [
            ("key_proj.weight", "key.weight", (residual, h)),
            ("value_proj.weight", "value.weight", (h, h)),
            ("conv1d.weight", "conv1d.weight", (residual, 1, g.conv_kernel)),
            ("norm_conv.weight", "norm_conv.weight", (residual,)),
            ("norm_key.weight", "norm_key.weight", (residual,)),
            ("norm_query.weight", "norm_query.weight", (residual,)),
        ])
        ple_embed = ple_source + "ple_embedding."
        for name, count in [("layer_multipliers", g.ngram_size),
                            ("ngram_heads_offsets", (g.ngram_size - 1) * g.ngram_heads),
                            ("ngram_heads_vocab_sizes", (g.ngram_size - 1) * g.ngram_heads)]:
            self.ngram[name] = Weight(take(ple_embed + name, (count,), "I64"))
        ple_weight = ple_embed + "ngram_embedding."
        fp8 = self.precision == "fp8"
        scale = take(ple_weight + "weight_scale", (1,)) if fp8 else None
        width = residual // ((g.ngram_size - 1) * g.ngram_heads * g.residual_streams)
        self.ngram["per_layer_token_embd.weight"] = tuple(
            Weight(take(f"{ple_weight}shard_{i}.weight", (g.ngram_part_rows, width), "F8_E4M3" if fp8 else "BF16"), scale)
            for i in range(g.ngram_parts)
        )

        put(self.mtp, "mtp.", "", [
            ("fc_embedding.weight", "fc_embedding.weight", (h, h)),
            ("fc_hidden.weight", "fc_hidden.weight", (h, h)),
            ("pre_fc_norm_embedding.weight", "pre_fc_norm_embedding.weight", (h,)),
            ("pre_fc_norm_hidden.weight", "pre_fc_norm_hidden.weight", (residual,)),
        ])
        hc(self.mtp, "mtp.hyper_connection_mixer.", "output_hc_", False)
        for i in range(g.mtp_layers):
            layer(self.mtp, f"mtp.layers.{i}.", f"blk.{i}.", True)

        def vision(source, shape):
            self.vision[source] = Weight(take("model.visual." + source, shape))

        for i in range(27):
            for stem, shape in [("attn.qkv", (3456, 1152)), ("attn.proj", (1152, 1152)),
                                ("mlp.linear_fc1", (4304, 1152)), ("mlp.linear_fc2", (1152, 4304)),
                                ("norm1", (1152,)), ("norm2", (1152,))]:
                vision(f"blocks.{i}.{stem}.weight", shape)
                vision(f"blocks.{i}.{stem}.bias", shape[:1])
        for stem, shape in [("patch_embed.proj", (1152, 3, 2, 16, 16)), ("merger.norm", (1152,)),
                            ("merger.linear_fc1", (4608, 4608)), ("merger.linear_fc2", (h, 4608))]:
            vision(stem + ".weight", shape)
            vision(stem + ".bias", shape[:1])
        vision("pos_embed.weight", (2304, 1152))

    def _read_ngram_metadata(self):
        metadata = {}
        for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            tensor = self.ngram[name].values
            with tensor.path.open("rb") as source:
                metadata[name] = struct.unpack(f"<{tensor.shape[0]}q", tensor.read(source))
        if any(value <= 0 or value % 2 == 0 for value in metadata["layer_multipliers"]):
            raise ValueError("invalid Qwen4 n-gram hash multipliers")
        end = 0
        for offset, size in zip(metadata["ngram_heads_offsets"], metadata["ngram_heads_vocab_sizes"]):
            if offset != end or size <= 0:
                raise ValueError("invalid Qwen4 n-gram vocabulary ranges")
            end += size
        g = self.geometry
        rounded = (end + g.ngram_vocab_alignment - 1) // g.ngram_vocab_alignment * g.ngram_vocab_alignment
        if rounded != g.ngram_parts * g.ngram_part_rows:
            raise ValueError("Qwen4 n-gram ranges do not cover the padded table")
        return metadata

    def validate_scales(self):
        """Check the small scale payloads before any FP8 weights are admitted."""
        scales = {}
        for selection in (self.trunk, self.mtp, self.ngram):
            for role, entry in selection.items():
                for weight in entry if isinstance(entry, tuple) else (entry,):
                    if weight.scale is not None:
                        scales.setdefault(weight.scale.path, {})[weight.scale] = role
        count = 0
        for path, entries in scales.items():
            with path.open("rb") as source:
                for scale in sorted(entries, key=lambda item: item.offset):
                    raw = scale.read(source)
                    if scale.dtype == "BF16":
                        values = (struct.unpack("<f", b"\0\0" + raw),)
                    else:
                        values = struct.iter_unpack("<f", raw)
                    if any(not math.isfinite(val) or val <= 0 for val, in values):
                        raise ValueError(f"invalid FP8 scale for {entries[scale]} in {path.name} at {scale.offset}")
                    count += 1
        return count

    def write_load_plan(self, out, ngram_placement=None, *, mtp_device=False, host_expert_layers=0):
        """Write native source ranges in deterministic file order."""
        if not 0 <= host_expert_layers <= self.geometry.trunk_layers:
            raise ValueError("host expert layer count is outside the trunk")
        first_host_layer = self.geometry.trunk_layers - host_expert_layers
        routed_roles = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}
        rows = []
        unique_scales = {}

        def add(role, tensor, placement, block=(0, 0), scale="-"):
            shape = " ".join(str(n) for n in tensor.shape)
            rows.append((tensor.path.name, tensor.offset, role,
                         f"{role} {placement} {tensor.dtype} {tensor.path.name} {tensor.offset} "
                         f"{len(tensor.shape)} {shape} {block[0]} {block[1]} {scale}"))

        for label in ("trunk", "mtp", "vision", "ngram"):
            for role, entry in getattr(self, label).items():
                placement = "device" if label == "trunk" or (label == "mtp" and mtp_device) else "file"
                if label == "ngram" and role == "per_layer_token_embd.weight":
                    placement = ngram_placement or ("device" if self.precision == "fp8" else "file")
                if host_expert_layers and label == "trunk" and role.startswith("blk."):
                    _, layer, layer_role = role.split(".", 2)
                    if layer_role in routed_roles and int(layer) >= first_host_layer:
                        placement = "host"
                weights = entry if isinstance(entry, tuple) else (entry,)
                for i, weight in enumerate(weights):
                    key = f"{label}/{role}" + (f"/{i}" if isinstance(entry, tuple) else "")
                    scale = "-"
                    if weight.scale is not None:
                        scale, scale_placement = unique_scales.setdefault(weight.scale, (key + "/scale", placement))
                        if scale_placement != placement:
                            raise ValueError(f"FP8 scale for {key} has conflicting placements")
                        if scale == key + "/scale":
                            add(scale, weight.scale, placement)
                    add(key, weight.values, placement, weight.scale_block or (0, 0), scale)
        out.write("strata-checkpoint-ranges-v1\n")
        for _, _, _, row in sorted(rows):
            out.write(row + "\n")
        return len(rows)

    def write_model_plan(self, out, ngram_placement=None, *, mtp_device=False, host_expert_layers=0):
        """Bind the checked source ranges to the engine's trunk geometry."""
        g = self.geometry
        values = (g.hidden, g.trunk_layers, g.mtp_layers, g.qsa_interval,
                  g.query_heads, g.kv_heads, g.head_dim, g.index_heads, g.index_dim,
                  g.gdn_key_heads, g.gdn_value_heads, g.gdn_head_dim, g.conv_kernel,
                  g.residual_streams, g.residual_rank, g.experts, g.experts_used, g.expert_width,
                  g.ple_layer, g.vocab, g.context)
        out.write(f"strata-qwen4-model-v1 {self.precision}\n")
        out.write(" ".join(str(value) for value in values) + "\n")
        return self.write_load_plan(out, ngram_placement, mtp_device=mtp_device,
                                    host_expert_layers=host_expert_layers)


DUAL_CODA_SHA256 = "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2"

IDENTITY_FILES = (
    "config.json", "model.safetensors.index.json", "tiktoken.model", "tokenizer_config.json",
    "encoding_qwen4.py", "tokenization_qwen4.py", "generation_config.json", "processing_qwen4.py",
    "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    plan_options = parser.add_mutually_exclusive_group()
    plan_options.add_argument("--load-plan", type=Path, help="write checked source ranges for strata-load")
    plan_options.add_argument("--model-plan", type=Path, help="write checked ranges and native model geometry")
    parser.add_argument("--ngram-placement", choices=("device", "file"),
                        help="override n-gram placement in a native model plan")
    parser.add_argument("--mtp-device", action="store_true", help="stage the separate draft layer in device memory")
    parser.add_argument("--host-expert-layers", type=int, default=0, metavar="N",
                        help="keep routed expert weights and scales for the last N trunk layers in system RAM")
    parser.add_argument("--hash-sources", action="store_true", help="stream SHA-256 for all checkpoint shards")
    args = parser.parse_args()
    if args.ngram_placement and not args.model_plan:
        parser.error("--ngram-placement requires --model-plan")
    if args.mtp_device and not args.model_plan:
        parser.error("--mtp-device requires --model-plan")
    if args.host_expert_layers and not args.model_plan:
        parser.error("--host-expert-layers requires --model-plan")
    try:
        model = Qwen4Checkpoint(args.checkpoint)
        if not 0 <= args.host_expert_layers <= model.geometry.trunk_layers:
            parser.error(f"--host-expert-layers must be between 0 and {model.geometry.trunk_layers}")
        receipt = {
            "source_precision": model.precision,
            "geometry": asdict(model.geometry),
            "source_tensors": len(model.source_tensors),
            "source_tensor_bytes": sum(t.nbytes for t in model.source_tensors.values()),
            "scale_tensors_checked": model.validate_scales(),
            "ngram_metadata": model.ngram_metadata,
            "input_metadata_sha256": {
                name: hashlib.sha256((args.checkpoint / name).read_bytes()).hexdigest()
                for name in IDENTITY_FILES
            },
        }
        if args.hash_sources:
            paths = sorted({tensor.path for tensor in model.source_tensors.values()})
            fingerprints = {}
            for path in paths:
                with path.open("rb") as source:
                    fingerprints[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
            receipt["shard_sha256"] = fingerprints
        if args.load_plan is not None:
            with args.load_plan.open("x", encoding="utf-8", newline="\n") as out:
                receipt["mapped_ranges"] = model.write_load_plan(out)
            receipt["load_plan_sha256"] = hashlib.sha256(args.load_plan.read_bytes()).hexdigest()
        if args.model_plan is not None:
            with args.model_plan.open("x", encoding="utf-8", newline="\n") as out:
                receipt["mapped_ranges"] = model.write_model_plan(
                    out, args.ngram_placement, mtp_device=args.mtp_device, host_expert_layers=args.host_expert_layers)
            receipt["ngram_placement"] = args.ngram_placement or ("device" if model.precision == "fp8" else "file")
            receipt["mtp_placement"] = "device" if args.mtp_device else "file"
            receipt["host_expert_layers"] = args.host_expert_layers
            receipt["model_plan_sha256"] = hashlib.sha256(args.model_plan.read_bytes()).hexdigest()
    except (OSError, TypeError, KeyError, ValueError) as exc:
        parser.exit(1, f"Qwen4 checkpoint: {exc}\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
