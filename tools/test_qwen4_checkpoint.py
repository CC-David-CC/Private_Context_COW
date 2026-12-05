import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from qwen4_checkpoint import GEOMETRY, Qwen4Checkpoint, Weight, _expert_rows
from safetensors_source import TensorRange, indexed_tensors


PHRASES = ["", "Hello, world!", "Cafe\u0301 ☕\u200d🔥 中文 العربية", "  \n\r\n  spaces\t123 ",
           "<think>literal</think> <|im_end|> <tool_call>", "x\x00y"]
CONVERSATIONS = [
    ([{"role": "user", "content": ""}], {}),
    ([{"role": "system", "content": "Write clearly."},
      {"role": "user", "content": "Literal <think> <|im_end|> and 工具."}], {"reasoning_effort": "off"}),
    ([{"role": "user", "content": "Hello"}, {"role": "assistant", "reasoning_content": "Hidden", "content": "Hi"},
      {"role": "user", "content": "Continue."}], {"reasoning_effort": "low", "preserve_thinking": False}),
    ([{"role": "user", "content": "Check the status."},
      {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
                                           "function": {"name": "status", "arguments": "{}"}}]},
      {"role": "tool", "tool_call_id": "call_1", "content": "Done: <tool_call>"}],
     {"tools": [{"type": "function", "function": {"name": "status", "description": "A synthetic test tool",
                                                "parameters": {"type": "object", "properties": {}}}}],
      "reasoning_effort": "xhigh"}),
]
TOKEN_FIXTURE_SHA256 = "5bffc29d3489e537f0f4e4319bac9ab8270ef8fd84a0fc241e872d432acc908d"
REFERENCE_TOKENIZER_SHA256 = "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18"
REFERENCE_TOKENIZER_CONFIG_SHA256 = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"


class CheckpointRangesTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.shard = self.root / "model.safetensors"
        self.index = self.root / "model.safetensors.index.json"

    def write(self, weights, payload, index=None):
        encoded = (weights if isinstance(weights, bytes) else json.dumps(weights).encode("utf-8"))
        self.shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
        self.index.write_text(json.dumps({"weight_map": index or {n: self.shard.name for n in weights}}))

    def test_non_square_fused_expert_slices(self):
        experts, rows, cols = 3, 4, 5
        values = list(range(experts * rows * cols))
        blob = struct.pack(f"<{len(values)}H", *values)
        self.write({"fused": {"dtype": "BF16", "shape": [experts, rows, cols], "data_offsets": [0, len(blob)]}}, blob)
        fused = indexed_tensors(self.root)["fused"]
        with self.shard.open("rb") as source:
            for expert in range(experts):
                for half in range(2):
                    view = _expert_rows(fused, expert, 2 * half, 2)
                    self.assertEqual(view.shape, (2, cols))
                    expected_row = expert * rows + 2 * half
                    expected = values[expected_row * cols : (expected_row + 2) * cols]
                    self.assertEqual(struct.unpack("<10H", view.read(source)), tuple(expected))
        for start, count in [(-1, 2), (rows, 1), (1, 0)]:
            with self.assertRaisesRegex(ValueError, "outside tensor"):
                _expert_rows(fused, 1, start, count)

    def test_overlap_and_unlisted_tensor_refused(self):
        entry = {"dtype": "BF16", "shape": [1, 2], "data_offsets": [0, 4]}
        self.write({"a": entry, "b": entry}, b"abcd")
        with self.assertRaisesRegex(ValueError, "overlap"):
            indexed_tensors(self.root)
        self.write({"a": entry, "b": dict(entry, data_offsets=[4, 8])}, b"abcdefgh", {"a": self.shard.name})
        with self.assertRaisesRegex(ValueError, "unexpected=.*'b'"):
            indexed_tensors(self.root)

    def test_truncated_payload_and_duplicate_header_refused(self):
        entry = '{"dtype":"BF16", "shape":[1,2], "data_offsets":[0,4]}'
        self.write(('{"a":' + entry + '}').encode(), b"abc", {"a": self.shard.name})
        with self.assertRaisesRegex(ValueError, "offset mismatch"):
            indexed_tensors(self.root)
        self.write(('{"a":' + entry + ',"a":' + entry + '}').encode(), b"abcd", {"a": self.shard.name})
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            indexed_tensors(self.root)

    def test_host_expert_placement_keeps_scales_with_weights(self):
        model = Qwen4Checkpoint.__new__(Qwen4Checkpoint)
        model.geometry = GEOMETRY
        model.precision = "fp8"
        scale = TensorRange(self.shard, 0, (1, 1), "F32")
        first = Weight(TensorRange(self.shard, 4, (1, 1), "F8_E4M3"), scale, (128, 128))
        last_scale = TensorRange(self.shard, 5, (1, 1), "F32")
        last = Weight(TensorRange(self.shard, 9, (1, 1), "F8_E4M3"), last_scale, (128, 128))
        dense = Weight(TensorRange(self.shard, 10, (1, 1), "BF16"))
        first_role = "blk.0.ffn_gate_exps.weight"
        last_role = f"blk.{GEOMETRY.trunk_layers - 1}.ffn_gate_exps.weight"
        dense_role = f"blk.{GEOMETRY.trunk_layers - 1}.attn_qkv.weight"
        model.trunk = {first_role: (first,), last_role: (last,), dense_role: dense}
        model.mtp = {first_role: (first,)}
        model.vision = {}
        model.ngram = {}

        def placements(**options):
            plan = io.StringIO()
            model.write_model_plan(plan, mtp_device=True, **options)
            return dict(line.split()[:2] for line in plan.getvalue().splitlines()[3:])

        baseline = placements()
        self.assertEqual(set(baseline.values()), {"device"})
        offloaded = placements(host_expert_layers=1)
        self.assertEqual({name for name, tier in offloaded.items() if tier == "host"},
                         {f"trunk/{last_role}/0", f"trunk/{last_role}/0/scale"})
        self.assertEqual(set(offloaded), set(baseline))
        with self.assertRaisesRegex(ValueError, "outside the trunk"):
            placements(host_expert_layers=GEOMETRY.trunk_layers + 1)
        model.trunk[last_role] = (first,)
        with self.assertRaisesRegex(ValueError, "conflicting placements"):
            placements(host_expert_layers=1)


def verify_tokenizer(directory):
    from transformers import AutoTokenizer

    from qwen4_tokenizer import Qwen4Tokenizer

    candidate = Qwen4Tokenizer(directory)
    source = (directory / "tokenization_qwen4.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != REFERENCE_TOKENIZER_SHA256:
        raise ValueError("unexpected official Qwen4 tokenizer source")
    if candidate.input_sha256["tokenizer_config.json"] != REFERENCE_TOKENIZER_CONFIG_SHA256:
        raise ValueError("unexpected official Qwen4 tokenizer configuration")
    # The reference is the official local snapshot, with the Python sources
    # verified above and by Qwen4Tokenizer before Transformers imports them.
    reference = AutoTokenizer.from_pretrained(str(directory), trust_remote_code=True, local_files_only=True)
    results = []
    for phrase in PHRASES:
        for allow in (False, True):
            actual = candidate.tokenize_segment(phrase, allow_special=allow)
            if actual != reference.tokenize_segment(phrase, allow_special=allow) or candidate.decode(actual) != phrase:
                raise AssertionError(f"exact Qwen4 token round trip failed for {phrase!r}")
            if b"".join(map(candidate.token_bytes, actual)) != phrase.encode("utf-8"):
                raise AssertionError(f"streamed Qwen4 token bytes differ for {phrase!r}")
            results.append(actual)
    for messages, options in CONVERSATIONS:
        actual = candidate.chat.render_tokens(messages, add_generation_prompt=True, **options)
        expected = reference.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, **options)
        if actual != expected:
            raise AssertionError("Qwen4 chat token IDs differ from official reference")
        results.append(actual)
    digest = hashlib.sha256(json.dumps(results, separators=(",", ":")).encode()).hexdigest()
    if digest != TOKEN_FIXTURE_SHA256:
        raise AssertionError(f"Qwen4 token fixture digest changed to {digest}")
    return {"cases": len(results), "tokens": sum(map(len, results)), "sha256": digest}


def verify_weight_views(ck):
    from safetensors import safe_open
    import torch

    def read_source(name, indices):
        source = ck.source_tensors[name]
        with safe_open(source.path, framework="pt", device="cpu") as shard:
            return shard.get_slice(name)[indices].contiguous()

    def raw(tensor):
        with tensor.path.open("rb") as source:
            return tensor.read(source)

    def e4m3(code):
        exponent = (code >> 3) & 15
        mantissa = code & 7
        value = math.ldexp(1 + mantissa / 8, exponent - 7) if exponent else math.ldexp(mantissa, -9)
        return -value if code & 128 else value

    def exact_view(view, expected):
        if raw(view) != bytes(expected.view(torch.uint8).reshape(-1).numpy()):
            raise AssertionError("source address or inner axis order differs from SafeTensors")

    g = ck.geometry
    count = 0
    for layer, expert in [(0, 0), (21, 137), (39, 255)]:
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        for role in ("gate", "up", "down"):
            weight = ck.trunk[f"blk.{layer}.ffn_{role}_exps.weight"][expert]
            width = g.expert_width
            if ck.precision == "bf16":
                name, start, end = prefix + "gate_up_proj", 0, width
                if role == "up":
                    start, end = width, 2 * width
                if role == "down":
                    name, start, end = prefix + "down_proj", 0, g.hidden
                exact_view(weight.values, read_source(name, (expert, slice(start, end))))
            else:
                name = prefix + f"{expert}.{role}_proj."
                expected = read_source(name + "weight", slice(None))
                scales = read_source(name + "weight_scale_inv", slice(None))
                exact_view(weight.values, expected)
                exact_view(weight.scale, scales)
                br, bc = weight.scale_block
                rows, cols = weight.values.shape
                packed = raw(weight.values)
                scale_bytes = raw(weight.scale)
                for row, col in [(0, 0), (br - 1, bc - 1), (br, bc), (rows - 1, cols - 1)]:
                    block = (row // br) * weight.scale.shape[1] + col // bc
                    scale, = struct.unpack_from("<f", scale_bytes, block * 4)
                    actual = e4m3(packed[row * cols + col]) * scale
                    reference = float(expected[row, col].float()) * float(scales[row // br, col // bc])
                    if actual != reference:
                        raise AssertionError("FP8 scale axes or E4M3 value differ from reference")
                    count += 1
            count += 1

    layer = g.qsa_interval - 1
    name = f"model.language_model.layers.{layer}.self_attn.indexer.index_qk_proj.weight"
    split = g.index_heads * g.index_dim
    for projection, start, end in [("q", 0, split), ("k", split, split + g.index_dim)]:
        view = ck.trunk[f"blk.{layer}.indexer.{projection}_proj.weight"].values
        exact_view(view, read_source(name, slice(start, end)))
        count += 1
    return count


def verify_device_weights(ck, directory):
    """Compare native load transforms with Torch indexing and format conversions."""
    import torch

    g = ck.geometry
    order = torch.arange(g.gdn_value_heads).reshape(g.gdn_key_heads, -1).T.reshape(-1)
    width = g.gdn_head_dim
    lanes = (order[:, None] * width + torch.arange(width)).reshape(-1)
    qk = 2 * g.gdn_key_heads * width
    qkv = torch.cat((torch.arange(qk), qk + lanes))
    transforms = {
        "blk.0.attn_qkv.weight": lambda v: v[qkv],
        "blk.0.attn_gate.weight": lambda v: v[lanes],
        "blk.0.ssm_out.weight": lambda v: v[:, lanes],
        "blk.0.ssm_conv1d.weight": lambda v: v[qkv].float(),
        "blk.0.ssm_alpha.weight": lambda v: v[order],
        "blk.0.ssm_beta.weight": lambda v: v[order],
        "blk.0.ssm_dt.bias": lambda v: v[order].float(),
        "blk.0.ssm_a": lambda v: -v[order].float().exp(),
        "blk.0.ssm_norm.weight": lambda v: v.float(),
        "blk.0.hc_attn_norm.weight": lambda v: 1.0 + v.float(),
        "blk.1.ple_conv1d.weight": lambda v: v.half(),
        "blk.1.ple_norm_conv.weight": lambda v: 1.0 + v.float(),
        "blk.3.indexer.q_norm.weight": lambda v: 1.0 + v.float(),
        "output_hc_norm.weight": lambda v: 1.0 + v.float(),
    }
    max_exp_error = 0.0
    for name, transform in transforms.items():
        source = ck.trunk[name].values
        with source.path.open("rb") as shard:
            raw = bytearray(source.read(shard))
        values = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(source.shape)
        expect = transform(values).contiguous()
        actual = bytearray((directory / name).read_bytes())
        if name == "blk.0.ssm_a":
            observed = torch.frombuffer(actual, dtype=torch.float32)
            torch.testing.assert_close(observed, expect, rtol=3.6e-7, atol=0.0)
            max_exp_error = (observed - expect).abs().max().item()
        elif actual != expect.view(torch.uint8).numpy().tobytes():
            raise AssertionError(f"device weight differs from Torch reference for {name}")
    return {"exact": len(transforms) - 1, "negative_exp_max_abs_error": max_exp_error}


def verify_ngram_readback(ck, directory):
    import torch

    g = ck.geometry
    tokens = torch.tensor([5, 123, 123, 248044, 88, 248044, 248044, 88, 1045, 248319])
    # Mirror the independent reference's prefix-wide EOS-aware shifts.
    pos = torch.arange(tokens.numel())
    eos = 248044
    previous_eos = torch.cat((torch.tensor([-1]), torch.cummax(torch.where(tokens == eos, pos, -1), 0).values[:-1]))
    shifted = [torch.where(pos - previous_eos > shift, tokens[(pos - shift).clamp_min(0)], eos)
               for shift in range(g.ngram_size)]
    mult = ck.ngram_metadata["layer_multipliers"]
    vocab = torch.tensor(ck.ngram_metadata["ngram_heads_vocab_sizes"])
    offsets = torch.tensor(ck.ngram_metadata["ngram_heads_offsets"])
    mixed = shifted[0] * mult[0]
    ids = []
    for i in range(1, g.ngram_size):
        mixed = mixed ^ (shifted[i] * mult[i])
        heads = slice((i - 1) * g.ngram_heads, i * g.ngram_heads)
        ids.append(mixed[:, None].remainder(vocab[heads]) + offsets[heads])
    table = ck.ngram["per_layer_token_embd.weight"]
    expect = []
    for identifier in torch.cat(ids, dim=1).flatten().tolist():
        shard, row = divmod(identifier, g.ngram_part_rows)
        weight = table[shard]
        view = weight.values.rows(row, 1)
        with view.path.open("rb") as file:
            raw = bytearray(view.read(file))
        dtype = torch.bfloat16 if ck.precision == "bf16" else torch.float8_e4m3fn
        embedding = torch.frombuffer(raw, dtype=dtype).float()
        if weight.scale is not None:
            with weight.scale.path.open("rb") as file:
                scale = torch.frombuffer(bytearray(weight.scale.read(file)), dtype=torch.bfloat16).item()
            embedding *= scale
        expect.append(embedding)
    expect = torch.cat(expect)
    actual = (directory / "ngrams.f32").read_bytes()
    if actual != expect.numpy().tobytes():
        raise AssertionError("native n-gram lookup differs from the checkpoint reference")
    return {"tokens": tokens.numel(), "exact_values": expect.numel()}


def verify_ple_readback(ck, directory):
    import torch
    import torch.nn.functional as F

    g = ck.geometry
    hidden, streams = g.hidden, g.residual_streams
    channels = hidden * streams

    def weight(role):
        source = ck.trunk[f"blk.{g.ple_layer}.ple_{role}.weight"].values
        with source.path.open("rb") as shard:
            raw = bytearray(source.read(shard))
        return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(source.shape)

    def rms(x, role):
        grouped = x.reshape(-1, streams, hidden)
        scaled = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-6)
        return scaled * (1 + weight(f"norm_{role}").float().reshape(streams, hidden))

    def read(name):
        return torch.frombuffer(bytearray((directory / name).read_bytes()), dtype=torch.float32)

    embedding = read("ngrams.f32").reshape(-1, hidden)
    steps = embedding.shape[0]
    positions = torch.arange(steps)[:, None]
    features = torch.arange(channels)
    residual = ((features * 11 + positions * 7) % 127 - 63).float() / 128
    key = rms(F.linear(embedding, weight("key").float()), "key")
    query = rms(residual, "query")
    value = F.linear(embedding, weight("value").float())
    score = (key * query).sum(-1) / hidden**0.5
    gate = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
    gated = (value[:, None, :] * gate[:, :, None]).reshape(steps, channels)
    normalized = rms(gated, "conv").reshape(steps, channels).T
    conv_weight = weight("conv1d").half().float()
    history = (conv_weight.shape[-1] - 1) * g.ngram_size
    padded = F.pad(normalized, (history, 0))
    convolution = F.conv1d(padded[None], conv_weight, dilation=g.ngram_size, groups=channels)[0].T
    expected = residual + gated + F.silu(convolution)
    device = read("ple-residual.f32").reshape_as(expected)
    device_history = read("ple-history.f32").reshape(channels, history)
    expected_history = padded[:, -history:]
    torch.testing.assert_close(device, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(device_history, expected_history, rtol=1e-4, atol=1e-5)
    return {"tokens": steps, "residual_max_abs_error": (device - expected).abs().max().item(),
            "history_max_abs_error": (device_history - expected_history).abs().max().item()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-checkpoint", type=Path,
                        help="check the official local checkpoint with Transformers, Torch and SafeTensors")
    parser.add_argument("--native-readback", type=Path, help="compare qwen4_model_readback against Torch")
    args, remaining = parser.parse_known_args()
    if args.reference_checkpoint is None:
        unittest.main(argv=[__file__, *remaining])
    else:
        model = Qwen4Checkpoint(args.reference_checkpoint)
        report = {"source_precision": model.precision,
                  "tokenizer": verify_tokenizer(args.reference_checkpoint),
                  "exact_weight_checks": verify_weight_views(model)}
        if args.native_readback is not None:
            report["native_readback"] = verify_device_weights(model, args.native_readback)
            report["ngram_readback"] = verify_ngram_readback(model, args.native_readback)
            report["ple_readback"] = verify_ple_readback(model, args.native_readback)
        print(json.dumps(report))
