"""Run pinned Pixtral methods with local single-image SDPA and single-GPU linear layers."""

import __future__

import argparse
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from nano_vision import Encoder, load_prompt
from qualify_ops import same
from strata_release import StrataRelease


def functions(root):
    env = {"torch": torch, "F": F}
    for path, sha, names in (
        (
            "model_executor/models/pixtral.py",
            "c30bcfe3fd238a23bb48f27de872655dee46ceda1f0ad4a25b891ab3b9dbfda3",
            {
                "pack_image_patches",
                "precompute_freqs_cis_2d",
                "_apply_rotary_emb_vit_complex",
                "get_sub_grids",
                "PatchMerger.permute",
                "VisionLanguageAdapter.forward",
                "TransformerBlock.forward",
                "Attention.forward",
                "FeedForward.forward",
            },
        ),
        (
            "ir/ops/layernorm.py",
            "b7621f663a97caf6908507b6cbe03adf23d0001a441d44af2b24c1ad0fc8bf57",
            {"rms_norm"},
        ),
        (
            "model_executor/layers/activation.py",
            "e651e01d1034885d4b81c3161e4ca0dad72fec49526933537287e38f0e816120",
            {"SiluAndMul.forward_native"},
        ),
    ):
        source = (root / "vllm" / path).read_bytes()
        if hashlib.sha256(source).hexdigest() != sha:
            raise ValueError("unexpected reference source")
        found = set()
        for outer in ast.parse(source).body:
            cls = isinstance(outer, ast.ClassDef)
            for f in outer.body if cls else [outer]:
                if not isinstance(f, ast.FunctionDef):
                    continue
                name = f"{outer.name}.{f.name}" if cls else f.name
                if name in names:
                    f.name = name.replace(".", "_")
                    f.decorator_list = []
                    unit = ast.Module(body=[f], type_ignores=[])
                    exec(  # noqa: S102 - source hash verified before extraction
                        compile(
                            unit,
                            path,
                            "exec",
                            flags=__future__.annotations.compiler_flag,
                        ),
                        env,
                    )
                    found.add(name)
        if found != names:
            raise AssertionError(names - found)
    env["apply_rotary_emb_vit"] = env["_apply_rotary_emb_vit_complex"]
    env["maybe_fused_act_quant"] = lambda fn, x, proj: fn(x)
    return SimpleNamespace(**env)


def attention(q, k, v, **kw):
    return F.scaled_dot_product_attention(
        *(x.transpose(1, 2) for x in (q, k, v))
    ).transpose(1, 2)


def reference(ops, w, image, trace):
    packed, grids = ops.pack_image_patches([image], (14, 14))
    h, width = grids[0]
    phase = torch.view_as_real(
        ops.precompute_freqs_cis_2d(128, 110, 110, 10000.0)[:h, :width].reshape(-1, 64)
    ).to(image.device)
    linear = F.linear(
        packed.to(torch.bfloat16),
        w["vision_encoder.patch_conv.weight"].reshape(2048, -1),
    )
    x = ops.rms_norm(linear[None], w["vision_encoder.ln_pre.weight"], 1e-5)

    def run_layer(i, x):
        p = f"vision_encoder.transformer.layers.{i}."

        def projection(*keys):
            weight = torch.cat([w[p + key + ".weight"] for key in keys])
            return lambda x: (F.linear(x, weight), None)

        a = SimpleNamespace(
            n_heads=16,
            head_dim=128,
            attn=attention,
            qkv_proj=projection("attention.wq", "attention.wk", "attention.wv"),
            o_proj=projection("attention.wo"),
        )
        ff = SimpleNamespace(
            act_fn=ops.SiluAndMul_forward_native,
            gate_up_proj=projection("feed_forward.w1", "feed_forward.w3"),
            down_proj=projection("feed_forward.w2"),
        )
        layer = SimpleNamespace(
            attention_norm=lambda z: ops.rms_norm(
                z, w[p + "attention_norm.weight"], 1e-5
            ),
            ffn_norm=lambda z: ops.rms_norm(z, w[p + "ffn_norm.weight"], 1e-5),
            attention=SimpleNamespace(
                forward=lambda *args, **kw: ops.Attention_forward(a, *args, **kw)
            ),
            feed_forward=SimpleNamespace(
                forward=lambda z: ops.FeedForward_forward(ff, z)
            ),
        )
        return ops.TransformerBlock_forward(layer, x, phase, None, None, None)

    for i in range(30):
        x = run_layer(i, x)
        same(("layer", i), trace[i], x[0])
    x = ops.rms_norm(x[0], w["pre_mm_projector_norm.weight"], 1e-5)
    grid = ops.PatchMerger_permute(SimpleNamespace(spatial_merge_size=2), x, grids)
    x = F.linear(grid, w["patch_merger.merging_layer.weight"])
    adapter = SimpleNamespace(
        w_in=lambda z: F.linear(z, w["vision_language_adapter.w_in.weight"]),
        w_out=lambda z: F.linear(z, w["vision_language_adapter.w_out.weight"]),
        gelu=torch.nn.GELU(approximate="tanh"),
    )
    return ops.VisionLanguageAdapter_forward(adapter, x)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mistral", type=Path)
    p.add_argument("bundle", nargs="+", type=Path)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    ops = functions(args.mistral)
    with StrataRelease(args.root, part="vision") as release:
        encoder = Encoder(release)
        print(len(encoder.w), "tensors", encoder.arena_bytes, "bytes")
        for path in args.bundle:
            _, _, images = load_prompt(path, 32768)
            for image in images:
                trace = {}
                out = encoder(image, trace.__setitem__)
                want = reference(ops, encoder.w, image.cuda(), trace)
                same("projection", out, want)
                same("repeat", out, encoder(image))
                print(
                    tuple(image.shape),
                    tuple(out.shape),
                    "30 layers and projector matched",
                    flush=True,
                )


if __name__ == "__main__":
    main()
