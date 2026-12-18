"""Compare three draft steps with pinned Mistral control flow and reference operators."""

import argparse
import ast
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

import qualify_reference as ref
from mtp import Draft
from nano import Nano
from qualify_sparse import official


class Experts:
    """Substitute the shared-weight numerical oracle for the vLLM executor."""

    def __init__(self, block):
        self.block = block

    def shortcut_norm(self, x):
        return ref.norm(x, self.block.w["shortcut_moe_pre_norm.weight"])

    def __call__(self, x, route, gate):
        if gate is not route:
            raise ValueError("unexpected shortcut input")
        routed, self.ids, self.weights = ref.moe(self.block, route)
        shared = ref.linear(
            self.block,
            ref.act(ref.linear(self.block, x, "shared_experts.w1")),
            "shared_experts.w2",
        )
        return routed, shared


def forwards(folder):
    text = ref.source(
        folder / "mtp.py",
        "e22d0aa85f029bf848369a9133fb423e348d3f8e0496ef0e1d4b804f4e05d0a7",
    )

    def method(name):
        cls = next(
            node
            for node in ast.parse(text).body
            if isinstance(node, ast.ClassDef) and node.name == name
        )
        body = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "forward"
        )
        scope = {"torch": torch, "MistralLatentMoE": Experts}
        exec(  # noqa: S102 - extracted only after the pinned file hash matches
            compile(
                ast.Module(body=[body], type_ignores=[]), str(folder / "mtp.py"), "exec"
            ),
            scope,
        )
        return scope["forward"]

    return method("MistralLarge5MTPModel"), method("MistralLarge5MTPDecoderLayer")


def residual_norm(weight):
    def combine(update, residual):
        after = update + residual
        return ref.norm(after, weight), after

    return combine


def compare(model, draft, ids, methods, attention):
    outer, layer = methods
    b = draft.block
    w = b.w
    experts = Experts(b)
    model.reset()
    first = model.forward(ids)[-1].argmax().item()
    draft.position = 0
    draft.trace = {}
    draft.predict(ids[1:], model.hidden[:-1], cache_only=True)
    cache = []
    index = []

    def project(e, h):
        joined = torch.cat((e, h), dim=-1)
        return ref.projection(ref.quant(joined).bfloat16(), draft.proj)

    def remember(x):
        cache.append(
            torch.cat([ref.linear(b, x, "attention.w" + k) for k in "kv"], dim=-1)
        )

        keys = ref.linear(b, x, "attention.indexer.wk")
        keys = F.layer_norm(
            keys,
            (128,),
            w["attention.indexer.k_norm.weight"],
            w["attention.indexer.k_norm.bias"],
            1e-6,
        ).float()
        peak = keys.abs().amax(1, keepdim=True).clamp_min(1e-10)
        scale = torch.exp2((peak / 448).log2().ceil())
        codes = (keys / scale).to(torch.float8_e4m3fn).view(torch.uint8)
        index.append(torch.cat((codes, scale.view(torch.uint8)), dim=1))

    def attend(x):
        remember(x)
        kv = torch.cat(cache)
        q = ref.linear(b, x, "attention.wq").reshape(1, 16, 256)
        rows = torch.arange(2048, dtype=torch.int32, device=q.device)
        selected = torch.where(rows < len(kv), rows, -1).reshape(1, 1, -1)
        result = attention(q, kv[:, None], selected, 1 / 16)[0]
        return ref.linear(b, result.reshape(1, -1), "attention.wo")

    block = SimpleNamespace(
        input_layernorm=lambda x: ref.norm(x, w["attention_norm.weight"]),
        post_attention_layernorm=residual_norm(w["ffn_norm.weight"]),
        has_shortcut=True,
        mlp=experts,
        self_attn=attend,
    )
    oracle = SimpleNamespace(
        config=SimpleNamespace(num_hidden_layers=1),
        layer_offset=0,
        layers={"0": lambda x, r: layer(block, x, r)},
        norm_e=lambda x: ref.norm(x, draft.norm_e),
        norm_h=lambda x: ref.norm(x, draft.norm_h),
        norm=residual_norm(draft.norm),
        eagle_linear=project,
    )
    projected = project(
        oracle.norm_e(model.embed[ids[1:]]), oracle.norm_h(model.hidden[:-1])
    )
    remember(block.input_layernorm(projected))
    token = first
    hidden = model.hidden[-1:]
    for depth in range(1, 4):
        expected = outer(oracle, None, None, hidden, model.embed[token : token + 1])
        actual_token, actual = draft.predict([token], hidden)
        got_ids, got_weights = draft.trace[-1]
        expected_logits = F.linear(expected.float(), model.out.float())
        logits = torch.mm(actual, model.out.T, out_dtype=torch.float32)
        metrics = {
            "prefix": len(ids),
            "depth": depth,
            "token": actual_token,
            "reference": expected_logits.argmax().item(),
            "hidden": ref.diff(actual, expected),
            "logits": ref.diff(logits, expected_logits),
            "kv": ref.diff(draft.cache[-1][0][: draft.position], torch.cat(cache)),
            "index": ref.diff(draft.cache[-1][1][: draft.position], torch.cat(index)),
            "routes": ref.diff(got_ids, experts.ids),
            "weights": ref.diff(got_weights, experts.weights),
        }
        print(json.dumps(metrics), flush=True)
        if (
            any(
                metrics[k]["mismatch"]
                for k in ("hidden", "kv", "index", "routes", "weights")
            )
            or metrics["token"] != metrics["reference"]
            or metrics["logits"]["max"] > 1e-3
        ):
            raise AssertionError("draft comparison diverged")
        token, hidden = actual_token, actual


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prompts", "source", "fla"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profile", choices=("wide", "strata"), default="wide")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as work:
        methods = forwards(args.source)
        ref.ref_ops = ref.reference(args.source, args.fla, Path(work))
        ref.ref_ops.fixed_width = True
        attention = official(args.source, Path(work)).triton_sparse_mqa_fwd
        model = Nano(args.root, args.profile)
        draft = Draft(model, args.root)
        for item in json.loads(args.prompts.read_text()):
            ids = item["ids"]
            if not 2 <= len(ids) <= 2046:
                parser.error("use short input fixtures of 2 to 2046 tokens")
            for end in sorted({min(len(ids), 5), max(2, len(ids) // 2), len(ids)}):
                compare(model, draft, ids[:end], methods, attention)


if __name__ == "__main__":
    main()
