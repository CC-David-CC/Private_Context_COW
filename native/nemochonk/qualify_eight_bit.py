"""Offline draft-head comparison. Every emitted choice belongs to the Exact target."""

import argparse
import json
import os
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from continuation import Session
from mtp import Draft
from nano import Nano
from nano_head import RowInt8
from nano_speed import DraftGraphs
from profile_nano import execution_id
from qualify_reconstruction import predict, prompt, stamp
from qualify_roofline import PANEL, check, guard, state

FORMATS = ("bf16", "int8", "fp8", "fp8_dot", "q8_block", "mxfp8")


def encode(weight, kind):
    """Encode a strip of rows. Block scales are stored separately from codes."""
    w = weight.float()
    grouped = kind in ("mxfp8", "q8_block")
    if grouped:
        w = w.unflatten(-1, (-1, 32))
    peak = w.abs().amax(-1, keepdim=True)
    if kind == "q8_block":
        step = peak / 127
        raw = w * torch.where(step > 0, step.reciprocal(), 0.0)
        codes = raw.sign() * torch.floor(raw.abs() + 0.5)
        return codes.to(torch.int8).flatten(1), step.squeeze(-1).half()
    if kind == "mxfp8":
        exponent = torch.ceil(torch.log2(peak / 448)).clamp(-126, 127)
        scale = torch.exp2(exponent)
        stored = (exponent + 127).to(torch.uint8)
    elif kind in ("fp8", "fp8_dot"):
        scale = torch.where(peak > 0, peak / 448, 1.0)
        stored = scale
    else:
        raise ValueError("unknown head encoding")
    fp = (w / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return fp.flatten(1), stored.squeeze(-1)


@triton.jit
def _project(
    x,
    codes,
    scales,
    activation_scale,
    out,
    kind: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    inspect=None,
):
    m = tl.arange(0, 16)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((16, BN), 0.0, tl.float32)
    for t in range(K // BK):
        k = t * BK + tl.arange(0, BK)
        a = tl.load(x + m[:, None] * K + k[None, :], m[:, None] == 0, 0.0)
        b = tl.load(codes + n[:, None] * K + k[None, :])
        if kind == "q8_block" or kind == "mxfp8":
            pos = t * (BK // 32) + tl.arange(0, BK // 32)
            s = tl.load(scales + n[:, None] * (K // 32) + pos[None, :])
            if kind == "mxfp8":
                factor = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            else:
                factor = s.to(tl.float32)
            vals = tl.reshape(b.to(tl.float32), (BN, BK // 32, 32))
            decoded = tl.reshape(vals * factor[:, :, None], (BN, BK)).to(tl.bfloat16)
            if inspect is not None:
                tl.store(inspect + n[:, None] * K + k[None, :], decoded)
            acc = tl.dot(a, tl.trans(decoded), acc)
        elif kind == "fp8_dot":
            acc = tl.dot(a, tl.trans(b), acc, max_num_imprecise_acc=0)
        else:
            acc = tl.dot(a, tl.trans(b.to(tl.bfloat16)), acc)
    if kind == "fp8" or kind == "fp8_dot":
        acc *= tl.load(scales + n)[None, :]
        if kind == "fp8_dot":
            acc *= tl.load(activation_scale)
    tl.store(out + m[:, None] * BN + n[None, :], acc, m[:, None] == 0)


class PackedHead:
    def __init__(self, w, kind):
        if (
            w.ndim != 2
            or w.dtype != torch.bfloat16
            or w.shape[0] % 64
            or w.shape[1] % 128
        ):
            raise ValueError("expected aligned BF16 matrix")
        self.kind = kind
        for i in range(0, len(w), 4096):
            codes, scale = encode(w[i : i + 4096], kind)
            if not i:
                self.codes = codes.new_empty(w.shape)
                self.scale = scale.new_empty((len(w), *scale.shape[1:]))
            self.codes[i : i + 4096].copy_(codes)
            self.scale[i : i + 4096].copy_(scale)
        check(torch.isfinite(self.scale.float()).all(), "nonfinite scales")

    def __call__(self, x):
        if x.shape != (1, self.codes.shape[1]) or x.dtype != torch.bfloat16:
            raise ValueError("expected one BF16 activation row")
        scale = self.scale
        if self.kind == "fp8_dot":
            x, scale = encode(x, self.kind)
        out = x.new_empty((1, len(self.codes)), dtype=torch.float32)
        _project[(len(self.codes) // 64,)](
            x.contiguous(),
            self.codes,
            self.scale,
            scale,
            out,
            self.kind,
            x.shape[1],
            64,
            128,
            num_warps=4,
        )
        return out


def smoke():
    torch.manual_seed(42)
    w = torch.randn(128, 3072, dtype=torch.bfloat16, device="cuda")
    w[0].zero_()
    x = torch.randn(1, 3072, dtype=torch.bfloat16, device="cuda")
    for kind in FORMATS[2:]:
        h = PackedHead(w, kind)
        y = h(x)
        if kind in ("fp8", "fp8_dot"):
            ref = x.float()
            if kind == "fp8_dot":
                a, s = encode(x, kind)
                ref = a.float() * s
            decoded = h.codes.float() * h.scale[:, None]
        else:
            ref = x.float()
            s = h.scale.float()
            if kind == "mxfp8":
                s = torch.exp2(s - 127)
            decoded = (
                (h.codes.float() * s.repeat_interleave(32, dim=1)).bfloat16().float()
            )
        if kind in ("q8_block", "mxfp8"):
            unpacked = torch.empty_like(w)
            _project[(2,)](
                x,
                h.codes,
                h.scale,
                h.scale,
                torch.empty_like(y),
                kind,
                3072,
                64,
                128,
                unpacked,
                num_warps=4,
            )
            check(
                torch.equal(unpacked, decoded.bfloat16()),
                "in-kernel weight reconstruction",
            )
        # Bound absolute error by dot-product magnitude, including cancellation.
        products = ref.double() * decoded.double()
        expected = products.sum(1)
        bound = 8 * torch.finfo(torch.float32).eps * products.abs().sum(1)
        check(((y[0] - expected).abs() <= bound).all(), "FP64 dot cross-check")
        check(y[0, 0].item() == 0, "zero block")
        print(
            "kernel",
            kind,
            "max error",
            float((y[0] - expected).abs().max()),
            flush=True,
        )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    check(
        os.getenv("PCC_NANO_MATH") == "exact"
        and "PCC_NANO_DRAFT_HEAD" not in os.environ,
        "ordinary Exact profile required",
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    guard()
    smoke()
    evidence = json.loads((args.reference / "evidence.json").read_text())
    tok = MistralTokenizer.from_file(str(args.root / "tekken.json"))
    panel = [prompt(tok, text) for text in PANEL]
    profile = execution_id(args.root, "strata-humming", 400000)
    model = Nano(args.root, "strata-humming", 400000)
    draft = Draft(model, args.root)
    graphs = {"bf16": draft.accelerator}
    # Graphs retain device addresses. Keep all proposal weights alive.
    heads = {}
    resources = {"bf16": {"bytes": model.out.nbytes, "extra_weight_bytes": 0}}
    for kind in FORMATS[1:]:
        guard()
        start = stamp()
        h = (
            RowInt8(model.out, logits=True)
            if kind == "int8"
            else PackedHead(model.out, kind)
        )
        encode_seconds = stamp() - start
        heads[kind] = h
        size = h.codes.nbytes + h.scale.nbytes
        resources[kind] = {
            "bytes": size,
            "extra_weight_bytes": size,
            "encode_seconds": encode_seconds,
        }
        private = copy(draft)
        private.target = SimpleNamespace(embed=model.embed, fast_head=h)
        graphs[kind] = DraftGraphs(private)
        print("captured", kind, size, guard(), flush=True)
    measured = []
    for rep in range(6):
        for i, ids in enumerate(panel):
            offset = (rep + i) % len(FORMATS)
            order = FORMATS[offset:] + FORMATS[:offset]
            for kind in order if rep % 2 == 0 else reversed(order):
                draft.accelerator = graphs[kind]
                s = Session(model, draft, profile)
                s.feed(ids, defer=True)
                start = stamp()
                tokens, windows = predict(s, 192)
                seconds = stamp() - start
                check(
                    [tokens, state(s)] == evidence[f"panel-mtp-{i}"],
                    f"{kind} mismatch {i}",
                )
                if rep:
                    measured.append(
                        {
                            "rep": rep,
                            "prompt": i,
                            "format": kind,
                            "n": len(tokens),
                            "windows": windows,
                            "decode": seconds,
                            "free": guard(),
                        }
                    )
        print("trial", rep, flush=True)
    with args.out.open("x") as f:
        json.dump(
            {"profile": profile, "resources": resources, "measurements": measured},
            f,
            indent=2,
        )
    print("PASS", len(measured), flush=True)


if __name__ == "__main__":
    main()
