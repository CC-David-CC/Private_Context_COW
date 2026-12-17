"""Short teacher-forced comparison. Both paths share the loaded weight tensors."""

import argparse
import ast
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

import nano
from qualify_sparse import official


def source(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unrecognized reference source {path.name}")
    return data.decode()


def reference(folder, fla, tmp):
    """Load the pinned release's router, FLA recurrent step and sparse kernels."""
    router = source(
        folder / "moe.py",
        "4a1eeb196129d38ae5d60f25ab56096e0ea967b0be123df62cde865e15f0c620",
    )
    cache = source(
        folder / "sparse_mqa_fp8_cache.py",
        "70d081f5ec0da86099d793f73c5234992c454a0e88688a038244667abceb2b50",
    )
    gdp = source(
        folder / "gdp.py",
        "9ebe8e459f49a91a97efcae263511f48df8dcc3a25cf14b0d84a7f399059f3b9",
    )
    recurrent = source(
        fla / "fused_recurrent.py",
        "0e9da0158383f5c15526e42e752e9b1f2d1c7e3a0d06cfd73bfa070936d1a9e2",
    )
    # Include the generic FLA forward path only. The packed entry points
    # use separate platform-specific launch heuristics.
    nodes = ast.parse(recurrent).body
    functions = {
        "fused_recurrent_gated_delta_rule_fwd_kernel",
        "fused_recurrent_gated_delta_rule_fwd",
        "FusedRecurrentFunction",
        "fused_recurrent_gated_delta_rule",
    }
    pieces = [
        "import torch, triton, triton.language as tl",
        "from typing import Literal",
        "from torch.nn import functional as F",
        "exp, log = tl.exp, tl.log",
    ]
    for node in nodes:
        if getattr(node, "name", None) in functions:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            pieces.append(
                "\n".join(recurrent.splitlines()[start - 1 : node.end_lineno])
            )
    for node in ast.parse(gdp).body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_expand_householder_updates",
            "_householder_step_offsets",
            "gated_delta_net_decode",
            "compute_log_decay",
        }:
            pieces.append(ast.get_source_segment(gdp, node))
    pieces.append(
        router[
            router.index("RouterBiasSpace =") : router.index("def sigmoid_bias_routing")
        ]
    )
    pieces.append(cache.replace("from vllm.triton_utils import tl, triton", ""))
    path = tmp / "oracle.py"
    path.write_text("\n\n".join(pieces))
    spec = importlib.util.spec_from_file_location("oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.attend = official(folder, tmp).triton_sparse_mqa_fp8_fwd
    return module


def prep(x, hist, conv):
    window = torch.cat([hist, x])
    y = F.silu((window.unfold(0, 4, 1).float() * conv.float()).sum(-1)).bfloat16()
    q, k, v = y.split([3072, 9216, 4608], -1)
    return (
        q.reshape(-1, 24, 128),
        k.reshape(-1, 24, 3, 128),
        v.reshape(-1, 24, 3, 64),
    ), window[-3:].clone()


def decode(packed, ex):
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    val = torch.stack([packed & 15, packed >> 4], -1).flatten(-2).long()
    sign = torch.where(val >= 8, -1.0, 1.0)
    return sign * lut[val & 7] * torch.exp2(ex.float() - 127).repeat_interleave(32, -1)


def quant(x):
    groups = x.float().view(len(x), -1, 32)
    scale = torch.exp2(
        torch.ceil(
            torch.log2(groups.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448)
        )
    )
    return ((groups / scale).to(torch.float8_e4m3fn).float() * scale).reshape_as(x)


def norm(x, w):
    z = x.float()
    return F.rms_norm(z, (z.size(-1),), w.float(), 1e-5).bfloat16()


def linear(b, x, n):
    key = n + ".weight"
    if key in b.mx:
        x = quant(x).bfloat16()
    return F.linear(x, b.w[key])


def gdp(b, x, st):
    w = b.w
    n = len(x)
    raw, gate = F.linear(x, b.qkvg).split([16896, 1536], -1)
    d, beta = F.linear(x, b.db).split([24, 72], -1)
    g = ref_ops.compute_log_decay(
        w["attention.decay.A_log"], d, w["attention.decay.dt_bias"], None
    )
    (q, k, v), history = prep(raw, st[0], b.conv)
    state = torch.stack((torch.zeros_like(st[1]), st[1]))
    slot = torch.tensor([[1]], device=x.device, dtype=torch.int32)
    offsets = torch.tensor([0, 1], device=x.device, dtype=torch.int32)
    y = []
    beta = beta.float().sigmoid().view(n, 24, 3)
    for i in range(n):
        y.append(
            ref_ops.gated_delta_net_decode(
                *(a[i : i + 1] for a in (q, k, v, g, beta)), state, slot, offsets
            )
        )
    h = torch.cat(y).reshape(n, -1).float() * F.silu(gate.float())
    h = h.view(n, 24, 64)
    y = (
        F.rms_norm(h, (64,), eps=1e-5) * w["attention.o_norm.weight"].view(24, 64)
    ).bfloat16()
    return linear(b, y.flatten(1), "attention.wo"), (history, state[1].clone())


def sparse(b, x, st):
    q, k, v = [linear(b, x, "attention.w" + a) for a in "qkv"]
    n = len(x)
    pos = len(st[0])
    assert pos + n <= 2048
    cache = torch.zeros(32, 64, 528, device=x.device, dtype=torch.uint8)
    cache.view(-1, 528)[:pos] = st[0]
    ref_ops.write_fp8_rows(
        k.contiguous(),
        v.contiguous(),
        cache,
        torch.arange(pos, pos + n, device=x.device),
    )
    cols = torch.arange(2048, device=x.device, dtype=torch.int32)
    ids = torch.where(cols[None, :] <= cols[pos : pos + n, None], cols, -1)[:, None, :]
    out = ref_ops.attend(q.view(n, 16, 256), cache.view(-1, 1, 528), ids, 1 / 16)[0]
    return linear(b, out.reshape(n, -1), "attention.wo"), (
        cache.view(-1, 528)[: pos + n].clone(),
    )


def moe(b, x):
    w = b.w
    scores = F.linear(x.float(), w["gate.weight"])
    weights, ids = ref_ops.sigmoid_bias_topk(
        scores, w["router_biases"], 10, 3.16, "score"
    )
    latent = linear(b, x, "routed_expert_down_proj")
    outputs = []
    for i in range(10):
        z = latent
        for j, (codes, scales) in enumerate(b.experts):
            index = ids[:, i].long()
            a = decode(codes[index], scales[index])
            z = (
                torch.bmm(a.double(), quant(z).double().unsqueeze(2))
                .squeeze(-1)
                .bfloat16()
            )
            if not j:
                z = act(z)
        outputs.append(z.float() * weights[:, i, None])
    y = torch.stack(outputs, 1).sum(1).bfloat16()
    return (
        linear(b, norm(y, w["routed_expert_norm.weight"]), "routed_expert_up_proj"),
        ids,
        weights,
    )


def act(x):
    return (torch.relu(16 * torch.tanh(x.float() / 16)) ** 2).bfloat16()


def block(b, s, st):
    w = b.w

    def read(prefix, n):
        mix = torch.einsum("d,ndh->nh", w[prefix + ".read_logit"].float(), s.float())
        return norm(mix.bfloat16(), w[n + ".weight"])

    def update(tag, out):
        base = tag + "_connection.writer."
        return (
            s.float() * w[base + "discount.retention_logit"][None, :, None]
            + out.float()[:, None] * w[base + "write_logit"][None, :, None]
        ).bfloat16()

    shortcut = (
        read("shortcut_moe_reader", "shortcut_moe_pre_norm") if b.ffn == "E" else None
    )
    x = read("attention_connection.reader", "attention_norm")
    out, after = (gdp if b.kind == "M" else sparse)(b, x, st)
    s = update("attention", out)
    route = None
    if b.ffn:
        x = read("ffn_connection.reader", "ffn_norm")
        prefix = "shared_experts" if shortcut is not None else "ffn.ffn"
        out = linear(b, act(linear(b, x, prefix + ".w1")), prefix + ".w2")
        if shortcut is not None:
            y, ids, weights = moe(b, shortcut)
            out = out.float() + y.float()
            route = (ids, weights)
        s = update("ffn", out)
    return s, after, route


def diff(x, y):
    delta = (x.float() - y.float()).abs()
    assert delta.isfinite().all()
    return {
        "max": delta.max().item(),
        "mean": delta.mean().item(),
        "mismatch": int((delta != 0).sum()),
    }


@torch.inference_mode()
def compare(model, sequence, windows, filename):
    model.reset()
    model.trace = {}
    prior = {}
    rows = []
    fixtures = []
    layers = {}
    pos = 0
    for n in windows:
        tokens = sequence[pos : pos + n]
        assert len(tokens) == n
        model.active = n
        ref = model.embed[tokens, None, :].repeat(1, 3, 1)
        actual = F.pad(ref, (0, 0, 0, 0, 0, 4 - n))
        for b in model.blocks:
            l = b.layer
            cache = model.cache[l]
            before = cache if b.kind == "M" else (cache[0][:pos],)
            synced, correct, route = block(b, actual[:n].contiguous(), before)
            if l not in prior and torch.equal(ref, actual[:n]):
                ref, prior[l], r = synced, correct, route
            else:
                ref, prior[l], r = block(b, ref, prior.get(l, before))
            actual = b(actual, model)
            current = cache if b.kind == "M" else (cache[0][: pos + n],)
            row = {
                "l": l,
                "pos": pos,
                "n": n,
                "isolated": diff(actual[:n], synced),
                "propagated": diff(actual[:n], ref),
                "state": [diff(a, c) for a, c in zip(current, correct, strict=True)],
            }
            if route:
                ids, weights = model.trace[l]
                row.update(
                    ids=int((ids[:n] != route[0]).sum()),
                    weight=diff(weights[:n], route[1]),
                    propagated_ids=int((ids[:n] != r[0]).sum()),
                )
            # Retain small, complete operator examples alongside error summaries.
            # All tensors are cloned so no mutable cache or full shard is serialized.
            if pos == 0 and l in (0, 5, 7, 70):

                def snapshot(tensors):
                    return tuple(t.detach().cpu().clone() for t in tensors)

                layers[l] = {
                    "native_streams": snapshot((actual[:n],))[0],
                    "reference_streams": snapshot((ref,))[0],
                    "native_state": snapshot(current),
                    "reference_state": snapshot(prior[l]),
                    "native_routing": snapshot((ids[:n], weights[:n])) if route else (),
                    "reference_routing": snapshot(r) if route else (),
                }
            rows.append(row)
        mix = torch.einsum("d,ndh->nh", model.factors.float(), ref.float()).bfloat16()
        oracle = F.linear(norm(mix, model.final).float(), model.out.float())
        h = nano.rms(
            (actual.float() * model.factors.float()[:, None]).sum(1).bfloat16(),
            model.final,
        )
        target = nano.linear_rows(h, model.out, logits=True)[:n]
        result = {
            "pos": pos,
            "logits": diff(target, oracle),
            "actual": target.argmax(-1).tolist(),
            "reference": oracle.argmax(-1).tolist(),
            "cosine": F.cosine_similarity(target, oracle).tolist(),
        }
        print(result, flush=True)
        rows.append(result)
        fixtures.append((target.cpu(), oracle.cpu()))
        model.position += n
        pos += n
        Path(filename + ".json").write_text(json.dumps(rows))
    model.reset()
    for n, (target, oracle) in zip(windows, fixtures, strict=True):
        actual = model.forward(sequence[model.position : model.position + n])
        assert torch.equal(target, actual.cpu()), diff(target, actual.cpu())
    torch.save(
        {"logits": fixtures, "layers": layers, "tokens": sequence[:pos]},
        filename + ".pt",
    )
    logs = [r for r in rows if "logits" in r]
    matches = sum(
        x == y for r in logs for x, y in zip(r["actual"], r["reference"], strict=True)
    )
    print(
        "verified native positions",
        pos,
        "reference top-1 matches",
        matches,
        "max absolute error",
        max(r["logits"]["max"] for r in logs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("library")
    p.add_argument("prompts", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("fla", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(mode=0o700)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp:
        ref_ops = reference(args.source, args.fla, Path(tmp))
        model = nano.Nano(args.root, args.library)
        ids = json.loads(args.prompts.read_text())[0]["ids"]
        if len(ids) != 27:
            p.error("expected the 27-token benchmark prompt")
        compare(model, ids, [4] * 6 + [3], str(args.output / "prefill"))
        compare(model, ids, [4] + [1] * 4, str(args.output / "incremental"))
