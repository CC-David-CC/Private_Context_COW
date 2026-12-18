"""Short teacher-forced comparison. Both paths share the loaded weight tensors."""

import argparse
import ast
import hashlib
import importlib.util
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

import nano
from qualify_sparse import official
from weights import Release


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
    prep_src = source(
        folder / "gdp_decode_prep.py",
        "6207b13ba60af30d79994c12d1421cf186708fe38e83c0240914dd4c64ad9ffe",
    )
    norm_src = source(
        fla / "layernorm_guard.py",
        "b543cfbe6d281342587179e26419888ee99ef08b0be382b5d792ca42aaa152d6",
    )
    wide_src = source(
        folder / "wide_residual.py",
        "205ecdd61cec3f3367ffc29d70ae45471ff813d023942a2a001a738d3cf8faea",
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
        "from triton.language.extra.cuda import libdevice as tldevice",
        prep_src[
            prep_src.index("@triton.jit\ndef _conv") : prep_src.index(
                "@triton.jit\ndef _out_offsets"
            )
        ],
        norm_src[
            norm_src.index("@triton.heuristics") : norm_src.index(
                "def calc_rows_per_block"
            )
        ],
        wide_src[
            wide_src.index("@triton.jit\ndef _rms_norm_store") : wide_src.index(
                "_Outputs ="
            )
        ],
        """@triton.jit
def _one(X,H,W,slot):
    _conv(X,16896,H,50688,1,16896,W,slot,1,slot,slot,-1,0,tl.program_id(0),X,X,1,1,16896,256,False,False,True,False,24,128,24,64,3)
""",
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
    # One real slot, three rows of causal history, no padding or speculative inputs.
    y = x.contiguous().clone()
    history = hist.clone()
    slot = torch.zeros(1, dtype=torch.int32, device=x.device)
    for row in y:
        ref_ops._one[(66,)](row, history, conv, slot)
    q, k, v = y.split([3072, 9216, 4608], -1)
    return (
        q.reshape(-1, 24, 128),
        k.reshape(-1, 24, 3, 128),
        v.reshape(-1, 24, 3, 64),
    ), history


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


def projection(x, w):
    # The reference can run the physical four-row schedule or the conventional
    # one-row GEMV. Only real positions enter the recurrence and the KV cache.
    if ref_ops.fixed_width and len(x) < 4:
        return F.linear(F.pad(x, (0, 0, 0, 4 - len(x))), w)[: len(x)]
    return F.linear(x, w)


def linear(b, x, n):
    key = n + ".weight"
    if key in b.mx:
        x = quant(x).bfloat16()
    return projection(x, b.w[key])


def gdp(b, x, st):
    w = b.w
    n = len(x)
    raw, gate = projection(x, b.qkvg).split([16896, 1536], -1)
    d, beta = projection(x, b.db).split([24, 72], -1)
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
    z = torch.cat(y).reshape(n, 1536)
    y = torch.empty_like(z)
    r = torch.empty(n * 24, device=z.device)
    ref_ops.layer_norm_fwd_kernel[(n, 24)](
        z,
        y,
        w["attention.o_norm.weight"],
        None,
        gate,
        None,
        r,
        z.stride(0),
        y.stride(0),
        gate.stride(0),
        64,
        n,
        64,
        1e-5,
        BLOCK_N=64,
        ROWS_PER_BLOCK=1,
        NORM_BEFORE_GATE=False,
        IS_RMS_NORM=True,
        ACTIVATION="silu",
        num_warps=1,
    )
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
    scores = projection(x.float(), w["gate.weight"])
    weights, ids = ref_ops.sigmoid_bias_topk(
        scores, w["router_biases"], 10, 3.16, "score"
    )
    latent = linear(b, x, "routed_expert_down_proj")
    outputs = []
    for i in range(10):
        z = latent
        index = ids[:, i].long()
        for j in range(2):
            if b.indexed is None:
                codes, scales = b.experts[j]
                a = decode(codes[index], scales[index])
            else:
                # The transformed GPU arena has a different physical layout.
                # Read only the selected experts from the original shards.
                keys = [
                    f"layers.{b.layer}.experts.{e}.w{j + 1}." for e in index.tolist()
                ]
                codes, scales = [
                    torch.stack([ref_ops.release.read(k + suffix) for k in keys]).cuda()
                    for suffix in ("weight", "weight_scale")
                ]
                a = decode(codes, scales)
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


def wide(s, logit, w, update=None, write=None, retention=None):
    s = s.contiguous()
    n = len(s)
    out = s.new_empty(n, 3072)
    v = torch.empty_like(s)
    u = update if update is not None else out
    ref_ops._fused_wide_read_rms_norm_kernel[(n,)](
        s,
        logit,
        w,
        out,
        out,
        out,
        logit,
        w,
        out,
        out,
        out,
        u,
        u,
        write if write is not None else logit,
        retention if retention is not None else logit,
        v,
        n,
        s.stride(0),
        3072,
        3072,
        u.stride(0),
        0,
        1e-5,
        1e-5,
        0.1,
        3,
        3072,
        4096,
        True,
        False,
        False,
        False,
        False,
        update is not None,
        False,
        False,
        num_warps=16,
        enable_fp_fusion=False,
    )
    return v, out


def block(b, s, st):
    w = b.w

    def read(prefix, n):
        return wide(s, b.raw[prefix + ".read_logit"], w[n + ".weight"])[1]

    def update(tag, out):
        base = tag + "_connection.writer."
        return wide(
            s,
            b.raw["attention_connection.reader.read_logit"],
            w["attention_norm.weight"],
            out,
            b.raw[base + "write_logit"],
            b.raw[base + "discount.retention_logit"],
        )[0]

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
                "propagated_state": [
                    diff(a, c) for a, c in zip(current, prior[l], strict=True)
                ],
                "state": [diff(a, c) for a, c in zip(current, correct, strict=True)],
            }
            if route:
                ids, weights = model.trace[l]
                row.update(
                    ids=int((ids[:n] != route[0]).sum()),
                    weight=diff(weights[:n], route[1]),
                    propagated_weights=diff(weights[:n], r[1]),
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
        final = wide(ref, model.final_logit, model.final)[1]
        oracle = F.linear(final.float(), model.out.float())
        h = model.readout(actual)
        target = nano.linear_rows(h, model.out, logits=True, ops=model.ops)[:n]
        result = {
            "pos": pos,
            "readout": diff(h[:n], final),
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
    layers_checked = [r for r in rows if "l" in r]
    metrics = {
        "positions": pos,
        "matches": matches,
        "stream_mismatches": sum(r["propagated"]["mismatch"] for r in layers_checked),
        "state_mismatches": sum(
            t["mismatch"] for r in layers_checked for t in r["propagated_state"]
        ),
        "routing_id_mismatches": sum(
            r.get("propagated_ids", 0) for r in layers_checked
        ),
        "routing_weight_mismatches": sum(
            r["propagated_weights"]["mismatch"]
            for r in layers_checked
            if "propagated_weights" in r
        ),
        "readout_mismatches": sum(r["readout"]["mismatch"] for r in logs),
        "max_logit_error": max(r["logits"]["max"] for r in logs),
        "mean_logit_error": sum(r["logits"]["mean"] * len(r["actual"]) for r in logs)
        / pos,
    }
    print(Path(filename).name, json.dumps(metrics), flush=True)
    return metrics


def check_fixture(metrics):
    for key, value in metrics.items():
        if key.endswith("_mismatches") and value:
            raise AssertionError(f"{key} = {value}")
    if metrics["matches"] != metrics["positions"]:
        raise AssertionError("reference top token differs")
    if metrics["max_logit_error"] > 1e-4:
        raise AssertionError("fixture logit error exceeds 1e-4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("library")
    p.add_argument("prompts", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("fla", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--suite", action="store_true", help="Also compare the two other short prompts"
    )
    p.add_argument(
        "--check", action="store_true", help="Check the fixed-width regression fixtures"
    )
    args = p.parse_args()
    args.output.mkdir(mode=0o700)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        ref_ops = reference(args.source, args.fla, Path(tmp))
        if args.library == "strata-humming":
            ref_ops.release = stack.enter_context(Release(args.root))
        ref_ops.fixed_width = True
        model = nano.Nano(args.root, args.library)
        ids = json.loads(args.prompts.read_text())[0]["ids"]
        if len(ids) != 27:
            p.error("expected the 27-token benchmark prompt")
        results = [
            compare(model, ids, [4] * 6 + [3], str(args.output / "prefill")),
            compare(model, ids, [4] + [1] * 4, str(args.output / "incremental")),
        ]
        if args.suite:
            for i, row in enumerate(json.loads(args.prompts.read_text())[1:], 1):
                seq = row["ids"]
                widths = [min(4, len(seq) - j) for j in range(0, len(seq), 4)]
                results.append(
                    compare(model, seq, widths, str(args.output / f"extra-{i}"))
                )
        ref_ops.fixed_width = False
        compare(model, ids, [4] + [1] * 4, str(args.output / "unpadded"))
        if args.check:
            for result in results:
                check_fixture(result)
