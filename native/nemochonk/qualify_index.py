"""Compare Nano selection on live PCC projections with pinned Mistral operators."""

import argparse
import ast
import importlib.util
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

import nano
from continuation import Image, Session
from mtp import Draft
from profile_nano import execution_id
from qualify_reference import source
from qualify_sparse import official


def reference(folder, work):
    kernels = folder / "vllm/models/mistral/mistral_large5/nvidia"
    text = source(
        kernels / "indexer.py",
        "7e607d6784a8769412380b61772610e874ef118abe80db49052ed89224cf87f4",
    )
    tests = source(
        folder / "tests/kernels/attention/test_deepgemm_attention.py",
        "1c30c6acebcb5af42029f45cf58677755ecfd151a3e16846ab08302669e32e30",
    )
    parts = ["import torch, triton, triton.language as tl"]
    names = {
        "_ue8m0_scale_from_amax",
        "_fused_indexer_q_quant_scale_kernel",
        "_fp8_quant_and_cache_write",
        "_fused_indexer_k_norm_cache_kernel",
        "_ref_fp8_mqa_logits",
    }
    for src in (text, tests):
        for node in ast.parse(src).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                parts.append("\n".join(src.splitlines()[first - 1 : node.end_lineno]))
    path = work / "index_reference.py"
    path.write_text("\n\n".join(parts))
    spec = importlib.util.spec_from_file_location("index_reference", path)
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    ops.attn = official(kernels, work)
    return ops


def quantize(ops, b, inputs, count):
    q = inputs["wq_b"][:count].view(count, 4, 128)
    weights = inputs["weights_proj"][:count]
    fp8 = torch.float8_e4m3fn
    codes = torch.empty_like(q, dtype=fp8)
    scaled = torch.empty_like(weights, dtype=torch.float32)
    ops._fused_indexer_q_quant_scale_kernel[(count, 4)](
        q,
        q.stride(0),
        q.stride(1),
        weights,
        weights.stride(0),
        codes,
        codes.stride(0),
        codes.stride(1),
        scaled,
        scaled.stride(0),
        q,
        0,
        512**-0.5,
        1e-10,
        4,
        128,
        128,
        -448.0,
        448.0,
        False,
        1,
        256,
        num_warps=1,
    )
    k = inputs["wk"][:count]
    # One row per block keeps the original scale adjacent to the codes.
    packed = torch.empty((count, 132), device=q.device, dtype=torch.uint8)
    prefix = "attention.indexer.k_norm."
    ops._fused_indexer_k_norm_cache_kernel[(count,)](
        k,
        k.stride(0),
        b.w[prefix + "weight"],
        b.w[prefix + "bias"],
        1e-6,
        torch.arange(count, device=q.device),
        count,
        packed.view(fp8),
        packed.view(torch.float32),
        1,
        132,
        1e-10,
        128,
        128,
        False,
        448.0,
        False,
        num_warps=1,
    )
    return codes, scaled, packed


def check(ops, b, runtime, inputs, q, cache, ids, out):
    n = len(q)
    pos = runtime.position
    idx = runtime.cache[b.layer][1][: pos + n]
    codes, weights, fresh = quantize(ops, b, inputs, n)
    mismatch = int((idx[pos:] != fresh).sum())
    # The saved prefix is a shared input. Newly written rows use the
    # reference key kernel so discrepancies also propagate into ranking.
    keys = torch.cat((idx[:pos], fresh))
    k = keys[:, :128].view(torch.float8_e4m3fn).float() * keys[:, 128:].view(
        torch.float32
    )
    rows = torch.arange(n, device=q.device)
    limit = pos + rows + 1
    if (ids < 0).any() or (ids >= limit[:, None]).any():
        raise AssertionError("selected a future key or padding")
    if (ids.sort(1).values.diff(dim=1) == 0).any():
        raise AssertionError("duplicate selected positions")
    # Bound temporary allocations while checking every query. The reference
    # multiplies unscaled Q codes by K and folds each query scale into its
    # head weight. Resolve ties by position using Nano's stable sort policy.
    ranked = []
    gaps = []
    for start in range(0, n, 16):
        group = slice(start, start + 16)
        bounds = limit[group].int()
        score = ops._ref_fp8_mqa_logits(
            codes[group], k, weights[group], torch.zeros_like(bounds), bounds
        )
        wanted = score.argsort(dim=1, descending=True, stable=True)[:, :2048].int()
        gaps.append(
            (score.gather(1, wanted.long()) - score.gather(1, ids[group].long()))
            .abs()
            .max()
        )
        ranked.append(wanted)
    expected = torch.cat(ranked)
    wrong_order = int((expected != ids).sum())
    missing = int((ids.sort(1).values != expected.sort(1).values).any(1).sum())
    op = (
        ops.attn.triton_sparse_mqa_fwd
        if b.layer == -1
        else ops.attn.triton_sparse_mqa_fp8_fwd
    )
    # Nano reduces 2048 selected rows in 16 groups of 128. The release
    # chooses the group count using GPU size and query batch length.
    args = (q.contiguous(), cache[:, None], expected[:, None], 1 / 16)
    want = op(*args, num_splits=16)[0].reshape_as(out)
    err = (want.float() - out.float()).abs()
    default = op(*args)[0].reshape_as(out)
    default_err = (default.float() - out.float()).abs()
    if not torch.isfinite(default_err).all():
        raise AssertionError("non-finite default attention comparison")
    print(
        json.dumps(
            {
                "layer": b.layer,
                "position": pos,
                "count": n,
                "checked": n,
                "key_bytes_changed": mismatch,
                "order_changes": wrong_order,
                "sets_changed": missing,
                "score_gap": torch.stack(gaps).max().item(),
                "attention_error": err.max().item(),
                "default_attention_error": default_err.max().item(),
                "default_changed": int(torch.count_nonzero(default_err)),
            }
        ),
        flush=True,
    )
    return not (wrong_order or mismatch or torch.count_nonzero(err).item())


@torch.inference_mode()
def evaluate(session, history, ops, tokens):
    sparse = nano.Block.sparse
    linear = nano.Block.linear
    checks = []
    coverage = set()

    def observe(b, x, runtime, *, cache_only=False):
        if cache_only:
            return sparse(b, x, runtime, cache_only=True)
        inputs = {}

        def project(block, rows, name):
            result = linear(block, rows, name)
            if name.startswith("attention.indexer."):
                inputs[name.split(".")[-1]] = result
            return result

        backend = b.ops if b.ops else nano
        attend = backend.attend

        def selection(q, cache, ids):
            out = attend(q, cache, ids)
            coverage.add((b.layer, len(q)))
            checks.append(check(ops, b, runtime, inputs, q, cache, ids, out))
            return out

        with (
            patch.object(nano.Block, "linear", project),
            patch.object(backend, "attend", selection),
        ):
            return sparse(b, x, runtime)

    with patch.object(nano.Block, "sparse", observe):
        width = min(256, session.model.capacity - session.model.position)
        if session.model.position < 2049 or width < 8:
            raise ValueError("need a ranked prefix with room for eight inputs")
        parent = session.current
        tokens = tokens[-width:]
        session.feed(tokens, defer=True)
        session.restore(parent, history)
        session.generate(8, defer=True)
        session.restore(parent, history)
        session.model.forward([tokens[0]])
        required = {
            (block.layer, width)
            for block in session.model.blocks
            if block.kind == "*"
            for width in (1, 4, len(tokens))
        }
        required.add((-1, 1))
        if not required.issubset(coverage):
            raise AssertionError(
                f"missing layer/width cases: {sorted(required - coverage)}"
            )
    if not checks or not all(checks):
        raise AssertionError(
            f"{len(checks) - sum(checks)} mismatches in {len(checks)} observations"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "store"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--record",
        type=Path,
        help="PCC restart record, otherwise read a standalone prefix directory",
    )
    parser.add_argument("--capacity", type=int, default=409600)
    parser.add_argument("--profile", choices=("wide", "strata"), default="wide")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as folder:
        ops = reference(args.source, Path(folder))
        if args.record is not None:
            from server import open_model

            record = json.loads(args.record.read_text())
            snapshot = record["forks"][0]["tip"]
            api = open_model(
                args.root,
                args.profile,
                args.store,
                draft=True,
                serving=True,
                capacity=args.capacity,
            )
            try:
                with api.materialize(snapshot) as (session, _):
                    evaluate(session, api.history(snapshot), ops, record["ids"])
            finally:
                api.backend.close()
        else:
            history = json.loads((args.store / "history.json").read_text())
            profile = execution_id(args.root, args.profile, args.capacity)
            model = nano.Nano(args.root, args.profile, args.capacity)
            session = Session(model, Draft(model, args.root), profile)
            image = Image.load(args.store / "prefix.state", session, history)
            session.restore(image, history)
            evaluate(session, history, ops, history)


if __name__ == "__main__":
    main()
