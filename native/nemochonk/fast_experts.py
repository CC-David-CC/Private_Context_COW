"""SM120 indexed MXFP4 expert projections for the experimental Humming profile."""

import torch
import triton
import triton.language as tl


@triton.jit
def _order(
    ids, sorted_ids, experts, length, count, TILE: tl.constexpr, WIDTH: tl.constexpr
):
    # One program per expert. The router guarantees ten distinct IDs per row.
    expert = tl.program_id(0)
    offsets = tl.arange(0, WIDTH)
    match = tl.load(ids + offsets, offsets < count, other=-1) == expert
    selected = match.to(tl.int32)
    size = tl.sum(selected, 0)
    if size > 0:
        blocks = tl.cdiv(size, TILE)
        base = tl.atomic_add(length, blocks * TILE)
        index = tl.cumsum(selected, 0) - 1
        tl.store(sorted_ids + base + index, offsets, match)
        pad = tl.arange(0, TILE)
        tl.store(sorted_ids + base + size + pad, count, size + pad < blocks * TILE)
        jobs = tl.arange(0, WIDTH)
        tl.store(experts + base // TILE + jobs, expert, jobs < blocks)


def order(ids, tile):
    count = ids.numel()
    if (
        ids.shape[1] != 10
        or len(ids) > 256
        or not ids.is_contiguous()
        or tile <= 0
        or tile & (tile - 1)
    ):
        raise ValueError("unexpected route shape or tile")
    limit = min(count * tile, count + 512 * (tile - 1))
    args = {"device": ids.device, "dtype": torch.int32}
    sorted_ids = torch.empty(limit, **args)
    experts = torch.empty(triton.cdiv(limit, tile), **args)
    length = torch.zeros((), **args)
    width = max(32, triton.next_power_of_2(count))
    _order[(512,)](
        ids,
        sorted_ids,
        experts,
        length,
        count,
        tile,
        width,
        num_warps=1 if width <= 256 else 4,
    )
    return {
        "sorted_ids": sorted_ids,
        "expert_ids": experts,
        "num_tokens_padded": length,
    }


CONFIG = {"gemm_type": "indexed", "use_batch_invariant": True}


def pack(w, sc):
    from humming import dtypes
    from humming.layer import HummingLayer

    with torch.device(w.device):
        layer = HummingLayer(
            shape_n=w.shape[1],
            shape_k=w.shape[2] * 2,
            num_experts=512,
            weight_config={"quant_method": "mxfp4"},
            input_config={
                "dtype": dtypes.float8e4m3,
                "group_size": 32,
                "scale_dtype": dtypes.float8e8m0,
            },
            torch_dtype=torch.bfloat16,
        )
    missing, extra = layer.load_state_dict(
        {"weight": w, "weight_scale": sc}, strict=False
    )
    if set(missing) != {"locks"} or extra:
        raise ValueError("Unexpected Humming MXFP4 parameters")
    layer.transform()
    return layer


class Indexed:
    def __init__(self, ops, experts):
        from humming.tune import get_heuristics_config

        # Reuse the owned GPU arena. Only the packed layout changes, and
        # the original safetensors are never mapped for writing.
        self.ops = ops
        self.layers = []
        for w, sc in experts:
            layer = pack(w, sc)
            for name, dest in [("weight", w), ("weight_scale", sc)]:
                src = getattr(layer, name)
                if src.nbytes != dest.nbytes or not src.is_contiguous():
                    raise ValueError("Humming changed the storage size")
                view = dest.view(src.dtype).view_as(src)
                view.copy_(src)
                setattr(layer, name, torch.nn.Parameter(view, requires_grad=False))
            # A single launch plan for all prefill, decode and verify rows.
            plan = get_heuristics_config(layer.humming_config, shape_m=2560, **CONFIG)
            self.layers.append((layer, plan))

    def routed(self, x, logits, bias):
        weights, ids = self.ops.route(logits, bias)
        routing = {}
        for i, (layer, plan) in enumerate(self.layers):
            tile = plan["block_shape"][0]
            if tile not in routing:
                routing[tile] = order(ids, tile)
            x = layer(
                x,
                **routing[tile],
                top_k=1 if i else 10,
                compute_config=CONFIG,
                tuning_config=plan,
            ).view(-1, layer.shape_n)
            if i == 0:
                x = self.ops.activate(x)
        return self.ops.combine(x, weights), ids, weights
