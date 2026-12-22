"""Decode four draft matrices with the existing scaled FP8 kernels."""

from copy import copy

import torch

from nano_speed import reserve
from pack_reconstruction import encode, expand

MATRICES = {
    "attention.wq.weight": (4096, 3072),
    "attention.wo.weight": (3072, 4096),
    "shared_experts.w1.weight": (4096, 3072),
    "shared_experts.w2.weight": (3072, 4096),
}


def checked_codes(dense, scale):
    # The loader already expanded the release codes. Refuse any change,
    # including the sign of a zero, before constructing a single graph.
    codes = encode(dense, scale)
    if not torch.equal(expand(codes, scale).view(torch.int16), dense.view(torch.int16)):
        raise ValueError("draft projection failed bitwise reconstruction")
    return codes


def build(block, release, factory):
    if block.layer != -1 or block.packed or not MATRICES.keys() <= block.mx:
        raise ValueError("expected a fresh scaled Nano draft block")
    view = copy(block)
    view.packed = {}
    for key, shape in MATRICES.items():
        w = block.w[key]
        if tuple(w.shape) != shape:
            raise ValueError("unexpected Nano draft projection shape")
        scale_name = "mtp_layers.0." + key.removesuffix(".weight") + ".qscale_weight"
        scale = release.read(scale_name).to(w.device)
        packed = factory(checked_codes(w, scale), scale)
        packed.tile()
        view.packed[key] = packed
    return view


@torch.inference_mode()
def install(draft, root):
    from reconstruction import Projection
    from weights import Release

    if (
        draft is None
        or draft.position
        or draft.target.position
        or draft.target.math != "exact"
        or draft.target.fast_head is not None
    ):
        raise ValueError("draft FP8 requires a fresh Exact workspace")
    reserve()
    with Release(root) as release:
        block = build(draft.block, release, Projection)
    reserve()
    # Both the captured FFN and the index-aware sparse copy are built later.
    # Their shared packed tensors must live for the lifetime of those graphs.
    draft.block = block
