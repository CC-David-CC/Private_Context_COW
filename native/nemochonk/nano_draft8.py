"""Experimental INT8 proposal head with a separate exact verification head."""

import os
from copy import copy
from types import SimpleNamespace

import torch

from nano_head import RowInt8
from nano_speed import DraftGraphs, reserve


@torch.inference_mode()
def install(draft):
    if (
        draft is None
        or draft.target.math != "exact"
        or draft.target.fast_head is not None
    ):
        raise ValueError("INT8 proposals require exact target verification and MTP")
    if draft.position or draft.target.position:
        raise ValueError("configure the draft before consuming any input")
    reserve()
    # Capture with a private view. Never swap the target's actual output head.
    if "PCC_NANO_INT8_RECONSTRUCTION" in os.environ:
        from int8_companion import Prepacked

        head = Prepacked(draft.target.out)
    else:
        head = RowInt8(draft.target.out, logits=True)
    view = copy(draft)
    view.target = SimpleNamespace(embed=draft.target.embed, fast_head=head)
    graph = DraftGraphs(view)
    reserve()
    # A CUDA graph retains addresses. Keep both tensors live until teardown.
    draft.proposal_head = head
    draft.accelerator = graph
