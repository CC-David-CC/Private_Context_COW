"""Optional private vocabulary cut for INT8 proposals. Target always stays full."""

import os
from copy import copy
from types import SimpleNamespace

from nano_draft8 import install as install_full
from nano_speed import DraftGraphs, reserve

ROWS = 65536


def prefix(head, n):
    if n <= 0 or n > len(head.codes) or n % 64:
        raise ValueError("invalid draft vocabulary width")
    partial = copy(head)
    partial.codes = head.codes[:n]
    partial.scale = head.scale[:n]
    return partial


def install(draft):
    setting = os.environ["PCC_NANO_DRAFT_HEAD"]
    if setting not in ("int8", "int8-64k"):
        raise ValueError("invalid INT8 draft option")
    install_full(draft)
    if setting == "int8-64k":
        # Keep the full payload alive. Only the leading rows participate in
        # accelerated draft argmax, so indices already are model token IDs.
        view = copy(draft)
        view.target = SimpleNamespace(
            embed=draft.target.embed, fast_head=prefix(draft.proposal_head, ROWS)
        )
        draft.accelerator = DraftGraphs(view)
        reserve()
