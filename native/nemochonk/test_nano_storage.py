"""Offline prototypes must never silently change BF16 bits or the full proposal head."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import nano_shortlist
from profile_nano import math_mode
from qualify_shortlist import ARMS
from roofline.bf16_planes import BLOCK, decode, encode
from roofline.prop_report import SHORTLIST


def test_all_bf16_patterns():
    words = np.arange(65536, dtype=np.uint16)
    np.random.default_rng(274).shuffle(words)
    packed = encode(words)
    assert len(packed[-1]) == 241 * 256
    assert np.array_equal(decode(*packed), words)


def test_exception_positions_and_empty_blocks():
    words = np.zeros(5 * BLOCK, dtype=np.uint16)
    words[:BLOCK] = 0xBF80
    words[BLOCK] = 0x8000
    words[-1] = 0x7FC0
    assert np.array_equal(words, decode(*encode(words)))
    with pytest.raises(ValueError):
        encode(words[1:])


def test_draft_vocabulary_views():
    prefix = nano_shortlist.prefix
    assert tuple(ARMS) == SHORTLIST
    head = SimpleNamespace(
        codes=torch.zeros(128, 4, dtype=torch.int8), scale=torch.ones(128)
    )
    partial = prefix(head, 64)
    assert partial.codes.data_ptr() == head.codes.data_ptr()
    assert partial.scale.data_ptr() == head.scale.data_ptr()
    assert len(partial.codes) == len(partial.scale) == 64 and len(head.codes) == 128
    for bad in (0, -1, 96, 192):
        with pytest.raises(ValueError):
            prefix(head, bad)


def test_shortlist_is_private_and_exact_only(monkeypatch):
    monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", "int8-64k")
    monkeypatch.setenv("PCC_NANO_RECONSTRUCTION", "fixture")
    for mode in ("fast95", "fast90"):
        monkeypatch.setenv("PCC_NANO_MATH", mode)
        with pytest.raises(ValueError, match="requires PCC_NANO_MATH"):
            math_mode("strata-humming")
    monkeypatch.setenv("PCC_NANO_MATH", "exact")
    assert math_mode("strata-humming") == "exact"
    original = SimpleNamespace(
        codes=torch.zeros(262144, 1, dtype=torch.int8), scale=torch.ones(262144)
    )
    target = SimpleNamespace(embed=None, fast_head=None)
    draft = SimpleNamespace(target=target, proposal_head=original, accelerator=None)
    monkeypatch.setattr(nano_shortlist, "install_full", lambda d: None)
    monkeypatch.setattr(nano_shortlist, "reserve", lambda: None)
    monkeypatch.setattr(
        nano_shortlist, "DraftGraphs", lambda view: view.target.fast_head
    )
    nano_shortlist.install(draft)
    assert target.fast_head is None and draft.target is target
    assert len(draft.accelerator.codes) == 65536
    assert draft.proposal_head is original and len(original.codes) == 262144
    monkeypatch.setenv("PCC_NANO_DRAFT_HEAD", "invalid")
    with pytest.raises(ValueError):
        nano_shortlist.install(draft)
