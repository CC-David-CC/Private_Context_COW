"""Force both siblings and rejection paths without using protected prompts."""

from collections import Counter

import pytest

from continuation import Image
from qualify_proposals import Suffixes, branches
from test_continuation import session


def test_suffix_index():
    index = Suffixes([9, 8, 7, 6, 5, 4, 9, 8, 7, 8, 6, 4, 9, 8])
    assert index.propose(7, 4) == [(7, 8, 6, 4), (7, 6, 5, 4)]
    assert index.propose(7, 3) == [(7, 8, 6), (7, 6, 5)]
    assert not index.propose(8, 4)
    assert not Suffixes([9, 8]).propose(7, 4)


@pytest.mark.parametrize("sibling", [False, True])
def test_tree_with_rollback(sibling):
    prefix = [41, 82, 13]
    s = session()
    parent = s.feed(prefix)
    expected = s.generate(6)
    check = s.current.dumps()
    assert len(expected) == 6 and 2 not in expected
    s.restore(parent, prefix)

    class Index:
        def propose(self, first, limit):
            assert first == expected[0]
            rejected = (first, (expected[1] + 1) % 256, 3, 4)
            return [rejected, tuple(expected[:4])] if sibling else [rejected]

    stats = Counter()
    got = branches(s, Index(), 6, stats)
    assert stats["sibling_runs"] == int(sibling)
    assert len(got) == (4 if sibling else 1)
    assert got + s.generate(6 - len(got)) == expected
    assert s.current.dumps() == check
    Image.loads(check, s, prefix + expected)


def test_branch_failure_restores_parent():
    s = session()
    parent = s.feed([41, 82, 13])

    class Index:
        def propose(self, first, limit):
            return [(first, 3, 4, 5)]

    s.model.fail = True
    with pytest.raises(RuntimeError):
        branches(s, Index(), 4, Counter())
    assert s.current is parent
    assert s.model.position == 3 and s.draft.position == 2


def test_pcc_schedule_replay(tmp_path):
    from context_time_travel.real import BranchingModel

    from pcc_backend import Backend, server_execution
    from qualify_pcc_math import replay_pcc

    s = session()
    profile = {
        "backend": "nemochonk-sm120",
        "model_contract_id": "c" * 64,
        "execution_profile_id": s.profile,
        "model_weights_sha256": "d" * 64,
        "execution": {"capacity": 140, "eos_tokens": [2], **server_execution(True)},
    }
    backend = Backend(s.model, s.draft, profile, tuple(bytes([i]) for i in range(256)))
    api = BranchingModel(tmp_path, backend, profile)
    ids = [1, 6, 7, 4, 8, 20, 12]
    s.feed(ids)
    reference = s.generate(16)
    rows = replay_pcc(api, ids, reference)
    assert len(rows) == 4
    assert rows["whole-direct"] == rows["split-direct"]
    assert rows["whole-api"] == rows["split-api"] == rows["whole-direct"]
