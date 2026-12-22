"""Public, text-only invariants of the capacity experiment."""

import pytest

from roofline.context_probe import ANSWERS, LABELS, make_ids, score


def test_probe_offsets_and_scoring():
    template = ([1, 2], [3, 4, 5])
    ids, positions = make_ids(str.encode, *template, 4096)
    assert (ids, positions) == make_ids(str.encode, *template, 4096)
    assert len(ids) == 4096 and ids[:2] == [1, 2] and ids[-3:] == [3, 4, 5]
    for name, code, start in zip(LABELS, ANSWERS, positions, strict=True):
        assert bytes(ids[start : start + 96]).startswith(
            f"\nREGISTRY ENTRY. The registry code for {name} is {code}.\n".encode()
        )
        assert bytes(ids).count(code.encode()) == 1
    assert score(" ".join(ANSWERS)) == {"in_order": True, "present": [True] * 3}
    assert score(" ".join(reversed(ANSWERS))) == {
        "in_order": False,
        "present": [True] * 3,
    }
    assert not any(score("0" + ANSWERS[0])["present"])
    assert not score(" ".join((*ANSWERS, ANSWERS[0])))["in_order"]
    with pytest.raises(ValueError):
        make_ids(str.encode, *template, 512)
    with pytest.raises(ValueError):
        make_ids(str.encode, [1] * 300, [], 4096)
