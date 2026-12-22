"""Small offline fixtures for qualification, startup and refusal semantics."""

import copy
import json

import pytest

from nano_qualification import certify, require_qualification, validate

BASE = "a" * 64
CANDIDATE = "b" * 64


def inputs(mode="exact", hits=160):
    bank = {
        "profile": BASE,
        "mode": None,
        "rows": [
            {"prefix": str(i), "ids": [1] * 160, "digest": "c" * 64} for i in range(36)
        ],
    }
    candidate = copy.deepcopy(bank)
    candidate.update(
        mode=mode,
        profile=CANDIDATE,
        baseline=BASE,
        counts=[[hits, 160] for _ in range(36)],
    )
    for row in candidate["rows"]:
        row["ids"][hits:] = [3] * (160 - hits)
    lines = ["loaded " + CANDIDATE + " 123"]
    lines += [f"prompt {i} 160 [[{hits}, 160]] 123" for i in range(36)]
    lines += [f"boundary {i} state differences 0 []" for i in range(1, 5)]
    lines += [
        "replay passed 16",
        "trial 5",
        "prefill 399984 80 10000000000",
        "PASS " + mode,
    ]
    return bank, candidate, "\n".join(lines)


@pytest.mark.parametrize(
    ("mode", "hits"), [("fast90", 144), ("fast95", 152), ("exact", 160)]
)
def test_selected_contract(tmp_path, monkeypatch, mode, hits):
    record = certify(*inputs(mode, hits), BASE)
    path = tmp_path / "qualification.json"
    path.write_text(json.dumps(record))
    monkeypatch.delenv("PCC_NANO_QUALIFICATION", raising=False)
    with pytest.raises(ValueError, match="missing"):
        require_qualification(mode, CANDIDATE)
    monkeypatch.setenv("PCC_NANO_QUALIFICATION", str(path))
    monkeypatch.setenv("PCC_NANO_REFERENCE_ID", BASE)
    require_qualification(mode, CANDIDATE)
    for wrong in {"fast90", "fast95", "exact"} - {mode}:
        with pytest.raises(ValueError, match="mode"):
            require_qualification(wrong, CANDIDATE)
    with pytest.raises(ValueError, match="reference"):
        require_qualification(mode, "c" * 64)
    monkeypatch.setenv("PCC_NANO_REFERENCE_ID", "d" * 64)
    with pytest.raises(ValueError, match="reference"):
        require_qualification(mode, CANDIDATE)
    with pytest.raises(ValueError):
        certify(*inputs(mode, hits - 1), BASE)
    for key, replacement in (
        ("hits", [True] * 36),
        ("checks", []),
        ("log", "0" * 64),
        ("hits", [160] * 35),
        ("checksum", "e" * 64),
    ):
        with pytest.raises(ValueError):
            validate({**record, key: replacement}, mode, CANDIDATE, BASE)


@pytest.mark.parametrize(
    ("mode", "hits", "minimum", "allowed"),
    [
        ("fast90", 151, "95", False),
        ("fast90", 152, "95", True),
        ("fast95", 160, "100", False),
        ("exact", 160, "100", True),
        ("exact", 160, "99", False),
    ],
)
def test_stricter_policy(tmp_path, monkeypatch, mode, hits, minimum, allowed):
    path = tmp_path / "receipt"
    path.write_text(json.dumps(certify(*inputs(mode, hits), BASE)))
    monkeypatch.setenv("PCC_NANO_QUALIFICATION", str(path))
    monkeypatch.setenv("PCC_NANO_REFERENCE_ID", BASE)
    monkeypatch.setenv("PCC_NANO_MIN_TOP1", minimum)
    if allowed:
        require_qualification(mode, CANDIDATE)
    else:
        with pytest.raises(ValueError):
            require_qualification(mode, CANDIDATE)


def test_top1_alone_is_insufficient_for_exact():
    bank, candidate, log = inputs()
    candidate["rows"][12]["digest"] = "d" * 64
    with pytest.raises(ValueError, match="logits"):
        certify(bank, candidate, log, BASE)


@pytest.mark.parametrize(
    "needle",
    [
        "PASS exact",
        "trial 5",
        "prefill 399984",
        "replay passed 16",
        "boundary 3",
        "prompt 35",
        "loaded ",
    ],
)
def test_incomplete_log(needle):
    bank, candidate, log = inputs()
    with pytest.raises(ValueError):
        certify(bank, candidate, log.replace(needle, ""), BASE)


def test_recompute_agreement_and_prefix():
    bank, candidate, log = inputs("fast90")
    candidate["rows"][0]["ids"][0] = 3
    with pytest.raises(ValueError, match="summary"):
        certify(bank, candidate, log, BASE)
    bank, candidate, log = inputs("fast95")
    candidate["rows"].reverse()
    with pytest.raises(ValueError, match="prefix"):
        certify(bank, candidate, log, BASE)


@pytest.mark.parametrize("capacity", [800000, 1048576])
def test_capacity_specific_receipts(tmp_path, monkeypatch, capacity):
    bank, candidate, log = inputs()
    legacy = certify(bank, candidate, log, BASE)
    assert "capacity" not in legacy
    with pytest.raises(ValueError, match="capacity"):
        validate(legacy, "exact", CANDIDATE, BASE, capacity)
    candidate["capacity"] = capacity
    with pytest.raises(ValueError, match="reference capacity"):
        certify(bank, candidate, log, BASE)
    bank["capacity"] = capacity
    with pytest.raises(ValueError, match="full run"):
        certify(bank, candidate, log, BASE)
    log = log.replace("399984", str(capacity - 16))
    with pytest.raises(ValueError, match="full run"):
        certify(bank, candidate, log, BASE)
    log = log.replace(
        "PASS exact", f"capacity and overflow verified {capacity}\nPASS exact"
    )
    record = certify(bank, candidate, log, BASE)
    assert f"capacity-{capacity}" in record["checks"]
    path = tmp_path / "receipt"
    path.write_text(json.dumps(record))
    monkeypatch.setenv("PCC_NANO_QUALIFICATION", str(path))
    monkeypatch.setenv("PCC_NANO_REFERENCE_ID", BASE)
    require_qualification("exact", CANDIDATE, capacity)
    with pytest.raises(ValueError, match="capacity"):
        require_qualification("exact", CANDIDATE, 400000)
    for bad in (1048577, float(capacity), 399984, None):
        with pytest.raises(ValueError, match="capacity"):
            certify(dict(bank, capacity=bad), dict(candidate, capacity=bad), log, BASE)
