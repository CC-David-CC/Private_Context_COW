import hashlib

import pytest

from compare_mixed import FRONTIER, fingerprint


def sample(tmp_path, *, draft=False, logits=None, tail=b"hidden", corrupt=False):
    data = b"NanoCOW\x02" + bytes([draft]) * 32 + bytes(FRONTIER) + tail
    if draft:
        data += bytes((512 * 2 + 132) * 2)
    data += bytes(32) if corrupt else hashlib.sha256(data).digest()
    data += bytes(FRONTIER) if logits is None else logits
    path = tmp_path / (hashlib.sha256(data).hexdigest() + ".state")
    path.write_bytes(data)
    return path


def test_only_mode_specific_header_and_draft_excluded(tmp_path):
    plain = fingerprint(sample(tmp_path), 3, False)
    assert plain == fingerprint(sample(tmp_path, draft=True), 3, True)
    assert plain != fingerprint(sample(tmp_path, tail=b"changed"), 3, False)


def test_reject_invalid_frontier_or_checksum(tmp_path):
    with pytest.raises(ValueError, match="frontier"):
        fingerprint(sample(tmp_path, logits=b"x" * FRONTIER), 3, False)
    with pytest.raises(ValueError, match="image checksum"):
        fingerprint(sample(tmp_path, corrupt=True), 3, False)
    path = sample(tmp_path)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        fingerprint(path, 3, False)
