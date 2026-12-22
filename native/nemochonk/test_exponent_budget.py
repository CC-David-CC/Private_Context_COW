import numpy as np
import pytest

from roofline.bf16_planes import encode
from roofline.exponent_budget import strip_bytes


def test_accounting_includes_starts_masks_and_escape_table():
    words = np.arange(65536, dtype=np.uint16)
    packed = encode(words)
    assert strip_bytes(words, 4) == {
        "bytes": sum(a.nbytes for a in packed),
        "escapes": packed[-1].size,
    }
    for bits in range(1, 8):
        assert strip_bytes(words, bits)["escapes"] == 65536 - ((1 << bits) - 1) * 256
    with pytest.raises(ValueError):
        strip_bytes(words[:-1], 4)
