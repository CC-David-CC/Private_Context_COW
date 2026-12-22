import numpy as np
import pytest

from roofline.lut_planes import BLOCK, decode, encode


def test_exponent_words():
    # Same exponent per block and twelve common values, all signs and fractions.
    for start in range(0, 256, 8):
        raw = np.arange(65536, dtype=np.uint16)
        raw = raw[((raw >> 7) & 255) // 8 == start // 8]
        assert np.array_equal(raw, decode(*encode(raw)))
    exp = np.resize(np.arange(110, 122, dtype=np.uint16), BLOCK * 5)
    exp[:5] = [0, 254, 255, 240, 255]
    exp[BLOCK : BLOCK + 4] = [6, 4, 2, 8]
    words = (exp << 7) | np.uint16(0x8040)
    packed = encode(words)
    assert np.array_equal(words, decode(*packed))
    assert sum(a.nbytes for a in packed) == 1 + 5 * (192 + 4)
    with pytest.raises(ValueError):
        encode(words[1:])


def test_shared_range_retry_and_rejection():
    words = np.resize(np.arange(110, 122, dtype=np.uint16), BLOCK * 20)
    words[:BLOCK] = np.resize([109, 110, 111, 0, 1, 2, 3], BLOCK)
    packed = encode(words << 7)
    assert packed[0] != 110
    assert np.array_equal(decode(*packed), words << 7)
    with pytest.raises(ValueError, match="no shared"):
        encode(np.arange(BLOCK, dtype=np.uint16) << 7)
