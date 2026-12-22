import pytest
import torch

from qualify_scale8 import compress


def test_exponents_are_lossless():
    expected = torch.arange(1, 255, dtype=torch.int32)
    scales = (expected << 23).view(torch.float32)
    packed = compress(scales)
    assert packed.nbytes == scales.nbytes // 4
    assert torch.equal(packed.int(), expected)


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf"), -1.0, 1.25])
def test_fail_closed(value):
    with pytest.raises(ValueError):
        compress(torch.tensor([value], dtype=torch.float32))
    with pytest.raises(ValueError):
        compress(torch.ones(2, dtype=torch.float16))
