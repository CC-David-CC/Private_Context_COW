"""CPU tests for Nano image layouts, prompt binding and branch isolation."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from continuation import Image, Session
from nano_vision import VisualPrefix, load_prompt, markers, merge, patches
from test_continuation import Target


def test_patches_and_channel_order():
    x = torch.arange(3 * 56 * 84).view(3, 56, 84).float()
    assert torch.equal(patches(x), F.unfold(x[None], 14, stride=14)[0].T)
    grid = torch.arange(4 * 6 * 5).view(4, 6, 5).float()
    expected = F.unfold(grid.permute(2, 0, 1)[None], 2, stride=2)[0].T
    assert torch.equal(merge(grid.view(-1, 5), 4, 6), expected)


def test_two_images_and_split_windows(tmp_path):
    ids = [1, 3, 10, 10, 12, 10, 10, 13, 10, 13, 90, 4]
    path = tmp_path / "input.npz"
    np.savez(
        path,
        tokens=np.array(ids, dtype=np.int32),
        image_0=np.zeros((3, 56, 56), np.float32),
        image_1=np.zeros((3, 28, 28), np.float32),
    )
    tokens, positions, images = load_prompt(path, 32)
    assert tokens == tuple(ids) and positions == (2, 3, 5, 6, 8) and len(images) == 2
    features = torch.arange(1, 6, dtype=torch.bfloat16)[:, None].expand(5, 3072)
    visual = VisualPrefix(tokens, positions, features, b"fixture")
    for width in (1, 3, 4, 7, 12):
        out = torch.zeros(12, 3072, dtype=torch.bfloat16)
        for start in range(0, len(out), width):
            window = out[start : start + width]
            visual.splice(window, start, len(window))
        assert out[:, 0].tolist() == [0, 0, 1, 2, 0, 3, 4, 0, 5, 0, 0, 0]
    with pytest.raises(ValueError):
        load_prompt(path, len(ids) - 1)


@pytest.mark.parametrize("bad", ["extra", "break", "shape", "nan", "dtype", "missing"])
def test_bad_bundle(tmp_path, bad):
    ids = [1, 3, *markers(56, 56), 4]
    img = np.zeros((3, 56, 56), dtype=np.float32)
    if bad == "extra":
        ids.insert(-1, 10)
    if bad == "break":
        ids[4] = 13
    if bad == "shape":
        img = img[:, :, :55]
    if bad == "nan":
        img[0, 0, 0] = np.nan
    if bad == "dtype":
        img = img.astype(np.float64)
    if bad == "missing":
        ids = [1, 3, 4]
    path = tmp_path / "input.npz"
    np.savez(path, tokens=np.array(ids, dtype=np.int32), image_0=img)
    with pytest.raises(ValueError):
        load_prompt(path, 32)


def test_identical_markers_different_images():
    ids = (1, 3, 10, 13, 4)

    def make(source, value):
        model = Target()
        model.visual = VisualPrefix(
            ids, (2,), torch.full((1, 3072), value, dtype=torch.bfloat16), source
        )
        return Session(model, None, "f" * 64)

    s = make(b"photo", 1)
    partial = s.feed(ids[:3])
    with pytest.raises(ValueError):
        s.generate(1)
    with pytest.raises(ValueError):
        s.feed([14])
    assert s.current is partial
    image = s.feed(ids[3:])
    data = image.dumps()
    reload = make(b"photo", 1)
    reload.restore(Image.loads(data, reload, ids), ids)
    assert reload.model.calls == 0
    for other in (
        make(b"other", 1),
        make(b"photo", 2),
        Session(Target(), None, "f" * 64),
    ):
        with pytest.raises(ValueError):
            other.restore(image, ids)
        with pytest.raises(ValueError):
            Image.loads(data, other, ids)


def test_loopback_binds_pixels_before_branch_creation(tmp_path):
    from chat import visual_request

    path = tmp_path / "visual.npz"
    ids = np.array([1, 3, 10, 13, 4], dtype=np.int32)
    np.savez(path, tokens=ids, image_0=np.zeros((3, 28, 28), np.float32))
    snapshot, key = visual_request(path, "fixture")
    assert key == visual_request(path, "fixture")[1]
    assert key != visual_request(path, "other")[1]
    np.savez(path, tokens=ids, image_0=np.ones((3, 28, 28), np.float32))
    assert key != visual_request(path, "fixture")[1]
    assert not load_prompt(snapshot, 32)[2][0].any()
