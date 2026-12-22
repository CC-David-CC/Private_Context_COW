from types import SimpleNamespace

import pytest
import torch

from nano_lookup_long import TextGraph
from qualify_long_lookup import arm, same, serial, snapshot, suffix


def test_arm_restore_on_failure():
    def stub(n):
        prior = SimpleNamespace(width=n, slots=None)
        return TextGraph(prior, prior)

    model = SimpleNamespace(
        decoder=stub(1), verifiers={2: stub(2), 3: stub(3)}, verifier=stub(4)
    )
    old = vars(model).copy()
    with pytest.raises(RuntimeError), arm(model, "dense"):
        assert model.decoder is old["decoder"].dense
        assert model.verifiers[3] is old["verifiers"][3].dense
        assert model.verifier is old["verifier"].dense
        raise RuntimeError
    for k, v in old.items():
        assert getattr(model, k) is v
    with arm(model, "lookup"):
        assert model.decoder is old["decoder"]
    with pytest.raises(AssertionError), arm(model, "unknown"):
        pass


def test_bits_and_lengths():
    data = {"kv": torch.tensor([0.0, 1.0])}
    ref = snapshot(data)
    same(ref, data)
    data["kv"][0] = -0.0
    with pytest.raises(AssertionError):
        same(ref, data)
    with pytest.raises(AssertionError):
        same(ref, {})
    assert suffix([4, 9], [6, 7], 7) == [4, 9, 4, 9, 4, 6, 7]
    with pytest.raises(ValueError):
        suffix([1], [3, 4], 1)


def test_serial_stops_at_eos():
    model = SimpleNamespace(forward=lambda _: torch.tensor([[0.0, 1.0, 2.0]]))
    ids, calls, _ = serial(model, torch.tensor([0.0, 1.0, 0.0]), 5)
    assert ids == [1, 2] and calls == 2
