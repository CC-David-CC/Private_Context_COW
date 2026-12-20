"""Grammar/controller regression tests using the CPU transition double."""
import sys
from pathlib import Path

import pytest
import torch

from continuation import Image, Session
from test_continuation import Drafter, Target

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "structured"))
from pcc_output import Alphabet, Cursor, from_format


class ByteTarget(Target):
    def __init__(self):
        super().__init__()
        self.embed = self.out = self.embed.new_zeros((257, 4))

    def forward(self, ids, *, need_logits=True):
        rows = super().forward(ids, need_logits=need_logits)
        if rows is not None:
            rows = torch.nn.functional.pad(rows, (0, 1))
            rows[:, 65] = 1000
            return rows


class ByteDraft(Drafter):
    def predict(self, ids, hidden, *, constraint=None, cache_only=False):
        token, h = super().predict(ids, hidden, cache_only=cache_only)
        if constraint is not None:
            scores = torch.arange(257).float()
            scores[self.prefer] = 1000
            token = constraint.choose(scores)
        return token, h


def session(prefer, grammar='root ::= ("A" | "B")+ "!"', boundary=3):
    model = ByteTarget()
    draft = ByteDraft(model) if prefer else None
    if draft:
        draft.prefer = prefer
    pieces = [bytes([i]) for i in range(256)]
    pieces.append(pieces[2])
    pieces[2] = b'<eos>'
    vocab = Alphabet(pieces, [2], 2, lambda s: [256 if b == 2 else b for b in s.encode()])
    return Session(model, draft, "a" * 64, output_start=boundary,
                   constraint=Cursor(vocab, from_format(grammar=grammar)))


@pytest.mark.parametrize("prefer", [None, 65, 66])
def test_checkpoint_and_speculation(prefer):
    s = session(prefer)
    prefix = [20, 21, 22]
    s.feed(prefix)
    assert s.generate(4) == [65] * 4
    if prefer == 66:
        assert s.last_target_rows > 4
    history = prefix + [65] * 4
    fork = s.current.fork()
    data = fork.dumps()
    expected = s.generate(5)
    assert expected == [65] * 5
    end = s.current.dumps()
    fresh = session(prefer)
    fresh.restore(Image.loads(data, fresh, history), history)
    assert fresh.constraint.history == [65] * 4
    assert fresh.generate(5) == expected
    assert fresh.current.dumps() == end
    s.restore(fork, history)
    s.generate(3, defer=True)
    s.abort()
    assert s.constraint.history == [65] * 4
    assert s.current.dumps() == data
    for incompatible in [session(prefer, 'root ::= "A"+'), session(prefer, boundary=2)]:
        with pytest.raises(ValueError):
            Image.loads(data, incompatible, history)


def test_end_and_prompt_boundary():
    s = session(66, 'root ::= "AAA"')
    s.feed([11])
    with pytest.raises(ValueError):
        s.generate(1)
    s.feed([12, 13])
    with pytest.raises(ValueError):
        s.feed([14])
    assert s.generate(9) == [65, 65, 65, 2]
    assert s.generate(1) == []
