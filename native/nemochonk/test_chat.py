import pytest

from chat import Response


def stream(s):
    return [1000 + b for b in s.encode()]


def response():
    return Response(lambda t: bytes([t - 1000]), {"weather"})


def test_reasoning_and_tools():
    r = response()
    call = [9, *stream("weather"), 32, *stream('{"city":"Zürich"}')]
    ids = [34, *stream("private"), 35, *stream("☀ [THINK]"), *call, *call, 2]
    assert "".join(map(r.add, ids)) == "☀ [THINK]"
    assert r.mode == "done"
    assert r.calls == [{"name": "weather", "arguments": {"city": "Zürich"}}] * 2


@pytest.mark.parametrize(
    "ids",
    [
        [9, *stream("other"), 32, *stream("{}"), 2],
        [34, 9],
        [32],
        [35],
        [2, 1001],
        [9, 32, 2],
    ],
)
def test_invalid(ids):
    with pytest.raises(ValueError):
        list(map(response().add, ids))
