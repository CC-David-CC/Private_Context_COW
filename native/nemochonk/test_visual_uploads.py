"""Prompt transport, validation, storage and authenticated routing."""

import hashlib
import json
import struct
import threading
from http.client import HTTPConnection
from types import SimpleNamespace

import numpy as np
import pytest

from nano_vision import load_prompt
from server import make_server
from visual_service import Prompts, visual_handler
from visual_wire import HEADER, TYPE, decode, encode, upload


def payload(tmp_path, value=0.0):
    path = tmp_path / "sample.npz"
    np.savez(
        path,
        tokens=np.array([1, 3, 10, 13, 10, 10, 13, 4], np.int32),
        image_0=np.full((3, 28, 28), value, np.float32),
        image_1=np.zeros((3, 28, 56), np.float32),
    )
    return encode(path)


def test_many_small_grids_are_bounded_by_bytes_and_context(tmp_path):
    path = tmp_path / "many.npz"
    tokens = np.array([1, 3] + [10, 13] * 257 + [4], dtype=np.int32)
    pixels = np.zeros((3, 28, 28), dtype=np.float32)
    np.savez(path, tokens=tokens, **{f"image_{i}": pixels for i in range(257)})
    _, data = encode(path)
    with np.load(decode(data, len(tokens))) as bundle:
        assert len(bundle.files) == 258
    with pytest.raises(ValueError):
        decode(data, len(tokens) - 1)


def test_wire_roundtrip_and_storage(tmp_path):
    ids, raw = payload(tmp_path)
    prompts = Prompts(tmp_path / "prompts", 8, 1, 0)
    key = prompts.put(raw)
    assert prompts.put(raw) == key == hashlib.sha256(raw).hexdigest()
    loaded, positions, images = load_prompt(prompts.get(key), 8)
    assert loaded == tuple(ids) and positions == (2, 4, 5)
    assert [tuple(t.shape) for t in images] == [(3, 28, 28), (3, 28, 56)]
    with pytest.raises(ValueError, match="limit"):
        prompts.put(payload(tmp_path, 1)[1])
    with pytest.raises(ValueError, match="identifier"):
        prompts.get("../sample.npz")
    (prompts.root / key).write_bytes(payload(tmp_path, 1)[1])
    with pytest.raises(ValueError, match="digest"):
        prompts.get(key)


def test_malformed_payloads_never_stored(tmp_path):
    _, raw = payload(tmp_path)
    prompts = Prompts(tmp_path / "prompts", 8, 10, 0)
    for bad in [
        raw[:-1],
        raw + b"x",
        raw[:5],
        b"bad!" + raw[4:],
        raw[:8] + struct.pack("<I", 33) + raw[12:],
        raw[:44] + struct.pack("<I", 2**32 - 1) + raw[48:],
        raw[:20] + bytes(4) + raw[24:],
        payload(tmp_path, np.nan)[1],
    ]:
        with pytest.raises(ValueError):
            prompts.put(bad)
    assert not list(prompts.root.iterdir())
    with pytest.raises(ValueError):
        decode(raw, 7)
    prompts.reserve = 2**62
    with pytest.raises(ValueError, match="storage"):
        prompts.put(raw)


def test_visual_transport(tmp_path):
    prompts = Prompts(tmp_path / "prompts", 8, 2, 0)
    selected = []
    router = SimpleNamespace(
        prompts=prompts, lock=threading.Lock(), select=selected.append
    )
    _, raw = payload(tmp_path)
    with make_server(router, api_key="test") as http:
        http.RequestHandlerClass = visual_handler(http.RequestHandlerClass, router)
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:
            port = http.server_port
            with pytest.raises(RuntimeError, match="401"):
                upload(port, "wrong", raw)
            assert not list(prompts.root.iterdir())
            key = upload(port, "test", raw)

            def query(method, path, headers):
                conn = HTTPConnection(*http.server_address, timeout=5)
                try:
                    conn.request(
                        method,
                        path,
                        raw if method == "POST" else None,
                        {"Authorization": "Bearer test", **headers},
                    )
                    response = conn.getresponse()
                    return response.status, json.load(response)
                finally:
                    conn.close()

            assert (
                query(
                    "POST",
                    "/nano/visual",
                    {"Content-Type": TYPE, "Content-Encoding": "gzip"},
                )[0]
                == 400
            )
            assert query("GET", "/cow/head", {})[0] == 400
            assert not selected
            assert query("GET", "/missing", {HEADER: key})[0] == 404
            assert selected == [key]
        finally:
            http.shutdown()
            thread.join()
