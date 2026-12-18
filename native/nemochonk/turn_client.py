"""Authenticated PCC image upload and incremental conversation requests."""

import hashlib
import json
from http.client import HTTPConnection

from chat import post


def call(port, key, path, data, headers=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=1200)
    try:
        if headers is None:
            headers = {"Content-Type": "application/json"}
            data = json.dumps(data)
        conn.request(
            "POST", "/cow/" + path, data, {"Authorization": "Bearer " + key, **headers}
        )
        response = conn.getresponse()
        result = json.load(response)
        if response.status != 200:
            raise RuntimeError(result)
        return result
    finally:
        conn.close()


def upload(port, key, path):
    namespace = call(
        port, key, "namespace", {"title": "Nano images", "operation_id": "nano-images"}
    )["namespace_id"]
    with path.open("rb") as f:
        raw = f.read((16 << 20) + 1)
    if len(raw) > 16 << 20:
        raise ValueError("image exceeds 16 MiB")
    digest = hashlib.sha256(raw).hexdigest()
    result = call(
        port,
        key,
        "images?namespace=" + namespace,
        raw,
        {"Content-Type": "application/octet-stream", "X-COW-Content-SHA256": digest},
    )
    if result["image_id"] != digest or result["namespace_id"] != namespace:
        raise ValueError("unexpected upload receipt")
    return {"type": "image", "image_id": digest}


def turn(port, key, branch, revision, question, images, limit):
    if question is None:
        if revision is None or images:
            raise ValueError("resume requires a revision and no images")
        yield from post(
            port, key, branch, "text/resume", revision=revision, max_tokens=limit
        )
        return
    content = [upload(port, key, image) for image in images]
    content.append({"type": "text", "text": question})
    if revision is None:
        start = list(post(port, key, branch, "create", token_ids=[1]))[-1]
        revision = start["receipt"]["branch"]["revision"]
    yield from post(
        port,
        key,
        branch,
        "text/ask",
        revision=revision,
        content=content,
        max_tokens=limit,
    )
