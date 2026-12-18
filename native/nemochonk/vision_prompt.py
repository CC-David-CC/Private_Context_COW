"""Prepare a local Tekken v15 multimodal input for the Nano worker."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from chat import TEKKEN_SHA256


def prepare(root, paths, question, effort, dest):
    from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from PIL import Image

    path = Path(root) / "tekken.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TEKKEN_SHA256:
        raise ValueError("expected the Nano preview tokenizer")
    tokenizer = MistralTokenizer.from_file(str(path))
    chunks = []
    for source in paths:
        with Image.open(source) as image:
            chunks.append(ImageChunk(image=image.copy()))
    chunks.append(TextChunk(text=question))
    request = ChatCompletionRequest(
        messages=[UserMessage(content=chunks)], reasoning_effort=effort
    )
    encoded = tokenizer.encode_chat_completion(request)
    if not encoded.images or len(encoded.images) != len(paths):
        raise ValueError("incomplete image encoding")
    with Path(dest).open("xb") as f:
        np.savez(
            f,
            tokens=np.array(encoded.tokens, dtype=np.int32),
            **{f"image_{i}": image for i, image in enumerate(encoded.images)},
        )
    return encoded.tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("question")
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--effort", choices=("low", "high", "max"), default="low")
    args = p.parse_args()
    ids = prepare(args.root, args.images, args.question, args.effort, args.output)
    print(len(ids), "tokens including", ids.count(10), "image embeddings")


if __name__ == "__main__":
    main()
