"""Create the text benchmark inputs with the tokenizer from the release."""

import argparse
import json
from pathlib import Path

from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

PROMPTS = [
    "What is the capital of France? Answer with one word.",
    "Write a brief explanation of why the sky appears blue in daylight and red at sunset. Give a few examples.",
    "Write Python code that merges two sorted lists and include unit tests.",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(str(args.model / "tekken.json"))
    rows = []
    for text in PROMPTS:
        request = ChatCompletionRequest(messages=[UserMessage(content=text)])
        ids = tokenizer.encode_chat_completion(request).tokens
        rows.append({"prompt": text, "ids": ids})
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
