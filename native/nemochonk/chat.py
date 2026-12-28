"""Tekken v15 client for one new PCC token branch. Tool calls are data only."""

import argparse
import codecs
import hashlib
import hmac
import io
import json
import os
import secrets
import sys
from http.client import HTTPConnection
from pathlib import Path

TEKKEN_SHA256 = "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"


def visual_request(path, key):
    """Bind the loopback client and worker to the same immutable bundle."""
    data = path.read_bytes()
    mac = hmac.new(key.encode(), b"nano-visual-request-v1\0", hashlib.sha256)
    mac.update(data)
    return io.BytesIO(data), mac.hexdigest()


class Response:
    def __init__(self, piece, tools):
        self.piece = piece
        self.tools = tools
        self.mode = "text"
        self.decoder = codecs.getincrementaldecoder("utf-8")()
        self.name = bytearray()
        self.args = bytearray()
        self.calls = []

    def add(self, token):
        if self.mode == "done":
            raise ValueError("token after EOS")
        if self.mode == "think":
            if token == 35:
                self.mode = "text"
            elif token < 1000:
                raise ValueError("unexpected reasoning boundary")
            return ""
        if token >= 1000:
            data = self.piece(token)
            if self.mode == "text":
                return self.decoder.decode(data)
            (self.name if self.mode == "name" else self.args).extend(data)
            return ""
        if token == 34 and self.mode == "text":
            self.decoder.decode(b"", final=True)
            self.mode = "think"
        elif token == 32 and self.mode == "name":
            self.mode = "args"
        elif token in (9, 2) and self.mode in ("text", "args"):
            if self.mode == "args":
                name = self.name.decode()
                args = json.loads(self.args)
                if name not in self.tools or not isinstance(args, dict):
                    raise ValueError("unrecognized tool or invalid arguments")
                self.calls.append({"name": name, "arguments": args})
                self.name.clear()
                self.args.clear()
            self.decoder.decode(b"", final=True)
            self.mode = "done" if token == 2 else "name"
        else:
            raise ValueError("unexpected control token")
        return ""


def post(port, key, branch, path, *, timeout=1200, visual=None, **data):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = json.dumps(
            dict(
                branch=branch,
                stream=True,
                operation_id="op" + secrets.token_hex(16),
                **data,
            )
        )
        conn.request(
            "POST",
            "/cow/" + path,
            payload,
            {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                **({"X-Nano-Visual": visual} if visual is not None else {}),
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(
                f"PCC request failed with HTTP {response.status} {response.read(1024)!r}"
            )
        for line in response:
            event = json.loads(line)
            if event["event"] == "error":
                raise RuntimeError(event["error"])
            yield event
            if event["event"] == "complete":
                return
        raise RuntimeError("missing durable completion")
    finally:
        conn.close()


def main():
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("port", type=int)
    p.add_argument("branch")
    p.add_argument(
        "--visual-prompt",
        type=Path,
        help="read token IDs from the worker’s local image bundle",
    )
    p.add_argument(
        "--upload",
        action="store_true",
        help="send the visual prompt to a multi-prompt worker",
    )
    p.add_argument(
        "--image",
        action="append",
        type=Path,
        help="upload a local image, repeat in prompt order",
    )
    p.add_argument("--question")
    p.add_argument("--effort", choices=("low", "high", "max"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--conversation", action="store_true")
    p.add_argument(
        "--revision", type=int, help="append to this existing branch revision"
    )
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--capacity", type=int, default=32768)
    args = p.parse_args()
    if not 1 <= args.capacity <= 409600:
        p.error("capacity must be between 1 and 409600 tokens")
    key = os.environ["PCC_API_KEY"]
    if args.resume and (
        not args.conversation or args.revision is None or args.image or args.question
    ):
        p.error("use --resume with --conversation and --revision only")
    if args.conversation:
        if (
            (not args.question and not args.resume)
            or args.upload
            or args.visual_prompt
            or args.effort
            or args.limit < 1
        ):
            p.error(
                "use --conversation with --question, optional --image and --revision"
            )
        from turn_client import turn

        for event in turn(
            args.port,
            key,
            args.branch,
            args.revision,
            args.question,
            args.image or [],
            args.limit,
        ):
            if event["event"] == "text":
                print(
                    json.dumps({"event": "provisional", "content": event["text"]}),
                    flush=True,
                )
            elif event["event"] == "complete":
                print(
                    json.dumps(
                        {
                            "event": "complete",
                            "branch": event["receipt"]["branch"],
                            "text": event["answer"]["text"],
                            "finish": "eos"
                            if event["answer"]["tokens"][-1] == 2
                            else "length",
                        }
                    ),
                    flush=True,
                )
        return
    if args.revision is not None:
        p.error("--revision requires --conversation")
    path = args.model / "tekken.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TEKKEN_SHA256:
        p.error("expected the Nano preview tokenizer")
    tokenizer = MistralTokenizer.from_file(str(path))
    visual = None
    if args.image:
        if args.visual_prompt or not args.question:
            p.error(
                "--image requires --question and cannot be combined with --visual-prompt"
            )
        from tempfile import TemporaryDirectory

        from vision_prompt import prepare
        from visual_wire import encode, upload

        with TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "input.npz"
            prepare(args.model, args.image, args.question, args.effort or "low", bundle)
            ids, payload = encode(bundle)
        tools = set()
    elif args.question is not None or args.effort is not None:
        p.error("--question and --effort require --image")
    elif args.upload:
        if not args.visual_prompt:
            p.error("--upload requires --visual-prompt")
        from visual_wire import encode, upload

        ids, payload = encode(args.visual_prompt)
        tools = set()
    elif args.visual_prompt:
        import numpy as np

        source, key = visual_request(args.visual_prompt, key)
        with np.load(source, allow_pickle=False) as bundle:
            ids = bundle["tokens"].tolist()
        tools = set()
    else:
        data = json.load(sys.stdin)
        allowed = {"messages", "reasoning_effort", "tools", "continue_final_message", "add_generation_prompt"}
        if set(data) - allowed or any(
            not isinstance(m.get("content", ""), str) for m in data["messages"]
        ):
            p.error("expected text messages, optional tools and reasoning_effort")
        continuing = data.pop("continue_final_message", False)
        generation_prompt = data.pop("add_generation_prompt", False)
        if type(continuing) is not bool or (continuing and generation_prompt is not False):
            p.error("use a boolean continuation flag without a generation prompt")
        if continuing:
            if __package__:
                from .assistant_prefix import encode_prefix
            else:
                from assistant_prefix import encode_prefix

            ids, _ = encode_prefix(tokenizer, ChatCompletionRequest, data)
            tools = set()
        else:
            request = ChatCompletionRequest.model_validate(data)
            ids = tokenizer.encode_chat_completion(request).tokens
            tools = {t.function.name for t in request.tools or []}
    if not 1 <= args.limit <= args.capacity - len(ids) or len(ids) < 2:
        p.error("invalid generation budget")
    if args.upload or args.image:
        visual = upload(args.port, key, payload)
    parser = Response(
        tokenizer.instruct_tokenizer.tokenizer.id_to_byte_piece,
        tools,
    )

    def emit(**event):
        print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)

    created = list(
        post(
            args.port,
            key,
            args.branch,
            "create",
            timeout=max(1200, len(ids) / 20),
            token_ids=ids[:-1],
            visual=visual,
        )
    )[-1]
    tokens = []
    for event in post(
        args.port,
        key,
        args.branch,
        "generate",
        revision=created["receipt"]["branch"]["revision"],
        rendered_token_ids=ids,
        visual=visual,
        max_tokens=args.limit,
    ):
        if event["event"] == "token":
            tokens.append(event["token"])
            text = parser.add(tokens[-1])
            if text:
                emit(event="provisional", content=text)
        if event["event"] == "complete":
            if (
                tokens != event["answer"]["tokens"]
                or event["receipt"]["snapshot"] != event["answer"]["snapshot"]
            ):
                raise ValueError("publication mismatch")
            done = parser.mode == "done"
            emit(
                event="complete",
                branch=event["receipt"]["branch"],
                **({"visual": visual} if visual else {}),
                finish="eos" if done else "length",
                tool_calls=parser.calls if done else [],
            )


if __name__ == "__main__":
    main()
