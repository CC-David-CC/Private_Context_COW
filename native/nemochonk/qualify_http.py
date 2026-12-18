"""One authenticated streamed request via PCC's real HTTP and coordinator code."""

import json
import secrets
import threading
from http.client import HTTPConnection


def check(service, directory, worker, ids, client=None):
    key = secrets.token_hex()
    with service(directory, worker, 0, key) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:

            def post(path, **data):
                conn = HTTPConnection(
                    *http.server_address, timeout=max(120, len(ids) / 80)
                )
                try:
                    conn.request(
                        "POST",
                        "/cow/" + path,
                        json.dumps(
                            dict(
                                branch="nano",
                                stream=True,
                                operation_id="op" + secrets.token_hex(16),
                                **data,
                            )
                        ),
                        {
                            "Authorization": "Bearer " + key,
                            "Content-Type": "application/json",
                        },
                    )
                    response = conn.getresponse()
                    events = [json.loads(row) for row in response]
                    assert (
                        response.status == 200 and events[-1]["event"] == "complete"
                    ), events
                    return events
                finally:
                    conn.close()

            created = post("create", token_ids=ids[:-1])
            result = post(
                "generate",
                revision=created[-1]["receipt"]["branch"]["revision"],
                rendered_token_ids=ids,
                max_tokens=16,
                settings={"temperature": 0.0},
            )
            final = result[-1]
            assert final["receipt"]["branch"]["revision"] == 2
            assert final["receipt"]["snapshot"] == final["answer"]["snapshot"]
            tokens = [e["token"] for e in result if e["event"] == "token"]
            assert tokens and tokens == final["answer"]["tokens"]
            print("stream and committed tokens match", tokens)
            print("generation seconds", final["answer"]["generation_seconds"])
            if client is not None:
                client(http.server_address[1], key)
            return tokens
        finally:
            http.shutdown()
            thread.join()


if __name__ == "__main__":
    import argparse
    import os
    import subprocess
    import tempfile
    from pathlib import Path

    import torch

    from server import open_model, service

    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("prompts", type=Path)
    p.add_argument("--mtp", action="store_true")
    p.add_argument(
        "--prefix",
        type=int,
        help="extend the final token fixture before creating a branch",
    )
    p.add_argument("--capacity", type=int, default=32768)
    p.add_argument(
        "--chat",
        action="store_true",
        help="Also request a tool call through the Tekken client",
    )
    args = p.parse_args()

    def tool_request(port, key):
        payload = {
            "reasoning_effort": "low",
            "messages": [
                {
                    "role": "user",
                    "content": "Call the weather tool for London. Use exactly London as the city.",
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "description": "Get the weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
        }
        result = subprocess.run(
            [
                os.environ["TOKENIZER_PYTHON"],
                str(Path(__file__).with_name("chat.py")),
                str(args.root),
                str(port),
                "forecast",
                "--capacity",
                str(args.capacity),
            ],
            input=json.dumps(payload),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            env={**os.environ, "PCC_API_KEY": key},
        )
        final = json.loads(result.stdout.splitlines()[-1])
        assert final["event"] == "complete" and final["finish"] == "eos"
        assert final["tool_calls"] == [
            {"name": "weather", "arguments": {"city": "London"}}
        ]
        print("tool name and arguments match, EOS committed")

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    ids = json.loads(args.prompts.read_text())[2]["ids"]
    if args.prefix is not None:
        from qualify_graph import extension

        if not len(ids) <= args.prefix <= args.capacity - 16:
            p.error("use at least the fixture length and reserve 16 tokens for decode")
        ids = extension(ids, args.prefix)
    with tempfile.TemporaryDirectory() as folder:

        def factory(gpu):
            torch.cuda.set_device(gpu)
            return open_model(
                args.root,
                args.library,
                Path(folder),
                draft=args.mtp,
                serving=True,
                capacity=args.capacity,
            )

        check(service, Path(folder), factory, ids, tool_request if args.chat else None)
