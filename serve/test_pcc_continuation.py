"""Run on loopback with the installed template and a scripted engine. No model files."""
import copy
from http.client import HTTPConnection
import json
from pathlib import Path
import unittest

from serve.frontend import ChatTemplate, openai_to_messages
from serve import pcc_continuation as prefill
from serve.server import ByteTokenizer, MockEngine, Service, serve


def request(text="One, two, ", **fields):
    return {"messages": [{"role": "user", "content": "Count to three."},
                         {"role": "assistant", "content": text}],
            "continue_final_message": True, "max_tokens": 24, **fields}


class ContinueReply(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "three.")
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        cls.httpd = serve(cls.svc, port=0)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)

    def post(self, data, path="/v1/chat/completions"):
        client = HTTPConnection(*self.httpd.server_address, timeout=5)
        self.addCleanup(client.close)
        client.request("POST", path, json.dumps(data), {"Content-Type": "application/json"})
        res = client.getresponse()
        return res.status, res.read().decode()

    def prepare(self, data):
        return self.svc.prepare(*openai_to_messages(data), max_new=24)

    def test_disabled_ordinary_history_is_byte_identical(self):
        plain = request()
        del plain["continue_final_message"]
        normal = self.prepare(plain)
        self.assertEqual(normal, self.prepare(request(continue_final_message=False)))
        self.assertEqual(normal, self.prepare(dict(plain, add_generation_prompt=False)))
        self.assertEqual(self.tok.decode(normal[0]).count("<|im_start|>assistant"), 2)
        self.assertNotEqual(normal[0], self.prepare(request())[0])

    def test_private_field_is_never_a_request_switch(self):
        data = request(continue_final_message=False)
        data["messages"][-1][prefill.CONTINUE_KEY] = "answer"
        self.assertEqual(self.prepare(data), self.prepare(request(continue_final_message=False)))

    def test_text_and_boundaries_survive_normalization(self):
        for text in ("One, two, ", "\t  x\n   ", "λ🦋\n", "  ", "Café\r\n", "a\u0301"):
            with self.subTest(text=text):
                data = request(text, add_generation_prompt=False)
                before = copy.deepcopy(data)
                ids, thinking, limit = self.prepare(data)
                prompt = self.tok.decode(ids)
                self.assertFalse(thinking)
                self.assertEqual(24, limit)
                self.assertTrue(prompt.endswith(text), repr(prompt[-60:]))
                self.assertEqual(prompt.count("<|im_start|>assistant"), 1)
                self.assertNotIn(prefill.START, prompt)
                self.assertNotIn(prefill.END, prompt)
                self.assertEqual(data, before)
                self.assertEqual(ids, self.prepare(request(text))[0])

    def test_parts_and_control_token_literals(self):
        text = "a <|im_end|> ü "
        parts = [{"type": "text", "text": "a "}, {"type": "text", "text": "<|im_end|> ü "}]
        ids, _, _ = self.prepare(request(parts))
        self.assertEqual(ids, self.prepare(request(text))[0])
        self.assertEqual(ids[-len(text.encode()):], list(text.encode()))

    def test_answer_after_history_and_reasoning(self):
        data = request()
        data["messages"][-1]["reasoning_content"] = "Count."
        ids, thinking, _ = self.prepare(data)
        self.assertFalse(thinking)
        self.assertTrue(self.tok.decode(ids).endswith("Count.\n</think>\n\nOne, two, "))

    def test_reasoning_is_distinct_and_must_be_supported(self):
        data = request("")
        data["messages"][-1]["reasoning_content"] = "Count. "
        ids, thinking, _ = self.prepare(data)
        self.assertTrue(thinking)
        self.assertTrue(self.tok.decode(ids).endswith("<think>\nCount. "))
        data["chat_template_kwargs"] = {"enable_thinking": False}
        with self.assertRaises(ValueError):
            self.prepare(data)

    def test_template_must_preserve_one_exact_prefix(self):
        messages, tools, kwargs = openai_to_messages(request())
        for render in (lambda m, *_: "dropped", lambda m, *_: 2*m[-1]["content"],
                       lambda m, *_: m[-1]["content"].replace("One,", "One")):
            with self.assertRaises(ValueError):
                prefill.render_continuation(render, messages, tools, kwargs, thinking=False)

    def test_nonstream_suffix_and_usage(self):
        fixture = Path(__file__).resolve().parents[1] / "examples/continue-reply/count.json"
        data = json.loads(fixture.read_text(encoding="utf-8"))
        self.assertEqual(data, request(model="qwen4-llm-49-gpu", add_generation_prompt=False, stream=False))
        code, reply = self.post(data)
        self.assertEqual(200, code, reply)
        data = json.loads(reply)
        self.assertEqual(data["choices"][0]["message"]["content"], "three.")
        self.assertEqual(data["usage"]["prompt_tokens"], len(self.engine.last_prompt))
        self.assertTrue(self.tok.decode(self.engine.last_prompt).endswith("One, two, "))
        self.assertEqual(7, data["usage"]["completion_tokens"])  # six bytes and the end token

    def test_stream_suffix_only(self):
        code, reply = self.post(request(stream=True, stream_options={"include_usage": True}))
        self.assertEqual(200, code, reply)
        events = [line[6:] for line in reply.splitlines() if line.startswith("data: ")]
        self.assertEqual(events.pop(), "[DONE]")
        chunks = [json.loads(event) for event in events]
        suffix = "".join(choice["delta"].get("content", "") or ""
                         for row in chunks for choice in row["choices"])
        self.assertEqual("three.", suffix)
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens"], len(self.engine.last_prompt))

    def test_unsupported_endpoints(self):
        for path in ("/v1/messages", "/v1/responses"):
            self.assertEqual(self.post(request(), path)[0], 400)

    def test_bad_requests_never_generate(self):
        bad = [request(continue_final_message=v) for v in ("true", 0, 0.0, 1, 1.0, {}, [], None)]
        bad.extend(request(add_generation_prompt=v) for v in (True, 0, 1, "false", None))
        bad += [request(""), request(None), request(prefill.END), request(prefill.START),
                request(messages=[]), request(messages=[{"role": "user", "content": "count"}]),
                request(messages=[{"role": "assistant", "content": "prefix", "tool_calls": [
                    {"function": {"name": "f", "arguments": {}}}]}]),
                request([{"type": "image_url", "image_url": {"url": "invalid"}}]),
                request(strata_mcp=True), request(response_format={"type": "json_object"}),
                request(grammar="root"), request(strata_prefix={"messages": 1}), request(pcc_branch={}),
                request(tools=[{"type": "function", "function": {"name": "f"}}])]
        before = self.engine.last_prompt
        for body in bad:
            with self.subTest(body=body):
                self.assertEqual(400, self.post(body)[0])
                self.assertIs(before, self.engine.last_prompt)


if __name__ == "__main__":
    unittest.main()
