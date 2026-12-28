"""CPU test with the Tekken fixture distributed in mistral-common. No model downloads."""

import copy
from pathlib import Path
import sys
import unittest

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native" / "nemochonk"))
from assistant_prefix import encode_prefix


def fields(prefix):
    return {"messages": [{"role": "user", "content": "Count."},
                         {"role": "assistant", "content": prefix}]}


class NanoPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = MistralTokenizer.v3(is_tekken=True)
        cls.raw = cls.tokenizer.instruct_tokenizer.tokenizer

    def test_matches_official_prefix_when_no_trimming(self):
        req = fields("One, two,")
        ids, _ = encode_prefix(self.tokenizer, ChatCompletionRequest, req)
        req["messages"][-1]["prefix"] = True
        official = self.tokenizer.encode_chat_completion(ChatCompletionRequest.model_validate(req))
        self.assertEqual(official.tokens, ids)

    def test_lossless_prefix(self):
        for original in ["  One, two, ", "λ\r\n    ", "🪐", " ", "a\tb", "a\u0301"]:
            with self.subTest(original=original):
                data = fields(original)
                saved = copy.deepcopy(data)
                ids, _ = encode_prefix(self.tokenizer, ChatCompletionRequest, data)
                self.assertEqual(data, saved)
                tokens = self.raw.encode(original, bos=False, eos=False)
                self.assertEqual(ids[-len(tokens):], tokens)
                self.assertEqual(b"".join(self.raw.id_to_byte_piece(i) for i in tokens), original.encode())
                self.assertNotEqual(ids[-1], self.raw.eos_id)

    def test_incompatible_template_is_not_accepted(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        with patch.object(self.tokenizer, "encode_chat_completion", return_value=SimpleNamespace(tokens=[1, 2])):
            with self.assertRaisesRegex(ValueError, "open"):
                encode_prefix(self.tokenizer, ChatCompletionRequest, fields("a"))

    def test_rejects_tools_missing_text_and_wrong_role(self):
        for req in [fields(""), fields(None), fields([]), dict(fields("a"), tools=[{}]),
                    {"messages": [{"role": "user", "content": "a"}]}]:
            with self.subTest(req=req), self.assertRaises(ValueError):
                encode_prefix(self.tokenizer, ChatCompletionRequest, req)


if __name__ == "__main__":
    unittest.main()
