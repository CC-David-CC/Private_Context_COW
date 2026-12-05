"""Qwen4 token IDs and the pinned, segment-aware chat protocol."""

import base64
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
from types import ModuleType

if __package__:
    from .safetensors_source import json_object
else:
    from safetensors_source import json_object


ENCODER_SHA256 = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
FIRST_SPECIAL = 248044
VOCAB_SIZE = 248320
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@lru_cache(maxsize=1)
def _chat_protocol(code):
    # The checkpoint supplies this stdlib-only renderer. Execute exactly the
    # reviewed source bytes, with no remote-code loader or Python bytecode cache.
    if hashlib.sha256(code).hexdigest() != ENCODER_SHA256:
        raise ValueError("unrecognized Qwen4 official chat encoder")
    module = ModuleType("_strata_pinned_qwen4_chat_encoder")
    sys.modules[module.__name__] = module
    try:
        exec(compile(code, "encoding_qwen4.py", "exec"), vars(module))
    finally:
        del sys.modules[module.__name__]
    return module


def _ranks(data):
    ranks = {}
    for line in data.splitlines():
        encoded, rank = line.split()
        value = base64.b64decode(encoded, validate=True)
        if value in ranks or not value:
            raise ValueError("duplicate or empty Qwen4 BPE token")
        ranks[value] = int(rank)
    if set(ranks.values()) != set(range(FIRST_SPECIAL)) or any(bytes([b]) not in ranks for b in range(256)):
        raise ValueError("Qwen4 ordinary token ranks must cover the entire base vocabulary")
    return ranks


def _specials(data):
    added = json_object(data)["added_tokens_decoder"]
    if any(str(int(index)) != index or not FIRST_SPECIAL <= int(index) < VOCAB_SIZE for index in added):
        raise ValueError("Qwen4 special token ID is outside the reserved range")
    tokens = {
        added.get(str(i), {"content": f"<|reserved_token_{i}|>"})["content"]: i
        for i in range(FIRST_SPECIAL, VOCAB_SIZE)
    }
    if len(tokens) != VOCAB_SIZE - FIRST_SPECIAL or tokens.get("<|endoftext|>") != FIRST_SPECIAL:
        raise ValueError("Qwen4 special tokens do not match the reserved vocabulary")
    if tokens.get("<|im_start|>") != 248045 or tokens.get("<|im_end|>") != 248046:
        raise ValueError("Qwen4 message delimiters have incompatible token IDs")
    return tokens


class Qwen4Tokenizer:
    vocab_size = VOCAB_SIZE
    token_types = (1,) * FIRST_SPECIAL + (3,) * (VOCAB_SIZE - FIRST_SPECIAL)
    pre = PATTERN

    def __init__(self, directory):
        from tiktoken import Encoding

        directory = Path(directory)
        ranks = (directory / "tiktoken.model").read_bytes()
        config = (directory / "tokenizer_config.json").read_bytes()
        encoder = (directory / "encoding_qwen4.py").read_bytes()
        self.special_tokens = _specials(config)
        self.special_ids = {'eos_token_id': self.special_tokens['<|im_end|>']}
        self.encoding = Encoding(name="strata-qwen4", pat_str=PATTERN, mergeable_ranks=_ranks(ranks),
                                 special_tokens=self.special_tokens, explicit_n_vocab=VOCAB_SIZE)
        self._protocol = _chat_protocol(encoder)
        self.chat = self._protocol.Qwen4ChatEncoder(self)
        self.input_sha256 = {name: hashlib.sha256(data).hexdigest() for name, data in (
            ("tiktoken.model", ranks), ("tokenizer_config.json", config), ("encoding_qwen4.py", encoder),
        )}

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode_ordinary(text)

    def encode(self, text, parse_special=False, plain=()):
        if not parse_special or not plain:
            return self.tokenize_segment(text, allow_special=parse_special)
        ids = []
        position = 0
        for start, end in plain:
            if not position <= start <= end <= len(text):
                raise ValueError("Qwen4 ordinary spans must be ordered and nonoverlapping")
            ids.extend(self.tokenize_segment(text[position:start], allow_special=True))
            ids.extend(self.tokenize_segment(text[start:end]))
            position = end
        ids.extend(self.tokenize_segment(text[position:], allow_special=True))
        return ids

    def token_bytes(self, token):
        return self.encoding.decode_single_token_bytes(token)

    def parse_assistant_response_ids(self, ids):
        return self._protocol.parse_assistant_response_ids(ids, self)

    def decode(self, ids, errors="replace"):
        return self.encoding.decode(ids, errors=errors)
