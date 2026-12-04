"""Use the pinned Qwen4 segment renderer for text requests."""
import hashlib
import json
from pathlib import Path

from .cow_prompt_encoder import CowPromptEncoder


class Qwen4PromptEncoder(CowPromptEncoder):
    def __init__(self, tokenizer, template_kwargs, model_contract_id):
        super().__init__(tokenizer, None, template_kwargs)
        if model_contract_id is None:
            self.renderer_id = None
        else:
            identity = {
                'model_contract_id': model_contract_id,
                'tokenizer_files': tokenizer.input_sha256,
                'template_kwargs': self.template_kwargs,
                'prompt_encoder_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
            encoded = json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False)
            self.renderer_id = hashlib.sha256(encoded.encode()).hexdigest()

    def render(self, messages, *, add_generation_prompt):
        return self.tok.chat.render_string(messages, **{**self.template_kwargs,
            'add_generation_prompt': add_generation_prompt})

    def encode_rendered(self, messages, rendered, add_generation_prompt):
        if rendered != self.render(messages, add_generation_prompt=add_generation_prompt):
            raise ValueError('Qwen4 rendered prompt changed between render and encode')
        return self.tok.chat.render_tokens(messages, **{**self.template_kwargs,
            'add_generation_prompt': add_generation_prompt})
