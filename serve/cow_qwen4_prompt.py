"""Use the pinned Qwen4 segment renderer for text requests."""
import hashlib
import json
from pathlib import Path

from .cow_prompt_encoder import CowPromptEncoder


class Qwen4PromptEncoder(CowPromptEncoder):
    has_reasoning_instruction_when_off = True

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

    def _user_suffix_thinking(self):
        options = self.template_kwargs
        if (set(options) - {'enable_thinking', 'reasoning_effort', 'preserve_thinking'}
                or options.get('preserve_thinking', True) is not True):
            raise ValueError('Qwen4 continuation requires a pinned preserve-thinking renderer')
        effort = self.tok.chat.normalize_thinking_controls(options.get('enable_thinking'),
            options.get('reasoning_effort'))
        return effort != 'off'

    def _user_frame(self, content):
        if not isinstance(content, str):
            raise ValueError('User frame requires plain text')
        self._user_suffix_thinking()
        anchor = [{'role': 'system', 'content': 'COW suffix boundary reference.'}]
        prior = self.tok.chat.render_tokens(anchor, **self.template_kwargs)
        appended = self.tok.chat.render_tokens(anchor + [{'role': 'user', 'content': content}],
            **{**self.template_kwargs, 'add_generation_prompt': True})
        if not prior or appended[:len(prior)] != prior or len(appended) <= len(prior):
            raise ValueError('Qwen4 template has no stable user-frame boundary')
        frame = tuple(appended[len(prior):])
        controls = self.tok.special_tokens
        if (frame[0] != controls['<|im_start|>'] or frame.count(controls['<|im_start|>']) != 2
                or frame.count(controls['<|im_end|>']) != 1):
            raise ValueError('Qwen4 user frame has unexpected control-token boundaries')
        return frame
