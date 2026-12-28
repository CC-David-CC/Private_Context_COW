"""Token constraints for serial Strata, Qwen CPU and Nano. llguidance 1.9.1.

The engine owns logits. A cursor owns only the grammar and accepted output
since the start of the response. No request changes the base vocabulary.
"""
import base64
import copy
from functools import lru_cache
import hashlib
import json
import math
import re
import struct

import llguidance as ll

if ll.__version__ != "1.9.1":
    raise ImportError("Install the PCC llguidance pin")

PREFIX = 'pcc-structured-v1.'
LIMITS = ll.LLParserLimits(max_grammar_size=500000, max_lexer_states=250000,
                           verbose_errors=False)


def _encode(o):
    return json.dumps(o, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':'), sort_keys=True).encode()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON object key")
    return obj


def _read(text):
    def invalid(_):
        raise ValueError("Non-finite JSON number")
    try:
        value = json.loads(text, object_pairs_hook=_unique, parse_constant=invalid)
        _encode(value)  # also rejects overflow floats and unpaired surrogates
        return value
    except (TypeError, RecursionError, UnicodeError, ValueError) as e:
        raise ValueError("Invalid JSON") from e


def _check_schema(schema, depth=0):
    if depth > 8 or not isinstance(schema, dict):
        raise ValueError("Expected a bounded, inline schema")
    kind = schema.get("type")
    if not depth and kind != 'object':
        raise ValueError("The root must be an object")
    if isinstance(kind, list) and len(kind) == 2 and 'null' in kind:
        kind = next((k for k in kind if k != 'null'), None)
    fields = set(schema) - {'type', 'description', 'title'}
    if kind == 'object':
        props = schema.get('properties')
        if (fields != {'properties','required','additionalProperties'}
                or schema.get('additionalProperties') is not False
                or not isinstance(props,dict) or len(props) > 64
                or not isinstance(schema.get('required'),list)
                or not all(isinstance(x,str) for x in schema['required'])
                or set(schema['required']) != set(props)):
            raise ValueError("Use a closed object with every property required")
        for child in props.values():
            _check_schema(child, depth+1)
    elif kind == 'array' and fields <= {'items','minItems','maxItems'}:
        _check_schema(schema.get('items'),depth+1)
    elif kind == 'string' and fields <= {'enum','minLength','maxLength'}:
        pass
    elif kind in ('number','integer') and fields <= {'enum','minimum','maximum'}:
        pass
    elif kind in ('boolean','null') and not fields:
        pass
    else:
        raise ValueError("Unsupported JSON Schema keyword or type")
    for key in ('minItems','maxItems','minLength','maxLength'):
        if key in schema and (type(schema[key]) is not int or not 0 <= schema[key] <= 400000):
            raise ValueError("Invalid schema bound")


def from_format(fmt=None, *, grammar=None):
    """Canonicalize the public request before admission. No remote refs."""
    try:
        if len(_encode([fmt,grammar])) > 16384:
            raise ValueError("Oversized output format")
        if grammar is not None:
            if fmt is not None or not isinstance(grammar,str) or not grammar.strip():
                raise ValueError("Specify one inline GBNF grammar")
            spec = dict(kind='gbnf',source=grammar)
        elif fmt == {'type':'json_object'}:
            spec = dict(kind='json_object',source={'type':'object'})
        elif isinstance(fmt,dict) and set(fmt)=={'type','json_schema'} and fmt['type']=='json_schema':
            obj = fmt['json_schema']
            if (not isinstance(obj,dict) or set(obj)-{'name','description','strict','schema'}
                    or not isinstance(obj.get('name'),str)
                    or not re.fullmatch('[a-zA-Z0-9_-]{1,64}',obj['name'])
                    or type(obj.get('strict',True)) is not bool):
                raise ValueError("Invalid schema metadata")
            schema = obj.get('schema')
            _check_schema(schema)
            from jsonschema import Draft202012Validator as Validator
            Validator.check_schema(schema)
            spec = dict(kind='json_schema',source=schema)
        elif fmt is None or fmt == {'type':'text'}:
            return None
        else:
            raise ValueError("Unknown output format")
        program(spec)
        return spec
    except Exception as e:
        raise ValueError("Invalid or unsupported output constraint") from e


def program(spec):
    if (not isinstance(spec,dict) or set(spec) != {'kind','source'}
            or len(_encode(spec)) > 16384):
        raise ValueError("Invalid or oversized constraint")
    if spec['kind']=='gbnf':
        source = spec['source']
        if not isinstance(source,str) or '\x00' in source:
            raise ValueError("Invalid grammar")
        grammar = ll.grammar_from('gbnf',source)
    elif spec['kind'] in ('json_object','json_schema'):
        grammar = ll.grammar_from('json_schema',_encode(spec['source']).decode())
    else:
        raise ValueError("Unknown grammar kind")
    if ll.LLMatcher.validate_grammar(grammar, limits=LIMITS):
        raise ValueError("Unsupported grammar")
    return grammar


def validate_text(spec, text):
    if not isinstance(text,str):
        raise ValueError('Missing text')
    if spec['kind']=='gbnf':
        # Check the returned bytes, independently of model token boundaries.
        m = ll.LLMatcher(Alphabet.bytes().ll,program(spec),limits=LIMITS)
        data = text.encode()
        for start in range(0,len(data),4096):
            if not m.consume_tokens(list(data[start:start+4096])) or m.is_error():
                raise ValueError('Invalid grammar output')
        if not m.is_accepting() or m.is_error():
            raise ValueError('Unfinished grammar output')
        return
    from jsonschema import Draft202012Validator as Validator
    if not Validator(spec['source']).is_valid(_read(text)):
        raise ValueError("Answer failed schema validation")


def pack(spec, inner):
    """Wrap an internal cache key before the gateway signs the complete value."""
    if spec is None:
        return inner
    return PREFIX + base64.urlsafe_b64encode(_encode(spec)).decode() + '.' + inner


def reply_control(request):
    """Bind the exact text history to the existing authenticated dispatch envelope.

    The public client supplies ordinary Chat Completions fields. Only the
    gateway creates this internal control. A worker must verify the outer
    dispatch signature before passing the request into unpack().
    """
    if (not isinstance(request, dict)
            or request.get('continue_final_message') is not True
            or request.get('add_generation_prompt', False) is not False
            or request.get('tools') or request.get('tool_choice') not in (None, 'auto', 'none')
            or request.get('parallel_tool_calls') or request.get('strata_mcp')
            or any(k in request for k in ('grammar', 'response_format', 'qcodex_prepare',
                                          'strata_prefix', 'pcc_branch'))):
        raise ValueError("Expected plain assistant continuation")
    messages = request.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected an unfinished text conversation")
    history = []
    start = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or any(
                v is not None and k not in ('role', 'content') for k, v in message.items()):
            raise ValueError("Expected only text messages for assistant continuation")
        role, text = message.get('role'), message.get('content')
        if index == 0 and role == 'system':
            start = 1
        elif role != ('user' if (index-start) % 2 == 0 else 'assistant'):
            raise ValueError("Expected alternating user and assistant messages")
        if (not isinstance(text, str) or not text or '\x00' in text
                or (role != 'assistant' and not text.strip())):
            raise ValueError("Expected nonempty message text")
        history.append([role, text])
    if history[-1][0] != 'assistant':
        raise ValueError("Expected an unfinished assistant reply")
    return {'kind': 'assistant_prefix_v1', 'source': hashlib.sha256(_encode(history)).hexdigest()}


def unpack(inner, *, request=None):
    """Unwrap a verified internal envelope. Legacy callers cannot enable prefill."""
    if request is not None and not isinstance(request, dict):
        raise ValueError("Expected a chat request")
    unsigned = request is not None and request.get('continue_final_message', False) is not False
    if not inner.startswith(PREFIX):
        if unsigned:
            raise ValueError("Missing assistant continuation authorization")
        return None, inner
    encoded, sep, original = inner[len(PREFIX):].partition('.')
    if not sep or len(encoded) > 22000:
        raise ValueError("Malformed constraint envelope")
    spec = _read(base64.b64decode(encoded, altchars=b'-_',validate=True))
    if isinstance(spec, dict) and spec.get('kind') == 'assistant_prefix_v1':
        if (request is None or original.startswith(PREFIX)
                or spec != reply_control({'continue_final_message': True, **request})):
            raise ValueError("Assistant continuation does not match the authorized text")
        request.update(continue_final_message=True, add_generation_prompt=False)
        return None, original
    if unsigned:
        raise ValueError("Cannot mix assistant continuation and output constraints")
    program(spec)
    return spec, original


class Alphabet:
    """Immutable byte vocabulary. Control and padding ids cannot emit text."""
    def __init__(self,tokens,controls,eos,encode):
        self.eos_token_id = eos
        self.bos_token_id = None
        self.tokens = tuple(tokens)
        self.size = len(tokens)
        self.special_token_ids = sorted(set(controls)|{eos})
        self.encode = encode
        h = hashlib.sha256(_encode([eos,self.special_token_ids]))
        for piece in tokens:
            h.update(struct.pack('<I',len(piece)))
            h.update(piece)
        self.digest = h.hexdigest()
        self.ll = ll.LLTokenizer(ll.TokenizerWrapper(self),n_vocab=self.size,eos_token=eos,slices=[])
        self.forbidden = sum(1<<i for i in self.special_token_ids if i!=eos)

    def __call__(self, data):
        return self.encode(data.decode() if isinstance(data,bytes) else data)

    @staticmethod
    @lru_cache(maxsize=1)
    def bytes():
        return Alphabet([bytes([i]) for i in range(256)]+[b'<eos>'], [256],256,
                        lambda s:list(s.encode()))

    @staticmethod
    @lru_cache(maxsize=2)
    def qwen(tok):
        controls = [i for i,k in enumerate(tok.token_types) if k in (3,5)]
        return Alphabet([tok.token_bytes(i) for i in range(len(tok.tokens))],
                        controls,248046,lambda text:tok.encode(text,parse_special=False))

    @staticmethod
    @lru_cache(maxsize=1)
    def tekken(tok):
        pieces = [f'<special_{i}>'.encode() if i<1000 else tok.id_to_byte_piece(i)
                  for i in range(tok.n_words)]
        return Alphabet(pieces,range(1000),2,lambda text:tok.encode(text,bos=False,eos=False))


class Cursor:
    """A single output scope with a replayable immutable checkpoint."""
    def __init__(self,alphabet,spec):
        self.alphabet = alphabet
        self.spec = copy.deepcopy(spec)
        self.matcher = ll.LLMatcher(alphabet.ll,program(spec),limits=LIMITS)
        if self.matcher.is_error():
            raise ValueError('Matcher initialization failed')
        self.history = []
        self._mask = None
        self.done = False

    def fork(self, *, tentative=False):
        child = copy.copy(self)
        child.history = [] if tentative else self.history.copy()
        child.matcher = self.matcher.deep_copy()
        return child

    def mask(self):
        if self.done:
            raise ValueError("Grammar has ended")
        if self._mask is None:
            bits = int.from_bytes(self.matcher.compute_bitmask(),'little')
            a = self.alphabet
            bits &= ((1<<a.size)-1) ^ a.forbidden
            if self.matcher.is_error() or not bits:
                raise ValueError('Grammar permits no tokens')
            self._mask = bits.to_bytes((a.size+7)//8,'little')
        return self._mask

    def allowed(self, token):
        return (type(token) is int and 0<=token<self.alphabet.size
                and bool(self.mask()[token>>3] & (1<<(token&7))))

    def consume(self, token):
        if not self.allowed(token):
            raise ValueError("Token violates grammar")
        if not self.matcher.consume_token(token) or self.matcher.is_error():
            raise ValueError("Grammar rejected token")
        self.done = token == self.alphabet.eos_token_id
        self.history.append(token)
        self._mask = None

    def choose(self, scores):
        import numpy as np
        size = self.alphabet.size
        valid = np.unpackbits(np.frombuffer(self.mask(),dtype='u1'),bitorder='little')[:size].view(bool)
        if (scores.numel() if hasattr(scores,'numel') else scores.size) < size:
            raise ValueError("Logits do not cover vocabulary")
        flat = scores.reshape(-1)[:size]
        if isinstance(flat,np.ndarray):
            token = int(np.where(valid,flat,-np.inf).argmax())
            score = float(flat[token])
        else:
            import torch
            keep = torch.as_tensor(valid,device=flat.device)
            token = int(flat.masked_fill(~keep,-torch.inf).argmax().item())
            score = float(flat[token].item())
        if not self.allowed(token) or not math.isfinite(score):
            raise ValueError('No finite legal prediction')
        return token

    def snapshot(self):
        body = _encode(dict(v=1,parser=ll.__version__,alphabet=self.alphabet.digest,
                            spec=self.spec,ids=self.history))
        return hashlib.sha256(body).digest()+body

    @classmethod
    def restore(cls,alphabet,spec,saved,history):
        if (not isinstance(saved,bytes) or len(saved)<32
                or hashlib.sha256(saved[32:]).digest()!=saved[:32]):
            raise ValueError("Corrupt grammar checkpoint")
        cur = cls(alphabet,spec)
        # Authoritative accepted history and parser identity must match.
        for token in history:
            cur.consume(token)
        if cur.snapshot()!=saved:
            raise ValueError("Grammar checkpoint identity mismatch")
        return cur


def request_constraint(body):
    """Parse the direct-output profile before signing or reserving credit."""
    if not isinstance(body, dict):
        raise ValueError("Expected a chat request")
    if 'grammar' in body and ('response_format' in body or body['grammar'] is None):
        raise ValueError("Specify one output format")
    if 'response_format' in body and body['response_format'] is None:
        raise ValueError("Missing output format")
    spec = from_format(body.get('response_format'), grammar=body.get('grammar'))
    if spec is not None and (body.get('stop') is not None or body.get('tools')
                             or body.get('tool_choice', 'none') not in ('none', 'auto')
                             or body.get('n', 1) != 1):
        raise ValueError("Expected a single final response without tool calls or stop strings")
    return spec


def validate_result(spec, result):
    """No partial text, extra completions, refusal or tool substitution."""
    try:
        choice, = result['choices']
        msg = choice['message']
        if (choice['finish_reason'] != 'stop' or msg['role'] != 'assistant'
                or msg.get('refusal') or msg.get('tool_calls') or msg.get('function_call')
                or msg.get('reasoning_content')):
            raise ValueError("Expected a complete final answer")
        validate_text(spec, msg['content'])
    except (TypeError, KeyError, AttributeError, RecursionError, ValueError) as e:
        raise ValueError("Invalid or incomplete structured response") from e
