"""CPU protocol checks for the actual selected-token native receipt layout."""
import threading
import unittest
from context_time_travel.strata_backend import StrataBackend, _Lease, _validate_selected_token_capability
from context_time_travel.store import IntegrityError


class SelectedTokenReceiptTests(unittest.TestCase):
    def test_vllm_selected_decode_requires_pinned_text_profile(self):
        from context_time_travel.execution_receipt import DIRECT_RESUME_CONTRACT
        from context_time_travel.real import supports_consumed_selection
        execution = dict(resume_contract=DIRECT_RESUME_CONTRACT, generated_operator='direct-decode',
                         state_format='vllm-pcc-safetensors-v2', speculative_depth=0,
                         selected_token_protocol='consumed-selected-receipt-v1')
        self.assertTrue(supports_consumed_selection(dict(backend='vllm', execution=execution)))
        for key, wrong in [('state_format','other'), ('selected_token_protocol',None),
                           ('generated_operator','normal-verifier-decode'), ('speculative_depth',3),
                           ('resume_contract','identical-mixed-native-operators-v1')]:
            with self.subTest(key=key):
                self.assertFalse(supports_consumed_selection(dict(backend='vllm', execution={**execution,key:wrong})))

    def test_vllm_image_selection_requires_the_bound_disk_format(self):
        from context_time_travel.real import supports_consumed_selection
        from context_time_travel.vision_execution import RESUME_CONTRACT, VISION_PROTOCOL
        execution = dict(resume_contract=RESUME_CONTRACT, generated_operator='direct-decode',
                         state_format='vllm-pcc-image-safetensors-v2', speculative_depth=0,
                         vision_protocol=VISION_PROTOCOL, selected_token_protocol='consumed-selected-receipt-v1')
        self.assertTrue(supports_consumed_selection(dict(backend='vllm', execution=execution)))
        for key, wrong in [('vision_protocol',None), ('state_format','vllm-pcc-safetensors-v2'),
                           ('speculative_depth',3), ('resume_contract','identical-native-direct-operators-v1')]:
            with self.subTest(key=key):
                self.assertFalse(supports_consumed_selection(dict(backend='vllm', execution={**execution,key:wrong})))

    def test_vllm_selected_mtp_requires_supported_text_verifier(self):
        from context_time_travel.execution_receipt import DIRECT_RESUME_CONTRACT, MTP_VERIFIED_DECODE
        from context_time_travel.real import supports_consumed_selection
        execution = dict(resume_contract=DIRECT_RESUME_CONTRACT, generated_operator='direct-decode',
                         speculative_operator=MTP_VERIFIED_DECODE, state_format='vllm-pcc-safetensors-v2',
                         selected_token_protocol='consumed-selected-receipt-v1')
        for depth in (1, 2, 3, 4, -1, True):
            with self.subTest(depth=depth):
                profile = dict(backend='vllm', execution={**execution, 'speculative_depth': depth})
                supported = supports_consumed_selection(profile)
                self.assertEqual(supported, type(depth) is int and 1 <= depth <= 3)

    def test_grammar_tokenizer_is_bound_to_model_not_just_vocab_length(self):
        from tools.strata_tokenizer import Tokenizer
        from context_time_travel.grammar_first import GrammarEngine
        backend = object.__new__(StrataBackend)
        backend._tokens = ['A', '<eos>']
        backend._metadata = {'tokenizer.ggml.tokens': backend._tokens, 'tokenizer.ggml.merges': [],
            'tokenizer.ggml.token_type': [1, 3], 'tokenizer.ggml.eos_token_id': 1}
        def engine(letter):
            tokenizer = Tokenizer([letter, '<eos>'], [], [1, 3],
                                  special_ids={'tokenizer.ggml.eos_token_id': 1})
            return GrammarEngine(tokenizer, {'state': {'format': 'gbnf', 'source': 'root ::= "' + letter + '"'}},
                                 eos_tokens=[1])
        backend.validate_grammar_engine(engine('A'))
        with self.assertRaises(IntegrityError):
            backend.validate_grammar_engine(engine('B'))

    def test_capability_must_be_explicit_and_match_ready_frame(self):
        profile = {'execution': {'selected_token_protocol': 'consumed-selected-receipt-v1'}}
        for ready in ({}, {'selected_token_protocol': 'different'}):
            with self.assertRaises(IntegrityError):
                _validate_selected_token_capability(profile, ready)
        _validate_selected_token_capability(profile, {'selected_token_protocol': 'consumed-selected-receipt-v1'})
        _validate_selected_token_capability({'execution': {}}, {})  # Existing greedy profile.

    def backend(self, operator='normal-verifier-decode', position=4):
        backend = object.__new__(StrataBackend)
        backend.profile = {'execution': {'generated_operator': 'normal-verifier-decode',
            'resume_contract': 'identical-native-operators-v1', 'prefill_chunk': 8, 'capacity': 64}}
        backend.vocab_size = 8
        counters = iter([{'forward_tokens': 4}, {'forward_tokens': 5}])
        backend._refresh_stats = lambda: next(counters)
        backend._request = lambda command: {'status': 'ok', 'consumed': 5, 'operator': operator,
            'position': position, 'count': 1, 'chunks': [[position, 1]]}
        lease = _Lease(backend, bound=True, consumed=4, state='ACTIVE', _owner_thread=threading.get_ident())
        backend._active = lease
        return backend, lease

    def test_receipt_matches_actual_selected_operator_and_position(self):
        backend, lease = self.backend()
        backend.consume_generated(lease, (2,))
        self.assertEqual(lease.consumed, 5)
        self.assertEqual(backend.last_execution_receipt['chunks'], [[4, 1]])
        self.assertEqual(backend.last_execution_receipt['operator'], 'normal-verifier-decode')

    def test_wrong_operator_or_position_is_not_relabelled(self):
        for operator, position in [('batched-prefill', 4), ('normal-verifier-decode', 5)]:
            backend, lease = self.backend(operator, position)
            with self.assertRaises(IntegrityError):
                backend.consume_generated(lease, (2,))
            self.assertFalse(hasattr(backend, 'last_execution_receipt'))


if __name__ == '__main__':
    unittest.main()
