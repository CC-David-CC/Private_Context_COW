"""Capability claims are bounded by the verified native protocol, not a model name."""
import unittest
from context_time_travel.capabilities import describe_dense, describe_strata, CapabilityError


def profile(backend='qwen35-llama.cpp'):
    return dict(backend=backend, model_contract_id='a'*64, execution_profile_id='b'*64,
        execution=dict(capacity=4096, state_format='qwen35-hybrid-frontier-v1',
            resume_contract='identical-native-batches-v1',
            generated_operator='llama-forward-consumed-v1',
            selected_token_protocol='consumed-selected-receipt-v1',
            sampling_protocol='full-vocab-min-p-u53-v2'))


class BackendCapabilityTests(unittest.TestCase):
    def test_dense_reports_serialized_hybrid_state_without_claiming_native_sharing(self):
        value = describe_dense(profile()).to_json()
        self.assertEqual(value['family'], 'dense')
        self.assertEqual(value['inputs'], ['text'])
        self.assertTrue(value['checkpoint_export'])
        self.assertTrue(value['checkpoint_import'])
        self.assertFalse(value['native_residency'])
        self.assertFalse(value['physical_prefix_sharing'])
        self.assertEqual(value['worker_topology'], 'independent')
        self.assertEqual(value['max_context'], 4096)

    def test_unknown_dense_codec_or_boundary_is_rejected(self):
        for key in ('state_format', 'resume_contract', 'selected_token_protocol'):
            value = profile(); value['execution'][key] = 'unknown'
            with self.subTest(key=key), self.assertRaises(CapabilityError):
                describe_dense(value)

    def test_moe_claims_require_matching_native_handshake(self):
        value = profile('strata')
        value['execution'].update(resume_contract='identical-native-operators-v1',
            generated_operator='normal-verifier-decode',
            native_request_protocol='consumed-greedy-ack-v1',
            grammar_selection_protocol='finite-mask-argmax-v1')
        ready = dict(native_request_protocol='consumed-greedy-ack-v1',
            selected_token_protocol='consumed-selected-receipt-v1',
            grammar_selection_protocol='finite-mask-argmax-v1',
            sampling_protocol='full-vocab-min-p-u53-v2')
        report = describe_strata(value, ready).to_json()
        self.assertEqual(report['family'], 'moe')
        self.assertTrue(report['native_residency'])
        self.assertFalse(report['physical_prefix_sharing'])
        for key in ready:
            broken = dict(ready); broken[key] = 'unknown'
            with self.subTest(key=key), self.assertRaises(CapabilityError):
                describe_strata(value, broken)

    def test_reports_are_detached_and_do_not_contain_host_paths(self):
        value = profile(); value['model_path'] = '/private/weights.gguf'
        report = describe_dense(value)
        first = report.to_json(); first['inputs'].append('image')
        self.assertEqual(report.to_json()['inputs'], ['text'])
        self.assertNotIn('model_path', report.to_json())

    def test_layer_prefill_keeps_the_profile_operator(self):
        value = profile('strata')
        value['execution'].update(resume_contract='identical-direct-operators-v1',
            prefill_operator='layer-prefill', generated_operator='direct-decode',
            state_format='qwen4-gdn-qsa-ple-v1')
        ready = {key:value['execution'][key] for key in (
            'prefill_operator','generated_operator','selected_token_protocol','sampling_protocol','state_format')}
        self.assertEqual(describe_strata(value, ready).resume_contract, 'identical-direct-operators-v1')
        with self.assertRaises(CapabilityError):
            describe_strata(value, dict(ready, prefill_operator='serial-prefill'))
        with self.assertRaises(CapabilityError):
            describe_strata(value, dict(ready, state_format='qwen4exp-gdn-qsa-ple-v1'))

    def test_qwen4_recurrent_graphs_require_matching_worker_handshake(self):
        value = profile('strata')
        value['execution'].update(resume_contract='identical-direct-operators-v1',
            prefill_operator='layer-prefill', generated_operator='direct-decode',
            state_format='qwen4-gdn-qsa-ple-v1', recurrent_graphs=True)
        ready = {key: value['execution'][key] for key in ('prefill_operator', 'generated_operator',
            'selected_token_protocol', 'sampling_protocol', 'state_format', 'recurrent_graphs')}
        self.assertEqual(describe_strata(value, ready).state_format, ready['state_format'])
        for reported in (False, 1):
            with self.subTest(reported=reported), self.assertRaises(CapabilityError):
                describe_strata(value, dict(ready, recurrent_graphs=reported))
        del value['execution']['recurrent_graphs']
        with self.assertRaises(CapabilityError):
            describe_strata(value, ready)

    def test_qwen4_nvfp4_requires_matching_format_and_distinct_codec(self):
        value = profile('strata')
        value['execution'].update(resume_contract='identical-direct-operators-v1',
            prefill_operator='layer-prefill', generated_operator='direct-decode',
            state_format='qwen4-gdn-qsa-ple-nvfp4-v1', kv_dtype='nvfp4')
        ready = {key: value['execution'][key] for key in ('prefill_operator', 'generated_operator',
            'selected_token_protocol', 'sampling_protocol', 'state_format', 'kv_dtype')}
        self.assertEqual(describe_strata(value, ready).state_format, ready['state_format'])
        with self.assertRaises(CapabilityError):
            describe_strata(value, dict(ready, kv_dtype='fp16'))
        value['execution']['state_format'] = 'qwen4-gdn-qsa-ple-v1'
        with self.assertRaises(CapabilityError):
            describe_strata(value, dict(ready, state_format='qwen4-gdn-qsa-ple-v1'))

    def test_qwen4_fp8_indexer_requires_matching_workers_and_codec(self):
        value = profile('strata')
        value['execution'].update(resume_contract='identical-direct-operators-v1',
            prefill_operator='layer-prefill', generated_operator='direct-decode', kv_dtype='nvfp4',
            state_format='qwen4-gdn-qsa-ple-nvfp4-fp8-indexer-v1', indexer_dtype='fp8')
        ready = {key: item for key, item in value['execution'].items()
                 if key not in ('capacity', 'resume_contract')}
        self.assertEqual(describe_strata(value, ready).state_format, ready['state_format'])
        with self.assertRaises(CapabilityError):
            describe_strata(value, dict(ready, indexer_dtype='fp32'))
        with self.assertRaises(CapabilityError):
            describe_strata(value, dict(ready, state_format='qwen4-gdn-qsa-ple-nvfp4-v1'))


if __name__ == '__main__': unittest.main()
