"""Test the private continuation control after dispatch authentication."""
from copy import deepcopy
import unittest

from pcc_output import from_format, pack, program, reply_control, request_constraint, unpack


def request(prefix='  Rain.\r\n\tλ '):
    return dict(continue_final_message=True, add_generation_prompt=False, messages=[
        dict(role='system', content='Write.'),
        dict(role='user', content='Weather?'),
        dict(role='assistant', content=prefix),
    ])


class ReplyControl(unittest.TestCase):
    def setUp(self):
        self.control = reply_control(request())
        self.wire = pack(self.control, 'existing-key')

    def test_recover_when_transport_drops_options(self):
        for prefix in ('  Rain.\r\n\tλ ', ' ', '共同', '✅', 'a\r\n'):
            row = request(prefix)
            wire = pack(reply_control(row), 'existing-key')
            before = deepcopy(row)
            row.pop('continue_final_message')
            row.pop('add_generation_prompt')
            self.assertEqual(unpack(wire, request=row), (None, 'existing-key'))
            self.assertEqual(row, before)

    def test_unchanged_flags_and_padding_fields(self):
        row = request()
        row['messages'][-1]['tool_calls'] = None
        before = deepcopy(row)
        self.assertEqual(unpack(self.wire, request=row), (None, 'existing-key'))
        self.assertEqual(row, before)

    def test_any_message_change_blocks_prefill(self):
        for i in range(3):
            row = request()
            row['messages'][i]['content'] += ' '
            row.pop('continue_final_message')
            with self.assertRaises(ValueError):
                unpack(self.wire, request=row)
            self.assertNotIn('continue_final_message', row)

    def test_legacy_unpack_or_public_program_reject_private_control(self):
        with self.assertRaises(ValueError):
            unpack(self.wire)
        with self.assertRaises(ValueError):
            program(self.control)
        self.assertIsNone(request_constraint(request()))
        with self.assertRaises(ValueError):
            request_constraint(dict(request(), response_format=self.control))

    def test_only_explicit_requests_create_authorization(self):
        row = request()
        row.pop('continue_final_message')
        with self.assertRaises(ValueError):
            reply_control(row)
        for flag in (False, 1, None, 'true'):
            with self.assertRaises(ValueError):
                reply_control(dict(row, continue_final_message=flag))
        with self.assertRaises(ValueError):
            unpack('ordinary-key', request=request())

    def test_conflicting_options(self):
        for changes in (dict(continue_final_message=False), dict(add_generation_prompt=True),
                        dict(add_generation_prompt=0), dict(tools=[{}]), dict(parallel_tool_calls=True),
                        dict(response_format={}), dict(grammar=''), dict(strata_prefix='a'),
                        dict(pcc_branch='a'), dict(qcodex_prepare={}), dict(tool_choice='required')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                unpack(self.wire, request={**request(), **changes})

    def test_plain_turns_only(self):
        for prefix in (None, 0, [], '', 'x\0', {}, [{'type': 'text', 'text': 'x'}]):
            with self.assertRaises(ValueError):
                reply_control(request(prefix))
        for row in (dict(role='user'), dict(role='tool'), dict(tool_calls=[]),
                    dict(reasoning_content='no'), dict(_pcc_continue='answer')):
            message = request()
            message['messages'][-1].update(row)
            with self.assertRaises(ValueError):
                reply_control(message)
        for messages in ([],None,[None],request()['messages'][:-1],request()['messages'][2:]):
            with self.assertRaises(ValueError):
                reply_control(dict(request(), messages=messages))

    def test_invalid_private_envelope(self):
        for wire in (pack({**self.control, 'more': 1}, ''), pack(self.control, self.wire),
                     pack({**self.control, 'source': 1}, ''), self.wire.split('.')[0]+'.***.'):
            with self.assertRaises(ValueError):
                unpack(wire, request=request())

    def test_preserve_existing_grammar_and_cache_behavior(self):
        old = from_format(grammar='root ::= "OK"')
        for spec in (old, None):
            wire = pack(spec, 'old')
            row = {'messages': [], 'temperature': 1}
            self.assertEqual(unpack(wire), (spec, 'old'))
            self.assertEqual(unpack(wire, request=row), (spec, 'old'))
            self.assertEqual(row, {'messages': [], 'temperature': 1})
            with self.assertRaises(ValueError):
                unpack(wire, request=request())
