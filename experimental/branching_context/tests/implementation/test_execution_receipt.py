"""Execution receipts bind completed native requests to canonical token ranges."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import unittest

spec = importlib.util.spec_from_file_location('execution_receipt',
    Path(__file__).resolve().parents[2] / 'src/context_time_travel/execution_receipt.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
validate_schedule, schedule_digest = module.validate_schedule, module.schedule_digest


class ExecutionReceiptTests(unittest.TestCase):
    def test_speculative_windows_use_the_pinned_depth_and_consumed_range(self):
        history = (12, 13, 14, 15, 16, 17)
        prompt = dict(operator='serial-prefill', position=0, count=1, chunks=[[0,1]],
                      tokens_sha256=module.tokens_digest(history[:1]))
        decoded = dict(operator=module.MTP_VERIFIED_DECODE, position=1, count=5, chunks=[[1,3],[4,2]],
                       tokens_sha256=module.tokens_digest(history[1:]))
        schedule = [prompt, decoded]
        self.assertEqual(module.validate_direct_schedule(schedule, history, 1, speculative_depth=2),
                         schedule_digest(schedule))
        for depth in (0, 1, 5, True):
            with self.assertRaises(ValueError):
                module.validate_direct_schedule(schedule, history, 1, speculative_depth=depth)
        with self.assertRaises(ValueError):
            module.validate_direct_schedule([prompt, dict(decoded, chunks=[[1,3],[5,1]])],
                                            history, 1, speculative_depth=2)

    def test_direct_schedule_rejects_foreign_operator_and_nonserial_chunks(self):
        history = (100, 101, 102)
        feed = dict(operator='serial-prefill', position=0, count=2, chunks=[[0,1],[1,1]],
                    tokens_sha256=module.tokens_digest(history[:2]))
        decode = dict(operator='direct-decode', position=2, count=1, chunks=[[2,1]],
                      tokens_sha256=module.tokens_digest(history[2:]))
        self.assertEqual(module.validate_direct_schedule([feed,decode],history,2),
                         schedule_digest([feed,decode]))
        with self.assertRaises(ValueError):
            module.validate_direct_schedule([dict(feed,chunks=[[0,2]]),decode],history,2)
        with self.assertRaises(ValueError):
            module.validate_direct_schedule([feed,dict(decode,operator='normal-verifier-decode')],history,2)
        with self.assertRaises(ValueError):
            module.validate_operator_schedule([feed,decode],history,2)
        layer_feed = dict(feed, operator='layer-prefill', chunks=[[0,2]])
        self.assertEqual(module.validate_direct_schedule([layer_feed,decode],history,2,prefill='layer-prefill'),
                         schedule_digest([layer_feed,decode]))
        with self.assertRaises(ValueError):
            module.validate_direct_schedule([layer_feed,decode],history,2)
        with self.assertRaises(ValueError):
            module.validate_direct_schedule([dict(layer_feed,operator='direct-decode'),decode],history,2,
                                            prefill='layer-prefill')

    def test_valid_and_different_partition_identity(self):
        history = (100, 101, 102)
        def event(start, count, chunks):
            import struct
            return dict(operator='batched-prefill', position=start, count=count,
                tokens_sha256=hashlib.sha256(struct.pack('<'+'q'*count, *history[start:start+count])).hexdigest(),
                chunks=chunks)
        a = [event(0,3,[[0,2],[2,1]])]
        b = [event(0,2,[[0,2]]),event(2,1,[[2,1]])]
        validate_schedule(a,history,2)
        validate_schedule(b,history,2)
        self.assertNotEqual(schedule_digest(a),schedule_digest(b))
        for bad in ([], [dict(a[0],operator='normal-decode')],
                    [dict(a[0],position=1)], [dict(a[0],tokens_sha256='0'*64)],
                    [dict(a[0],chunks=[[0,3]])], [dict(a[0],count=True)]):
            with self.assertRaises(ValueError): validate_schedule(bad,history,2)


if __name__ == '__main__': unittest.main()
