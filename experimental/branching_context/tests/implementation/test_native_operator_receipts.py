"""Mixed operator receipts must cover canonical tokens without weakening batch-only receipts."""
import unittest
from concurrent.futures import CancelledError
from types import SimpleNamespace
from context_time_travel import execution_receipt as receipt
from context_time_travel.store import InvalidOperation
from context_time_travel.strata_backend import StrataBackend


class NativeOperatorReceiptTests(unittest.TestCase):
    def events(self):
        return [dict(operator='batched-prefill',position=0,count=2,
                     tokens_sha256=receipt.tokens_digest([1,2]),chunks=[[0,2]]),
                dict(operator='normal-verifier-decode',position=2,count=2,
                     tokens_sha256=receipt.tokens_digest([3,4]),chunks=[[2,1],[3,1]])]

    def test_mixed_receipt_covers_exact_history(self):
        events = self.events()
        self.assertEqual(receipt.validate_operator_schedule(events,[1,2,3,4],8), receipt.schedule_digest(events))

    def test_original_batch_only_contract_still_rejects_normal_operator(self):
        with self.assertRaises(ValueError):
            receipt.validate_schedule(self.events(),[1,2,3,4],8)

    def test_native_generation_cannot_claim_an_unexecuted_multi_token_window(self):
        events = self.events()
        events[1]['chunks'] = [[2,2]]
        with self.assertRaises(ValueError):
            receipt.validate_operator_schedule(events,[1,2,3,4],8)

    def test_changed_tokens_missing_work_and_unknown_operators_are_rejected(self):
        for change in ('tokens','gap','operator'):
            events = self.events()
            if change == 'tokens': events[1]['tokens_sha256'] = receipt.tokens_digest([4,3])
            elif change == 'gap': events[1]['chunks'] = [[3,1]]
            else: events[1]['operator'] = 'unmeasured-fast-path'
            with self.assertRaises(ValueError):
                receipt.validate_operator_schedule(events,[1,2,3,4],8)


class DirectPrefillCancellationTests(unittest.TestCase):
    def setUp(self):
        self.backend = StrataBackend.__new__(StrataBackend)
        self.backend.profile = {'execution': dict(resume_contract=receipt.DIRECT_RESUME_CONTRACT,
                                                 prefill_operator='layer-prefill',
                                                 prefill_chunk=32,capacity=1024)}
        self.backend.vocab_size = 1024
        self.backend._check = lambda lease: None
        self.backend.consume = self.consume
        self.calls = []
        self.prefix = (1,2,3)
        self.lease = SimpleNamespace(consumed=len(self.prefix))
        self.ids = tuple(range(642))

    def consume(self, lease, ids):
        self.calls.append(ids)
        position = lease.consumed
        self.backend.last_execution_receipt = dict(
            operator='layer-prefill',position=position,count=len(ids),tokens_sha256=receipt.tokens_digest(ids),
            chunks=[[position+offset,min(32,len(ids)-offset)] for offset in range(0,len(ids),32)])
        lease.consumed += len(ids)

    def test_batches_preserve_absolute_native_schedule(self):
        self.backend.consume_cancellable(self.lease,self.ids,lambda:False)
        self.assertEqual([len(ids) for ids in self.calls],[256,256,130])
        prefix_event = dict(operator='layer-prefill',position=0,count=3,chunks=[[0,3]],
                            tokens_sha256=receipt.tokens_digest(self.prefix))
        schedule = [prefix_event,self.backend.last_execution_receipt]
        receipt.validate_direct_schedule(schedule,self.prefix+self.ids,32,prefill='layer-prefill')
        self.assertEqual(schedule[1]['chunks'],
                         [[3+offset,min(32,642-offset)] for offset in range(0,642,32)])

    def test_cancellation_leaves_later_batches_unexecuted(self):
        with self.assertRaises(CancelledError):
            self.backend.consume_cancellable(self.lease,self.ids,lambda:bool(self.calls))
        self.assertEqual(self.calls,[self.ids[:256]])
        self.assertEqual(self.lease.consumed,len(self.prefix)+256)

    def test_invalid_late_token_or_capacity_is_refused_before_any_work(self):
        for ids in (self.ids+(-1,),self.ids+self.ids):
            with self.assertRaises(InvalidOperation):
                self.backend.consume_cancellable(self.lease,ids,lambda:False)
        self.assertEqual(self.calls,[])


if __name__ == '__main__':
    unittest.main()
