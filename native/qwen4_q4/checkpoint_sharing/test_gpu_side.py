"""No GPU needed. Check native prefill flags and validate the saved token boundary."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
import struct
import tempfile

import gpu_side
from test_transfer import tiny


class NativePrefix(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.parent, self.child = root / "parent", root / "child"
        self.original = list(range(6))
        self.shared = [6, 7, 8]
        self.meter = Mock(prefix=6, fresh=3)
        self.engine = Mock(
            batch=0, last={"generated": 0, "prompt_tokens": 10, "reused": 6}
        )
        self.engine.session_file.side_effect = [{"tokens": 6}, {"tokens": 9}]
        self.engine.generate.return_value = iter([None])
        self.child.write_bytes(
            tiny(9).replace(bytes(range(36)), struct.pack("<9I", *range(9)), 1)
        )

    def run_prefill(self):
        gpu_side.prefill(
            self.engine,
            self.meter,
            self.parent,
            self.child,
            self.original,
            self.shared,
            42,
        )

    def test_no_lookahead_or_reply_in_export(self):
        self.run_prefill()
        call = self.engine.generate.call_args
        self.assertEqual(call.args[:3], (list(range(9)) + [42], 0, {}))
        self.assertTrue(call.kwargs["prefill_only"])
        self.meter.progress.assert_called_once_with(9)

    def test_wrong_native_count(self):
        self.engine.last["reused"] = 5
        with self.assertRaises(ValueError):
            self.run_prefill()

    def test_wrong_native_tokens(self):
        self.shared[-1] = 29
        with self.assertRaises(ValueError):
            self.run_prefill()

    def test_output_refused(self):
        self.engine.generate.return_value = iter([7])
        with self.assertRaises(ValueError):
            self.run_prefill()

    def test_spool_confined_to_order(self):
        with self.assertRaises(ValueError):
            gpu_side.spool(self.parent, "../test")
