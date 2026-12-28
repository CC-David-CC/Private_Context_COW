"""Offline build checks. The allocation regression has a separate native probe."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from native.qwen4_q4.cache_overlay import BEFORE, HEADER, fixed, prepare


class CacheOverlayTest(TestCase):
    def test_reject_partial_or_duplicate_context(self):
        for raw in (b"", BEFORE, BEFORE * 2, b"changed\n" + BEFORE):
            with self.subTest(size=len(raw)), self.assertRaises(ValueError):
                fixed(raw)

    def test_checked_out_engine_is_never_patched(self):
        with TemporaryDirectory() as tmp:
            inc = Path(tmp)
            source = inc / HEADER
            source.parent.mkdir(parents=True)
            source.write_bytes(BEFORE)
            for output in (inc, inc / "sub", inc / "sub" / ".."):
                with self.assertRaisesRegex(ValueError, "out-of-source"):
                    prepare(inc, output)
            self.assertEqual(source.read_bytes(), BEFORE)

    def test_unknown_source_leaves_existing_build_alone(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc, dest = root / "inc", root / "dst"
            (inc / HEADER).parent.mkdir(parents=True)
            (dest / HEADER).parent.mkdir(parents=True)
            (inc / HEADER).write_bytes(BEFORE)
            (dest / HEADER).write_bytes(b"prior")
            with self.assertRaisesRegex(ValueError, "Unrecognized"):
                prepare(inc, dest)
            self.assertEqual((dest / HEADER).read_bytes(), b"prior")
