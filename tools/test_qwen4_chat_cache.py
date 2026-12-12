"""Disk inventory, replacement races and cold restore with a fake engine."""
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native.qwen4_q4 import chat_cache, tip_cache


class CacheTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scope = "a" * 64
        self.slot = self.root / (self.scope + ".slot")
        self.slot.write_bytes(b"first")
        self.inspect = lambda version="": chat_cache.inspect(self.root, self.root, self.scope, version)

    def test_clear_scope(self):
        named = self.root / ("b" * 64 + ".slot")
        other = self.root / ("c" * 64 + ".slot")
        named.write_bytes(b"tip")
        other.write_bytes(b"other")
        chat_cache.remember(self.root, self.scope, "named", named.stem, 5)
        old = self.inspect()["automatic"]["version"]
        self.slot.write_bytes(b"replacement")
        with self.assertRaises(ValueError):
            self.inspect(old)
        row = self.inspect(self.inspect()["automatic"]["version"])
        self.assertEqual(row["removed"], 11)
        self.assertFalse(self.slot.exists())
        self.assertEqual(named.read_bytes(), b"tip")
        self.assertEqual(other.read_bytes(), b"other")
        self.assertEqual(self.inspect()["named"]["tokens"], 5)

    def test_no_symlink(self):
        self.slot.unlink()
        self.slot.symlink_to(__file__)
        with self.assertRaises(ValueError):
            self.inspect()

    def test_cold_once(self):
        meter = SimpleNamespace(cache_scope=self.scope, folder=self.root)
        service = SimpleNamespace(engine=SimpleNamespace(proc=object(), session_file=Mock(return_value={"tokens": 33})))
        with patch.dict(os.environ, PCC_CHECKPOINT_DIRECTORY=str(self.root)):
            for _ in range(2):
                tip_cache.before(service, {}, "job", ValueError, RuntimeError, meter)
            service.engine.session_file.assert_called_once_with("restore", str(self.slot))
            self.assertEqual(meter.restored, 33)
            service.engine.proc = object()
            tip_cache.before(service, {}, "job", ValueError, RuntimeError, meter)
            self.assertEqual(service.engine.session_file.call_count, 2)


if __name__ == "__main__":
    main()
