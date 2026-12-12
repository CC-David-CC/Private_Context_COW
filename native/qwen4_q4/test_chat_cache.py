"""Verify concurrent inventory, CPU loading and conditional clear on one host."""
import fcntl
import os
from pathlib import Path
import tempfile
import unittest

from native.qwen4_q4.chat_cache import inspect, remember


class CacheLockTest(unittest.TestCase):
    def test_readers_share_but_clear_and_eviction_need_exclusive_access(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            scope = "a" * 64
            path = folder / (scope + ".slot")
            path.write_bytes(b"fixture")
            remember(folder, scope, "automatic", scope, 14)
            fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH)
                info = inspect(folder, folder, scope, "")["automatic"]
                self.assertEqual(info["tokens"], 14)
                with self.assertRaises(BlockingIOError):
                    inspect(folder, folder, scope, info["version"])
                self.assertTrue(path.exists())
                fcntl.flock(fd, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    inspect(folder, folder, scope, "")
            finally:
                os.close(fd)
            self.assertEqual(inspect(folder, folder, scope, info["version"])["removed"], 7)
            self.assertFalse(path.exists())
