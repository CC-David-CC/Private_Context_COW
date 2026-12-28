"""Check which part of a saved conversation may be pinned when a side question has to replay."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/qwen4_q4"))
from tip_cache import pin_replayed_tip


class SavedTipPrefix(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.env = patch.dict(os.environ, {"PCC_CHECKPOINT_DIRECTORY": self.directory.name})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.key = "f" * 64
        self.use = "pcc-tip-v1.use." + self.key
        self.marker = "QCodex saved tip v1 85d77068-73cf-443f-876c-c270d92815cb\nKeep these records."
        self.messages = [
            {"role": "user", "content": "Source records"},
            {"role": "assistant", "content": "Acknowledged"},
            {"role": "user", "content": self.marker},
            {"role": "assistant", "content": "Ready"},
            {"role": "user", "content": "Which entry changed?"},
        ]

    def test_pin_stops_with_parent(self):
        request = {"prompt_cache_key": self.use}
        pin_replayed_tip(request, self.messages)
        self.assertEqual(request["strata_prefix"], {"messages": 3})

    def test_existing_slot_and_explicit_prefix(self):
        request = {"prompt_cache_key": self.use, "strata_prefix": {"tokens": 12}}
        pin_replayed_tip(request, self.messages)
        self.assertEqual(request["strata_prefix"], {"tokens": 12})
        (Path(self.directory.name) / (self.key + ".slot")).touch()
        request = {"prompt_cache_key": self.use}
        pin_replayed_tip(request, self.messages)
        self.assertNotIn("strata_prefix", request)

    def test_unavailable_disk_can_still_pin_in_memory(self):
        directory = Path(self.directory.name) / "unavailable"
        directory.mkdir(mode=0)
        try:
            with patch.dict(os.environ, {"PCC_CHECKPOINT_DIRECTORY": str(directory)}):
                request = {"prompt_cache_key": self.use}
                pin_replayed_tip(request, self.messages)
                self.assertEqual(request["strata_prefix"], {"messages": 3})
        finally:
            directory.chmod(0o700)

    def test_native_persistent_spill_can_evict_the_saved_parent(self):
        with patch.dict(os.environ, {"PCC_CHECKPOINT_DIRECTORY": "", "PCC_TIP_NATIVE_SPILL": "1"}):
            request = {"prompt_cache_key": self.use}
            pin_replayed_tip(request, self.messages)
            self.assertNotIn("strata_prefix", request)

    def test_only_trusted_uses_with_a_saved_parent(self):
        for key in (None, "custom", self.use.replace(".use.", ".save."), self.use + "a"):
            with self.subTest(key=key):
                request = {"prompt_cache_key": key}
                pin_replayed_tip(request, self.messages)
                self.assertNotIn("strata_prefix", request)
        for msgs in (self.messages[:2], [{"role": "assistant", "content": self.marker}, self.messages[-1]],
                     [self.messages[0], self.messages[2]]):
            with self.subTest(messages=msgs):
                request = {"prompt_cache_key": self.use}
                pin_replayed_tip(request, msgs)
                self.assertNotIn("strata_prefix", request)


if __name__ == "__main__":
    unittest.main()
