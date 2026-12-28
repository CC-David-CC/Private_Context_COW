import dataclasses
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import ranges
from side_prefix import PrefixPool, Scope, describe, digest
from test_transfer import tiny


class SidePrefix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "parent"
        self.child = self.root / "child"
        self.delta = self.root / "extension"
        # Identical token history with realistic token IDs.
        for p, n in [(self.base, 6), (self.child, 9)]:
            p.write_bytes(
                tiny(n).replace(
                    bytes(range(4 * n)), struct.pack("<%dI" % n, *range(n)), 1
                )
            )
            p.chmod(0o600)
        ranges.save(self.base, self.child, self.delta)
        self.delta.chmod(0o600)
        self.scope = Scope.for_request(
            owner="a",
            turn="one",
            profile="cuda",
            destination="receiver",
            permissions="read-only",
            parent_sha=digest(self.base),
            mode="shared",
            suffix=[6, 7, 8],
        )
        self.secret = os.urandom(32)
        self.verify = Mock()
        self.pool = PrefixPool(
            self.root / "pool",
            self.secret,
            self.verify,
            budget=self.child.stat().st_size,
            floor=0,
        )
        self.offer = describe(
            self.base, self.child, self.delta, self.scope, self.secret
        )

    def deliver(self, scope=None, offer=None, max_cc=1, cancelled=lambda: False):
        return self.pool.install(
            self.base,
            self.delta,
            scope or self.scope,
            offer or self.offer,
            max_cc=max_cc,
            cancelled=cancelled,
        )

    def test_bind_identity_and_rate(self):
        for k in (
            "owner",
            "profile",
            "turn",
            "destination",
            "permissions",
            "parent_sha",
            "mode",
            "suffix_sha",
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.deliver(scope=dataclasses.replace(self.scope, **{k: "other"}))
        with self.assertRaises(ValueError):
            self.deliver(offer=dict(self.offer, wire=2))
        with self.assertRaises(ValueError):
            self.deliver(max_cc=0)
        self.verify.assert_not_called()

    def test_single_receipt_pin_eviction_and_clear(self):
        self.assertEqual(self.deliver()["transfer_cc"], 1)
        self.assertEqual(self.deliver()["transfer_cc"], 0)
        self.verify.assert_called_once()
        with self.pool.pin(self.base, self.scope, self.offer) as path:
            self.assertEqual(path.read_bytes(), self.child.read_bytes())
        other = dataclasses.replace(self.scope, mode="individual")
        new = describe(self.base, self.child, self.delta, other, self.secret)
        self.deliver(scope=other, offer=new)
        self.assertFalse(path.exists())
        self.pool.clear()
        self.assertFalse(self.pool.candidate(other).exists())

    def test_cancelled_corrupt_or_mismatched(self):
        with self.assertRaises(ValueError):
            self.deliver(cancelled=Mock(side_effect=[False, False, True]))
        self.assertFalse(self.pool.candidate(self.scope).exists())
        with self.assertRaises(ValueError):
            describe(
                self.base,
                self.child,
                self.delta,
                dataclasses.replace(self.scope, suffix_sha="wrong"),
                self.secret,
            )
        for file in (self.base, self.delta):
            original = file.read_bytes()
            file.write_bytes(original[:-1] + b"x")
            with self.assertRaises(ValueError):
                self.deliver()
            file.write_bytes(original)
        self.verify.side_effect = ValueError("Native checksum")
        with self.assertRaises(ValueError):
            self.deliver()
        self.assertFalse(self.pool.candidate(self.scope).exists())
