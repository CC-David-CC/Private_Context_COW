import io
import struct
import tempfile
import unittest
from pathlib import Path
from transfer import send, receive


def tiny(tokens):
    def word(n):
        return struct.pack("<Q", n)

    def vec(data):
        return word(len(data)) + data

    live = (
        word(tokens)
        + bytes(range(tokens * 4))
        + word(0)
        + vec(bytes([tokens]))
        + word(0) * 5
    )
    prefix = (
        b"STRSESS\x01"
        + struct.pack("<II", 1, 64)
        + bytes(48 + 21 * 8)
        + live
        + word(0)
        + word(15)
    )
    count = (tokens + 3) // 4
    parts = []
    for i in range(15):
        parts.append(
            struct.pack(
                "<7Q", 1, count * 4, 2, 256, 4, tokens // 4 + 1 if i < 14 else 0, 128
            )
        )
        for unit in [2048, 2048, 64, 64]:
            parts.append(vec(bytes([i]) * unit * count))
        parts.append(vec(bytes(512 * (tokens // 4 + 1)) if i < 14 else b""))
    return prefix + b"".join(parts) + bytes(32)


class Streaming(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name) / "base"
        self.child = self.base.with_name("child")
        self.dest = self.base.with_name("output")
        self.base.write_bytes(tiny(6))
        self.child.write_bytes(tiny(9))
        pipe = io.BytesIO()
        self.assertLess(send(self.base, self.child, pipe), self.child.stat().st_size)
        self.raw = pipe.getvalue()

    def test_roundtrip_and_no_clobber(self):
        receive(self.base, self.dest, io.BytesIO(self.raw))
        self.assertEqual(self.dest.read_bytes(), self.child.read_bytes())
        with self.assertRaises(FileExistsError):
            receive(self.base, self.dest, io.BytesIO(self.raw))

    def test_rejects_damage(self):
        for data in (self.raw[:-3], self.raw[:-1] + b"!"):
            with self.assertRaises(ValueError):
                receive(self.base, self.dest, io.BytesIO(data))
            self.assertFalse(self.dest.exists())

    def test_wrong_parent(self):
        self.base.write_bytes(tiny(5))
        with self.assertRaises(ValueError):
            receive(self.base, self.dest, io.BytesIO(self.raw))
        self.assertFalse(self.dest.exists())
