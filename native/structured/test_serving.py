import socket
import struct
import sys
import unittest
from unittest.mock import patch

import numpy as np

from pcc_output import Alphabet, request_constraint, validate_result
from serve_output import qwen_cpu, qwen_gpu


class Bytes:
    @staticmethod
    def decode(ids):
        return bytes(ids).decode()


class ServingTests(unittest.TestCase):
    def setUp(self):
        self.grammar = request_constraint({"grammar": 'root ::= "AB"'})
        mock = patch.object(Alphabet, "qwen", return_value=Alphabet.bytes())
        mock.start()
        self.addCleanup(mock.stop)

    def test_output_gate(self):
        def result(text, finish="stop"):
            message = dict(role="assistant", content=text)
            return dict(choices=[dict(message=message, finish_reason=finish)])
        validate_result(self.grammar, result("AB"))
        for bad in [result("AB", "length"), result("A"), result(""), {}, None]:
            with self.assertRaises(ValueError):
                validate_result(self.grammar, bad)
        for params in [dict(tools=[{}]), dict(response_format=None), dict(stop="B"), dict(n=2)]:
            with self.assertRaises(ValueError):
                request_constraint(dict(params, grammar='root ::= "AB"'))

    def test_cpu(self):
        def scores(_):
            return np.zeros(257, dtype=np.float32)
        self.assertEqual(qwen_cpu(Bytes(), self.grammar, [1], 3, scores, scores), "AB")
        with self.assertRaises(ValueError):
            qwen_cpu(Bytes(), self.grammar, [1], 2, scores, scores)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux abstract sockets")
    def test_gpu_protocol(self):
        def engine(line):
            name = line.split("pcc_mask=")[1].split()[0]
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(2)
                sock.connect("\0pcc-mask-" + name)
                for token in [65, 66, 256]:
                    size, = struct.unpack("<I", sock.recv(4, socket.MSG_WAITALL))
                    bits = sock.recv(size, socket.MSG_WAITALL)
                    self.assertEqual(int.from_bytes(bits, "little"), 1 << token)
                    sock.sendall(struct.pack("<I", token))
                    self.assertEqual(sock.recv(1), b"Y")
                    yield token
        self.assertEqual(qwen_gpu(Bytes(), self.grammar, [1], 3, engine), "AB")
        with self.assertRaises(ValueError):
            qwen_gpu(Bytes(), self.grammar, [1], 3, lambda line: [65, 66, 256])


if __name__ == "__main__":
    unittest.main()
