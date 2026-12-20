"""Single-use Linux socket between the Python matcher and local Strata GEN."""
import os
import secrets
import socket
import struct
import threading


class Peer:
    def __init__(self, cursor):
        self.cursor = cursor
        self.name = secrets.token_hex(16)
        self.error = None
        self.connected = False
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.bind('\0pcc-mask-' + self.name)
        self.sock.listen(1)
        self.sock.settimeout(.2)
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        try:
            while not self.closed.is_set():
                try:
                    connection, _ = self.sock.accept()
                except socket.timeout:
                    continue
                with connection:
                    _,uid,_ = struct.unpack('3i',connection.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
                    if uid != os.geteuid():
                        continue
                    self.connected = True
                    connection.settimeout(300)
                    while not self.closed.is_set():
                        bits = self.cursor.mask()
                        connection.sendall(struct.pack('<I',len(bits))+bits)
                        data = bytearray()
                        while len(data)<4:
                            part = connection.recv(4-len(data))
                            if not part:
                                return
                            data.extend(part)
                        self.cursor.consume(struct.unpack('<I',data)[0])
                        connection.sendall(b'Y')
                        if self.cursor.done:
                            return
                return
        except Exception as exc:
            if not self.closed.is_set():
                self.error = exc

    def close(self):
        self.closed.set()
        self.sock.close()
        self.thread.join(timeout=1)

    def check(self):
        if self.error is not None or not self.connected or not self.cursor.history:
            raise ValueError("Native constraint was not applied") from self.error
