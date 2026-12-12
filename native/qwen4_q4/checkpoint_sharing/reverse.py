"""Write CPU state using the original two-pass producer identity and draft weights."""

import ctypes as ct
import hashlib
import os
from pathlib import Path
import numpy as np
from decode import norm, rope, sigmoid, silu
from snapshot import GGUF, lib, load


class Draft(GGUF):
    def __init__(self):
        directory = Path(os.environ["PCC_DRAFT"])
        for name, digest in [
            (
                "dense.txt",
                "0783d54a4d1627f8e01e880b65478b6c354c9f4ebb361757ed5e4436f7164197",
            ),
            (
                "dense.bin",
                "fa66b5de96f09ff0bddf25d37d61f9a8318dee7636433536440d6076d0ef6694",
            ),
        ]:
            with (directory / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError("Unexpected draft")
        self.mem = np.memmap(directory / "dense.bin", mode="r", dtype="u1")
        self.start = 0
        self.weights = {}
        for line in (directory / "dense.txt").read_text().splitlines():
            key, typ, r, c, offset, _ = line.split()
            self.weights[key.removesuffix(".weight")] = (
                [int(c), int(r)],
                {"q8_0": 8, "bf16": 30, "f32": 0}[typ],
                int(offset),
            )

    def project(self, model, next_token):
        e = norm(model.w.row("token_embd", next_token)) * self.vec(
            "pre_fc_norm_embedding"
        )
        h = norm(model.hidden.ravel()) * self.vec("pre_fc_norm_hidden")
        z = np.stack([self.mv("fc_hidden", v) for v in h.reshape(4, 2048)]) + self.mv(
            "fc_embedding", e
        )
        prefix = "attn_hyper_connection."
        x = (norm(z) * self.vec(prefix + "hc_norm").reshape(4, 2048)).ravel()
        gates = self.mv(
            prefix + "input_mix_weight_up",
            silu(self.mv(prefix + "input_mix_weight_down", x) * 0.25),
        )
        mixed = (x * sigmoid(gates)).reshape(4, 2048).mean(axis=0)
        k = self.mv("self_attn.k_proj", mixed).reshape(2, 256)
        v = self.mv("self_attn.v_proj", mixed).reshape(2, 256)
        return rope(norm(k) * self.vec("self_attn.k_norm"), model.n - 1), v


def publish(model, draft_rows, path):
    start = load()
    try:
        end = model.n
        if path.exists() or not 0 < end - start == len(draft_rows) <= 1024:
            raise ValueError("Invalid output or suffix")
        values = np.array(
            [(k[start:end], v[start:end]) for k, v, _ in model.kv]
            + [tuple(zip(*draft_rows))],
            dtype="f",
        )
        if values.shape != (15, 2, end - start, 2, 256):
            raise ValueError(values.shape)
        blocks = values.reshape(-1, 64)
        scale = (np.max(abs(blocks), axis=1, keepdims=True) / 127).astype("e")
        quant = (
            np.rint(blocks / np.where(scale == 0, 1, scale).astype("f"))
            .clip(-127, 127)
            .astype("i1")
        )
        pools = np.array(
            [pool[start // 4 : end // 4] for _, _, pool in model.kv], dtype="f"
        )
        data = [
            np.array(model.ids, "i"),
            model.states,
            model.history,
            model.tails,
            quant,
            scale,
            pools,
        ]
        for a in [*data, values]:
            if not a.flags.c_contiguous or not np.isfinite(a).all():
                raise ValueError("Invalid data")
        lib.extend_state.argtypes = [ct.c_char_p, ct.c_int] + [ct.c_void_p] * 7
        code = lib.extend_state(os.fsencode(path), end, *(a.ctypes.data for a in data))
        if code:
            raise ValueError(code)
    finally:
        lib.free_state()
