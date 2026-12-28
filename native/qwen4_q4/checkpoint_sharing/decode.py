"""Diagnostic one-token CPU continuation for a bounded Qwen4 PCC Loop profile."""

from snapshot import M, array, adapter, GGUF, lib, load
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -80, 80)))


def silu(x):
    return x * sigmoid(x)


def norm(x):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)


def rope(x, pos):
    y = x.copy()
    theta = (pos * 1e7 ** (-np.arange(32) / 32)).astype("f")
    c, s = np.cos(theta), np.sin(theta)
    a, b = x[..., :32], x[..., 32:64]
    y[..., :32] = a * c - b * s
    y[..., 32:64] = a * s + b * c
    return y


def softmax(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


class AttentionPages:
    """Keep the frozen prefix quantized, expanding only rows selected by the indexer."""

    def __init__(self, layer, part, n, cells):
        self.n = n
        self.q = array(layer, part, "i1").reshape(cells // 4, 2, 4, 4, 64)
        self.scale = array(layer, part + 2, "e").reshape(cells // 4, 2, 4, 4, 1)
        self.tail = np.empty((1024, 2, 256), "f")

    def __len__(self):
        return self.n + len(self.tail)

    def __setitem__(self, pos, value):
        if not self.n <= pos < len(self):
            raise IndexError(pos)
        self.tail[pos - self.n] = value

    def __getitem__(self, rows):
        if isinstance(rows, slice):
            start, stop, step = rows.indices(len(self))
            if start >= self.n and step == 1:
                return self.tail[start - self.n : stop - self.n]
            rows = np.arange(start, stop, step)
        frozen = rows < self.n
        page, cell = np.divmod(rows[frozen], 4)
        out = np.empty((len(rows), 2, 256), "f")
        if page.size:
            out[frozen] = (
                self.q[page, :, cell] * self.scale[page, :, cell].astype("f")
            ).reshape(-1, 2, 256)
        out[~frozen] = self.tail[rows[~frozen] - self.n]
        return out


class Decoder:
    def __init__(self):
        self.w = GGUF(M / "model/trunk40.gguf")
        self.ple = GGUF(M / "engram/BF16.gguf")
        self.a = adapter()
        self.n = load()
        self.ids = array(-1, 0, "i").tolist()
        self.states = array(-1, 1).reshape(42, -1)
        self.history = array(-1, 2).reshape(8192, 9)
        self.tails = array(-1, 3).reshape(14, 3, 128)
        self.kv = []
        for i in range(14):
            fmt, cells, heads, dim, page, nblocks, idx = array(i, -1, "<i8")
            if (fmt, heads, dim, page, idx) != (
                1,
                2,
                256,
                4,
                128,
            ) or not self.n <= cells < self.n + 4:
                raise ValueError("Unexpected KV layout")
            if nblocks != self.n // 4 + 1:
                raise ValueError("Bad indexer rows")
            buffers = [AttentionPages(i, j, self.n, cells) for j in range(2)]
            pooled = np.empty(((self.n + 1024) // 4, 128), "f")
            pooled[:nblocks] = array(i, 4).reshape(-1, 128)
            self.kv.append((*buffers, pooled))
        lib.free_state()
        self.closed = 248069 in self.ids

    def ple_step(self, h, tok):
        cfg = self.w.config
        history = [tok, *self.ids[-2:][::-1]]
        m = cfg["qwen4exp.ple.layer_multipliers"]
        codes = [a * b for a, b in zip(history, m)]
        mixed = codes[0] ^ codes[1]
        rows = []
        for i, (base, vocab) in enumerate(
            zip(cfg["qwen4exp.ple.head_offsets"], cfg["qwen4exp.ple.head_vocab_sizes"])
        ):
            if i == 8:
                mixed ^= codes[2]
            rows.append(self.ple.row("per_layer_token_embd", base + mixed % vocab))
        values = np.concatenate(rows)

        def normalized(x, k):
            return norm(x.reshape(4, 2048)) * self.w.vec("blk.1.ple_norm_" + k).reshape(
                4, 2048
            )

        key = normalized(self.w.mv("blk.1.ple_key", values), "key")
        score = (key * normalized(h, "query")).sum(axis=1, keepdims=True) / np.float32(
            2048**0.5
        )
        gated = sigmoid(
            np.sign(score) * np.sqrt(np.maximum(abs(score), 1e-6))
        ) * self.w.mv("blk.1.ple_value", values)
        new = normalized(gated, "conv").ravel()
        taps = np.column_stack((self.history[:, ::3], new))
        output = silu(
            (taps * self.w.vec("blk.1.ple_conv1d").reshape(-1, 4)).sum(axis=1)
        )
        self.history[:, :-1] = self.history[:, 1:]
        self.history[:, -1] = new
        return h + gated + output.reshape(4, 2048)

    def hc(self, h, key):
        x = norm(h).ravel() * self.w.vec(key + "norm")
        gate = self.w.mv(key + "up", silu(self.w.mv(key + "down", x) * 0.25))
        value = (x * sigmoid(gate)).reshape(4, -1).mean(axis=0)
        if key == "output_hc_":
            return value
        inject = 2 * sigmoid(self.w.mv(key + "inject", x) * 0.25)
        return value, inject[:, None]

    def gdn(self, slot, k, x):
        mem = self.states[slot]
        state = mem[:524288].reshape(128, 32, 128)
        hist = mem[524288:].reshape(8192, 3)
        raw = self.w.mv(k + "attn_qkv", x)
        taps = self.w.vec(k + "ssm_conv1d").reshape(8192, 4)
        conv = silu((hist * taps[:, :3]).sum(axis=1) + raw * taps[:, 3])
        hist[:, :-1] = hist[:, 1:]
        hist[:, -1] = raw
        qk = conv[:4096].reshape(2, 16, 128)
        q, kvec = np.tile(
            qk / np.sqrt((qk * qk).sum(axis=2, keepdims=True) + 1e-6), (1, 2, 1)
        )
        v = conv[4096:].reshape(32, 128)
        gate = self.w.mv(k + "ssm_alpha", x) + self.w.vec(k + "ssm_dt.bias")
        decay = np.exp(self.w.vec(k + "ssm_a") * np.logaddexp(0, gate))
        beta = sigmoid(self.w.mv(k + "ssm_beta", x))
        state *= decay[None, :, None]
        delta = (v - np.einsum("ihj,hi->hj", state, kvec)) * beta[:, None]
        state += kvec.T[:, :, None] * delta[None, :, :]
        z = np.einsum("ihj,hi->hj", state, q) * np.float32(128**-0.5)
        y = (norm(z) * self.w.vec(k + "ssm_norm")).ravel() * sigmoid(
            self.w.mv(k + "attn_gate", x)
        )
        return self.w.mv(k + "ssm_out", y)

    def qsa(self, slot, k, x):
        pos = self.n
        keys, values, pool = self.kv[slot]
        qgate = self.w.mv(k + "attn_q", x).reshape(16, 512)
        query = rope(norm(qgate[:, :256]) * self.w.vec(k + "attn_q_norm"), pos)
        keys[pos] = rope(
            norm(self.w.mv(k + "attn_k", x).reshape(2, 256))
            * self.w.vec(k + "attn_k_norm"),
            pos,
        )
        values[pos] = self.w.mv(k + "attn_v", x).reshape(2, 256)
        ik = self.w.mv(k + "indexer.k_proj", x).astype("e").astype("f")
        if pos % 4 == 3:
            mean = (self.tails[slot].sum(axis=0) + ik) * 0.25
            pool[pos // 4] = rope(
                norm(mean) * self.w.vec(k + "indexer.k_norm"), pos - 3
            )
        else:
            self.tails[slot, pos % 4] = ik
        blocks = (pos + 1) // 4
        if blocks > 512:
            iq = rope(
                norm(self.w.mv(k + "indexer.q_proj", x).reshape(4, 128))
                * self.w.vec(k + "indexer.q_norm"),
                pos,
            )
            scores = np.maximum(iq @ pool[:blocks].T, 0).sum(axis=0)
            chosen = np.argpartition(scores, -512)[-512:]
            cells = np.concatenate(
                (
                    (4 * chosen[:, None] + np.arange(4)).ravel(),
                    np.arange(4 * blocks, pos + 1),
                )
            )
        else:
            cells = slice(0, pos + 1)
        a = keys[cells].transpose(1, 2, 0)
        b = values[cells].transpose(1, 0, 2)
        p = softmax((query.reshape(2, 8, 256) @ a) * (1 / 16))
        y = (p @ b).reshape(16, 256) * sigmoid(qgate[:, 256:])
        return self.w.mv(k + "attn_output", y)

    def moe(self, k, x):
        scores = self.w.mv(k + "ffn_gate_inp", x)
        ids = np.argpartition(scores, -8)[-8:]

        def expert(s, idx):
            gate = silu(self.w.mv(k + "ffn_gate_" + s, x, idx))
            up = self.w.mv(k + "ffn_up_" + s, x, idx)
            return self.w.mv(k + "ffn_down_" + s, gate * up, idx)

        result = sigmoid(self.w.mv(k + "ffn_gate_inp_shexp", x)) * expert("shexp", None)
        for i, f in zip(ids, softmax(scores[ids])):
            result += f * expert("exps", i)
        return result

    def step(self, tok):
        if self.n >= len(self.kv[0][0]):
            raise ValueError("Suffix too long")
        self.closed |= tok == 248069
        h = np.tile(self.w.row("token_embd", tok), (4, 1))
        for j in range(56):
            il = j if j < 28 else j - 16
            k = f"blk.{il}."
            if il == 1:
                h = self.ple_step(h, tok)
            if j == 12:
                anchor = h.copy()
            if j == 28:
                prev, h = h, anchor
            repeat = 28 <= j < 44
            if repeat:
                key = f"mixers.{il}."
                u = norm((prev - h).ravel()) * (1 + self.a[key + "norm.weight"].ravel())
                delta = self.a[key + "mix_b.weight"] @ silu(
                    self.a[key + "mix_a.weight"] @ u
                )
                h += (sigmoid(self.a[key + "gate.weight"].ravel()) * delta).reshape(
                    4, 2048
                )
            for layer in ["attn", "ffn"]:
                x, inject = self.hc(h, k + "hc_" + layer + "_")
                if layer == "ffn":
                    out = self.moe(k, x)
                elif il % 4 == 3:
                    out = self.qsa(il // 4 + (7 if repeat else 0), k, x)
                else:
                    out = self.gdn(il - il // 4 + (21 if repeat else 0), k, x)
                if j >= 28:
                    key = (
                        ("core_lora.pass_1." if repeat else "coda_lora.universal.")
                        + str(il)
                        + "."
                        + ("attn" if layer == "attn" else "mlp")
                    )
                    coeff = 0.25 * (
                        self.a["meta.cd_omega"][il - 28]
                        if not repeat and self.closed
                        else 1
                    )
                    out += coeff * (
                        self.a[key + "_b.weight"] @ (self.a[key + "_a.weight"] @ x)
                    )
                h += inject * out
        self.hidden = h
        self.ids.append(tok)
        self.n += 1
        scores = self.w.mv("output", self.hc(h, "output_hc_"))
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite logits")
        return int(scores.argmax())
