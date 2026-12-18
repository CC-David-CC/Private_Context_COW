"""Pixtral encoder and immutable image inputs for the Nano preview."""

import hashlib
from bisect import bisect_left
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def patches(image):
    c, h, w = image.shape
    return (
        image.reshape(c, h // 14, 14, w // 14, 14)
        .permute(1, 3, 0, 2, 4)
        .reshape(-1, 588)
    )


def merge(x, h, w):
    # The merger projection expects four spatial samples per channel.
    return (
        x.reshape(h // 2, 2, w // 2, 2, -1)
        .permute(0, 2, 4, 1, 3)
        .reshape(h * w // 4, -1)
    )


def frequencies(h, w, device):
    freq = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, device="cpu").float() / 128))
    row = torch.outer(torch.arange(h, device="cpu"), freq[::2])
    col = torch.outer(torch.arange(w, device="cpu"), freq[1::2])
    phase = torch.cat(
        (row[:, None].expand(h, w, -1), col[None, :].expand(h, w, -1)), dim=-1
    )
    return torch.polar(torch.ones_like(phase), phase).reshape(-1, 1, 64).to(device)


def rotary(x, phase):
    pairs = torch.view_as_complex(x.float().reshape(-1, 16, 64, 2))
    return torch.view_as_real(pairs * phase).flatten(-2).to(x.dtype)


def norm(x, weight):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)).to(
        x.dtype
    ) * weight


class Encoder:
    def __init__(self, release):
        self.arena_bytes = release.arena_bytes
        self.w = {name: release.read(name) for name in release.files}
        if len(self.w) != 276 or any(
            x.dtype != torch.bfloat16 for x in self.w.values()
        ):
            raise ValueError("unexpected Nano vision weights")

    @torch.inference_mode()
    def __call__(self, pixels, trace=None):
        w = self.w
        conv = w["vision_encoder.patch_conv.weight"]
        h, width = pixels.shape[1] // 14, pixels.shape[2] // 14
        phase = frequencies(h, width, conv.device)
        x = F.linear(patches(pixels.to(conv)), conv.flatten(1))
        x = norm(x, w["vision_encoder.ln_pre.weight"])
        for i in range(30):
            p = f"vision_encoder.transformer.layers.{i}."
            a = norm(x, w[p + "attention_norm.weight"])
            qkv = torch.cat([w[p + "attention.w" + name + ".weight"] for name in "qkv"])
            q, k, v = F.linear(a, qkv).view(-1, 3, 16, 128).unbind(1)
            q, k = rotary(q, phase), rotary(k, phase)
            att = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                dropout_p=0.0,
                is_causal=False,
            )
            x = x + F.linear(
                att[0].transpose(0, 1).reshape(-1, 2048), w[p + "attention.wo.weight"]
            )
            a = norm(x, w[p + "ffn_norm.weight"])
            gate, up = F.linear(
                a, torch.cat([w[p + f"feed_forward.w{j}.weight"] for j in (1, 3)])
            ).chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, w[p + "feed_forward.w2.weight"])
            if trace is not None:
                trace(i, x)
        x = norm(x, w["pre_mm_projector_norm.weight"])
        x = F.linear(merge(x, h, width), w["patch_merger.merging_layer.weight"])
        x = F.linear(x, w["vision_language_adapter.w_in.weight"])
        return F.linear(
            F.gelu(x, approximate="tanh"), w["vision_language_adapter.w_out.weight"]
        )


def markers(h, w):
    row = [10] * (w // 28) + [12]
    return (row * (h // 28))[:-1] + [13]


def load_prompt(path, capacity):
    with np.load(path, allow_pickle=False) as data:
        names = [f"image_{i}" for i in range(len(data.files) - 1)]
        if not names or set(data.files) != {"tokens", *names}:
            raise ValueError("invalid Nano image bundle")
        tokens = data["tokens"]
        if (
            tokens.dtype != np.int32
            or tokens.ndim != 1
            or not 2 <= len(tokens) <= capacity
            or tokens[0] != 1
            or tokens[-1] != 4
            or tokens.min() < 0
            or tokens.max() >= 262144
        ):
            raise ValueError("invalid Nano image prompt")
        ids = tokens.tolist()
        images = []
        pos = 0
        positions = []
        for name in names:
            pixels = data[name]
            if (
                pixels.dtype != np.float32
                or pixels.ndim != 3
                or pixels.shape[0] != 3
                or any(n < 28 or n > 1540 or n % 28 for n in pixels.shape[1:])
                or not np.isfinite(pixels).all()
            ):
                raise ValueError("invalid processed image")
            start = ids.index(10, pos)
            expected = markers(*pixels.shape[1:])
            if ids[start : start + len(expected)] != expected or any(
                i in (12, 13) for i in ids[pos:start]
            ):
                raise ValueError("image grid does not match token sequence")
            positions.extend(start + i for i, v in enumerate(expected) if v == 10)
            pos = start + len(expected)
            images.append(torch.from_numpy(np.ascontiguousarray(pixels)))
        if any(i in (10, 12, 13) for i in ids[pos:]):
            raise ValueError("unbound image tokens")
        return tuple(ids), tuple(positions), images


class VisualPrefix:
    """One immutable set of ordered image features per execution profile."""

    def __init__(self, ids, positions, features, source):
        self.ids = tuple(ids)
        self.positions = tuple(positions)
        if (
            not positions
            or features.shape != (len(positions), 3072)
            or features.dtype != torch.bfloat16
            or not torch.isfinite(features).all()
        ):
            raise ValueError("invalid projected image features")
        self._features = features.detach().contiguous().clone()
        self._index = torch.tensor(positions, device=features.device, dtype=torch.long)
        h = hashlib.sha256(b"NanoPixtral-v1")
        h.update(Path(__file__).read_bytes())
        h.update(source)
        h.update(self._features.view(torch.uint8).cpu().numpy())
        self.identity = h.hexdigest()

    @classmethod
    @torch.inference_mode()
    def load(cls, root, bundle, capacity):
        from strata_release import StrataRelease

        ids, positions, images = load_prompt(bundle, capacity)
        digest = hashlib.sha256(np.array(ids, dtype="<i4").tobytes())
        with StrataRelease(root, part="vision") as release:
            encoder = Encoder(release)
            rows = []
            for image in images:
                digest.update(np.array(image.shape, dtype="<i4").tobytes())
                digest.update(image.numpy())
                rows.append(encoder(image))
        return cls(ids, positions, torch.cat(rows), digest.digest())

    def check(self, pos, ids):
        bound = self.ids[pos : min(pos + len(ids), self.positions[-1] + 2)]
        if tuple(ids[: len(bound)]) != bound:
            raise ValueError("input does not match the bound visual prompt")

    def splice(self, values, pos, count):
        lo = bisect_left(self.positions, pos)
        hi = bisect_left(self.positions, pos + count)
        if hi != lo:
            values.index_copy_(0, self._index[lo:hi] - pos, self._features[lo:hi])
        return values
