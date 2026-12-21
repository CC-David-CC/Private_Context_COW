"""Opt-in single-sequence Nano text path. No external model server."""

import ctypes as C
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from experts import activation, fused_mxfp8, mxfp8, routed
from nano_gdp import wide_read, wide_write, window
from nano_sparse import attend, unpack_index, write_index
from weights import Release


def grouped_norm(x, weight):
    return F.rms_norm(x.float(), (x.size(-1),), weight.float(), 1e-5).bfloat16()


def linear_rows(x, weight, *, logits=False, ops=None):
    # Use a fixed GEMM shape for both single-token and multi-token verification.
    # CUDA GEMV and GEMM otherwise accumulate in different orders.
    n = x.size(0)
    if n < 4:
        x = F.pad(x, (0, 0, 0, 4 - n))
    if ops is not None:
        return ops.dense(x, weight, logits)[:n]
    if logits:
        return torch.mm(x, weight.T, out_dtype=torch.float32)[:n]
    return F.linear(x, weight)[:n]


def rms(x, weight):
    z = x.float()
    return (
        z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * weight.float()
    ).bfloat16()


def pack_rows(x, floor=0.0):
    groups = x.float().unflatten(-1, (-1, 128))
    peak = groups.abs().amax(-1).clamp_min(floor)
    s = torch.exp2(torch.ceil(torch.log2(peak / 448)))
    codes = torch.where(s[..., None] > 0, groups / s[..., None], 0.0)
    data = codes.to(torch.float8_e4m3fn).flatten(-2).view(torch.uint8)
    return torch.cat((data, s.contiguous().view(torch.uint8)), -1)


def unpack_rows(rows, size):
    data = rows[:, :size].view(torch.float8_e4m3fn).float()
    scale = rows[:, size:].view(torch.float32)
    return (data.unflatten(1, (-1, 128)) * scale[..., None]).flatten(1)


def ranked_prefix(iq, coeff, keys, pos, count):
    """Keep stable tie order and bound the long-prefix sort workspace."""
    tile = (
        128
        if len(keys) <= 8192
        else 64
        if len(keys) <= 65536
        else 32
        if len(keys) <= 196608
        else 16
    )
    selected = []
    for start in range(0, count, tile):
        stop = min(count, start + tile)
        length = pos + stop
        scores = (iq[start:stop] @ keys[:length].T).relu_()
        rank = (scores * coeff[start:stop, :, None]).sum(1)
        # Each row can see its own key and all earlier keys. Stable sort
        # breaks equal scores by original position, including all-zero rows.
        rows = stop - start
        future = torch.ones((rows, rows), device=rank.device, dtype=torch.bool).triu_(1)
        rank[:, -rows:].masked_fill_(future, -torch.inf)
        selected.append(
            rank.argsort(dim=1, descending=True, stable=True)[:, :2048].int()
        )
    return torch.cat(selected)


class Block:
    def __init__(self, release, layer, kind, ffn, *, tiled=False, graph=False):
        self.ops = getattr(release, "ops", None)
        self.quantize = (
            self.ops.quantize if self.ops else fused_mxfp8 if graph else mxfp8
        )
        self.activate = self.ops.activate if self.ops else activation
        self.tiled = tiled
        self.norm = grouped_norm if tiled else rms
        self.layer, self.kind, self.ffn = layer, kind, ffn
        self.w = {}
        self.mx = set()
        self.packed = {}
        for i in [layer, layer + 1] if ffn == "-" else [layer]:
            prefix = "mtp_layers.0." if i == -1 else f"layers.{i}."
            for name in release.files:
                if not name.startswith(prefix) or ".experts." in name:
                    continue
                key = name[len(prefix) :]
                if key.endswith(".qscale_weight"):
                    continue
                if name in getattr(release, "companion", {}):
                    from reconstruction import materialize

                    self.w[key], packed = materialize(release.companion[name])
                    if packed is not None:
                        self.packed[key] = packed
                    self.mx.add(key)
                    continue
                value = release.read(name).cuda()
                scale_name = name.removesuffix(".weight") + ".qscale_weight"
                if scale_name in release.files:
                    scale = release.read(scale_name).cuda()
                    if scale.shape != (len(value), value.size(1) // 32):
                        raise ValueError(f"Invalid MXFP8 layout for {name}")
                    raw = value.float().unflatten(1, (-1, 32)) / scale.unsqueeze(-1)
                    codes = raw.clamp(-448, 448).to(torch.float8_e4m3fn)
                    # BF16 can represent each scaled release code exactly.
                    value = (codes.float() * scale.unsqueeze(-1)).flatten(1).bfloat16()
                    self.mx.add(key)
                self.w[key] = value
        self.indexed = None
        if ffn == "E":
            self.experts = release.experts(layer)
            self.w["gate.weight"] = self.w["gate.weight"].float()
        if kind == "M":
            self.conv = torch.cat(
                [self.w[f"attention.{q}_conv1d.weight"] for q in "qkv"]
            )
            self.qkvg = torch.cat(
                [
                    self.w.pop("attention.w" + q + ".weight")
                    for q in ("q", "k", "v", "o_gate")
                ]
            )
            self.db = torch.cat(
                [self.w.pop("attention.w_" + q + ".weight") for q in ("decay", "beta")]
            )
        self.raw = {k: v.float() for k, v in self.w.items() if k.endswith("_logit")}
        for key in list(self.w):
            if key.endswith("read_logit"):
                self.w[key] = self.w[key].float().sigmoid().bfloat16()
            elif key.endswith("write_logit"):
                self.w[key] = 2 * self.w[key].float().sigmoid()
            elif key.endswith("retention_logit"):
                self.w[key] = 1 - 0.1 * (-self.w[key].float()).sigmoid()

    def linear(self, x, name):
        key = name + ".weight"
        if key in self.packed and 1 <= x.size(0) <= 4:
            return self.packed[key](self.quantize(x))
        return linear_rows(
            self.quantize(x) if key in self.mx else x, self.w[key], ops=self.ops
        )

    def read(self, streams, name):
        if name == "shortcut":
            key, norm = "shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm.weight"
        else:
            key, norm = name + "_connection.reader.read_logit", name + "_norm.weight"
        if self.tiled:
            reader = self.ops.wide_read if self.ops else wide_read
            return reader(streams, self.raw[key], self.w[norm])
        mix = (streams.float() * self.w[key].float()[:, None]).sum(1).bfloat16()
        return rms(mix, self.w[norm])

    def write(self, streams, name, update):
        key = name + "_connection.writer."
        if self.tiled:
            writer = self.ops.wide_write if self.ops else wide_write
            return writer(
                streams,
                update,
                self.raw[key + "write_logit"],
                self.raw[key + "discount.retention_logit"],
            )
        retention = self.w[key + "discount.retention_logit"]
        write = self.w[key + "write_logit"]
        return torch.addcmul(
            streams.float() * retention[:, None],
            update.float()[:, None],
            write[:, None],
        ).bfloat16()

    def gdp(self, x, runtime):
        history, state = runtime.cache[self.layer]
        projection = getattr(self, "fast_qkvg", None)
        qkvg = projection(x) if projection else linear_rows(x, self.qkvg, ops=self.ops)
        mixed, gate = qkvg.split([16896, 1536], -1)
        decay, beta = linear_rows(x, self.db, ops=self.ops).split([24, 72], -1)
        g = -self.w["attention.decay.A_log"].float().exp() * F.softplus(
            decay.float() + self.w["attention.decay.dt_bias"]
        )
        b = beta.float().sigmoid()
        if self.tiled:
            saved = runtime.staging[self.layer] if runtime.staging is not None else None
            recurrent = self.ops.window if self.ops else window
            y = recurrent(
                mixed,
                self.conv,
                g.contiguous(),
                b.contiguous(),
                history,
                state,
                gate,
                self.w["attention.o_norm.weight"],
                runtime.active,
                saved,
            )
            return self.linear(y, "attention.wo")
        out = torch.zeros_like(gate)
        stream = torch.cuda.current_stream().cuda_stream
        for i in range(runtime.active):
            args = (
                mixed[i],
                self.conv,
                g[i],
                b[i],
                history,
                state,
                runtime.work,
                out[i],
            )
            err = runtime.step(*(a.data_ptr() for a in args), stream)
            if runtime.staging is not None:
                runtime.staging[self.layer][0][i].copy_(history)
                runtime.staging[self.layer][1][i].copy_(state)
            if err:
                raise RuntimeError(f"Nano GDP launch error {err}")
        z = (out.float() * F.silu(gate.float())).view(-1, 24, 64)
        y = rms(z, self.w["attention.o_norm.weight"].view(24, 64))
        return self.linear(y.flatten(1), "attention.wo")

    def sparse(self, x, runtime, *, cache_only=False):
        cache, index = runtime.cache[self.layer]
        count = runtime.active
        pos, end = runtime.position, runtime.position + count
        k, v = [self.linear(x, "attention.w" + s) for s in "kv"]
        kv = torch.cat((k, v), -1)
        if self.layer == -1:
            cache[pos:end] = kv[:count]
        elif self.ops:
            self.ops.write_kv(kv[:count], cache[pos:end])
        else:
            cache[pos:end] = pack_rows(kv)[:count]
        p = "attention.indexer."

        def norm(z, name):
            return F.layer_norm(
                z,
                (z.size(-1),),
                self.w[p + name + ".weight"],
                self.w[p + name + ".bias"],
                1e-6,
            )

        keys = self.linear(x, p + "wk")[:count]
        if self.tiled:
            save_index = self.ops.write_index if self.ops else write_index
            save_index(
                keys,
                self.w[p + "k_norm.weight"],
                self.w[p + "k_norm.bias"],
                index[pos:end],
            )
        else:
            index[pos:end] = pack_rows(norm(keys, "k_norm"), 1e-10)
        if cache_only:
            return
        q = self.linear(x, "attention.wq")
        batched = count > 4 and pos >= 2048 and self.tiled
        if end > 2048:
            raw = self.linear(norm(x, "q_input_norm"), p + "wq_b")
            coeff = self.linear(x, p + "weights_proj").float() * (512**-0.5)
            if self.ops:
                iq = self.ops.round_query(raw)
                ids = self.ops.rank_index(iq, coeff, index[:end], count, False)
            else:
                iq = unpack_rows(pack_rows(raw.reshape(-1, 128), 1e-10), 128).view(
                    -1, 4, 128
                )
                keys_fp32 = (
                    unpack_index(index[:end])
                    if self.tiled
                    else unpack_rows(index[:end], 128)
                )
                if batched:
                    ids = ranked_prefix(iq, coeff, keys_fp32, pos, count)
                else:
                    scores = (iq @ keys_fp32.T).relu()
                    rank = (scores * coeff[..., None]).sum(1)
                del keys_fp32
        width = min(2048, max(128, 1 << (end - 1).bit_length()))
        tables = getattr(self, "tables", None)
        if end <= 2048 and tables is not None:
            ids = tables[width][pos:end]
        elif end <= 2048:
            cols = torch.arange(width, device=q.device, dtype=torch.int32)
            lengths = pos + 1 + torch.arange(count, device=q.device)
            ids = torch.where(cols[None, :] < lengths[:, None], cols, -1)
        elif not batched and not self.ops:
            cols = torch.arange(width, device=q.device, dtype=torch.int32)
            selected = []
            for j in range(count):
                length = pos + j + 1
                if length <= 2048:
                    selected.append(torch.where(cols < length, cols, -1))
                else:
                    selected.append(
                        rank[j, :length]
                        .argsort(descending=True, stable=True)[:2048]
                        .int()
                    )
            ids = torch.stack(selected)
        attention = self.ops.attend if self.ops else attend
        result = attention(
            q[:count].view(count, 16, 256).contiguous(), cache[:end], ids
        )
        return self.linear(
            F.pad(result.flatten(1), (0, 0, 0, len(x) - count)), "attention.wo"
        )

    def __call__(self, streams, runtime):
        shortcut = self.read(streams, "shortcut") if self.ffn == "E" else None
        x = self.read(streams, "attention")
        y = self.gdp(x, runtime) if self.kind == "M" else self.sparse(x, runtime)
        return self.finish(streams, shortcut, y, runtime)

    def finish(self, streams, shortcut, y, runtime):
        streams = self.write(streams, "attention", y)
        if not self.ffn:
            return streams
        x = self.read(streams, "ffn")
        y = self.ffn_output(x, shortcut, runtime)
        return self.write(streams, "ffn", y)

    def ffn_output(self, x, shortcut, runtime):
        prefix = "shared_experts" if shortcut is not None else "ffn.ffn"
        y = self.linear(self.activate(self.linear(x, prefix + ".w1")), prefix + ".w2")
        if shortcut is not None:
            logits = self.linear(shortcut.float(), "gate")
            latent = self.linear(shortcut, "routed_expert_down_proj")
            # Preserve the dense projection schedule. Padded rows do not
            # participate in routing or have any persistent state.
            live = runtime.active if self.tiled else len(latent)
            if self.indexed is not None:
                mixed, ids, weights = self.indexed.routed(
                    latent[:live], logits[:live], self.w["router_biases"]
                )
            elif self.ops:
                mixed, ids, weights = self.ops.routed(
                    latent[:live],
                    logits[:live],
                    self.w["router_biases"],
                    *self.experts[0],
                    *self.experts[1],
                )
            else:
                mixed, ids, weights = routed(
                    latent[:live],
                    self.experts,
                    logits[:live],
                    self.w["router_biases"],
                    precise=self.tiled,
                    quantize=self.quantize,
                )
            if runtime.trace is not None:
                runtime.trace[self.layer] = (ids, weights)
            mixed = self.norm(mixed, self.w["routed_expert_norm.weight"])
            if live < len(y):
                mixed = F.pad(mixed, (0, 0, 0, len(y) - live))
            y = y.float() + self.linear(mixed, "routed_expert_up_proj").float()
        return y


class Nano:
    def __init__(self, root, library, capacity=32768, *, visual=None):
        if torch.cuda.get_device_capability() != (12, 0):
            raise ValueError("Nano requires SM120")
        from profile_nano import math_mode

        self.math = math_mode(library)
        self.fast_head = None
        self.short_graphs = {}
        self.verifiers = {}
        self.strata = str(library) in ("strata", "strata-humming")
        wide = self.strata or str(library) == "wide"
        limit = 1048576 if wide else 409600
        if type(capacity) is not int or not 1 <= capacity <= limit:
            raise ValueError(f"expected sequence capacity from 1 to {limit}")
        self.capacity = capacity
        self.visual = visual
        self.trace = None
        self.staging = None
        graph = wide or str(library) == "graph"
        self.prefill_width = 256 if wide else 4
        self.tiled = graph or str(library) == "triton"
        if not self.tiled:
            self.step = C.CDLL(str(Path(library).resolve())).nano_gdp_step
            self.step.argtypes = [C.c_void_p] * 9
            self.step.restype = C.c_int
        self.blocks = []
        self.cache = {}
        loader = Release
        if self.strata:
            from strata_release import StrataRelease

            loader = StrataRelease
        if "PCC_NANO_RECONSTRUCTION" in os.environ:
            if str(library) != "strata-humming":
                raise ValueError("Nano reconstruction requires strata-humming")
            from functools import partial

            loader = partial(StrataRelease, reconstruct=True)
        with loader(root) as r:
            self.ops = getattr(r, "ops", None)
            self.cache_accepted = bool(getattr(r, "companion", None))
            self.arena_bytes = getattr(r, "arena_bytes", 0)
            if capacity > r.config["max_position_embeddings"]:
                raise ValueError("sequence capacity exceeds the checkpoint limit")
            pattern = r.config["hybrid_layer_pattern"]
            if (
                pattern
                != "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
            ):
                raise ValueError("Unsupported hybrid layer pattern")
            self.embed = r.read("tok_embeddings.weight").cuda()
            self.out = r.read("output.weight").cuda()
            self.final = r.read("norm.weight").cuda()
            self.final_logit = r.read("wide_residual_readout.read_logit").cuda().float()
            self.factors = self.final_logit.sigmoid().bfloat16()
            for i, kind in enumerate(pattern):
                if kind not in "M*":
                    continue
                ffn = pattern[i + 1 : i + 2]
                self.blocks.append(
                    Block(
                        r,
                        i,
                        kind,
                        ffn if ffn in ("E", "-") else None,
                        tiled=self.tiled,
                        graph=graph,
                    )
                )
                if str(library) == "strata-humming" and ffn == "E":
                    from fast_experts import Indexed

                    block = self.blocks[-1]
                    block.indexed = Indexed(self.ops, block.experts)
                    # The arena now holds tiled weights. Do not expose the raw layout.
                    del block.experts
                if kind == "M":
                    self.cache[i] = (
                        self.embed.new_zeros(3, 16896),
                        self.embed.new_zeros(24, 64, 128, dtype=torch.float32),
                    )
                else:
                    self.cache[i] = tuple(
                        self.embed.new_empty(capacity, d, dtype=torch.uint8)
                        for d in (528, 132)
                    )
        if self.math:
            from nano_speed import prepare_model

            prepare_model(self)
        self.work = self.embed.new_empty(16896)
        self.position = 0
        self.verifier = None
        self.decoder = None
        if graph:
            from nano_graph import DecodeGraphs

            self.decoder = DecodeGraphs(self)

    @torch.inference_mode()
    def forward(self, ids, *, need_logits=True, frontier_only=False):
        if not ids or self.position + len(ids) > self.capacity:
            raise ValueError("Empty input or sequence capacity exceeded")
        if any(type(i) is not int or not 0 <= i < self.embed.size(0) for i in ids):
            raise ValueError("Invalid token ID")
        self.active = len(ids)
        if self.short_graphs and need_logits and self.visual is None and self.trace is None:
            end = self.position + self.active
            if end <= 2048:
                width = max(128, 1 << (end - 1).bit_length())
                graph = self.short_graphs.get((self.active, width))
                if graph is not None and self.staging is graph.slots:
                    return graph.step(self, ids)
        if (
            self.decoder is not None
            and (self.visual is None or self.position > self.visual.positions[-1])
            and self.active == 1
            and need_logits
            and self.staging is None
            and self.trace is None
        ):
            return self.decoder.step(self, ids)
        if (
            self.verifier is not None
            and (self.active == 4 or self.active in self.verifiers)
            and need_logits
            and self.staging is self.verifier.slots
            and self.trace is None
        ):
            return self.verifiers.get(self.active, self.verifier).step(self, ids)
        # Keep the row-wise arithmetic schedule identical across verify windows.
        # Only consumed rows may touch history, recurrent state or sparse caches.
        tokens = torch.tensor(
            ids + [0] * max(0, 4 - len(ids)), device=self.embed.device
        )
        embedded = self.embed.index_select(0, tokens)
        if self.visual is not None:
            self.visual.splice(embedded, self.position, self.active)
        streams = embedded[:, None].expand(-1, 3, -1)
        for block in self.blocks:
            streams = block(streams, self)
        hidden = self.readout(streams)
        # A forced prefix needs just the last four-row projection, including
        # the original zero padding if the final group is incomplete.
        rows = hidden
        if frontier_only and self.active > 4:
            rows = hidden[4 * ((self.active - 1) // 4) :]
        logits = None
        if need_logits:
            logits = (self.fast_head(rows) if self.fast_head is not None else
                      linear_rows(rows, self.out, logits=True, ops=self.ops))
        self.hidden = hidden[: self.active]
        self.position += len(ids)
        return logits[: self.active] if need_logits else None

    def readout(self, streams):
        if self.tiled:
            reader = self.ops.wide_read if self.ops else wide_read
            return reader(streams, self.final_logit, self.final)
        mix = (streams.float() * self.factors.float()[:, None]).sum(1).bfloat16()
        return rms(mix, self.final)

    def reset(self):
        self.position = 0
        self.staging = None
        self.hidden = None
        for block in self.blocks:
            if block.kind == "M":
                for tensor in self.cache[block.layer]:
                    tensor.zero_()
