"""Single-sequence greedy three-token MTP. Sparse caches are append-only."""

import torch
import torch.nn.functional as F

from experts import mxfp8
from nano import Block, linear_rows
from weights import Release


class Draft:
    def __init__(self, model, root):
        self.target = model
        self.accelerator = None
        if model.strata:
            from strata_release import StrataRelease

            release = StrataRelease(root, part="draft")
        else:
            release = Release(root)
        with release as r:
            self.arena_bytes = getattr(r, "arena_bytes", 0)
            spec = r.config["mtp"]
            if (
                spec["n_layers"],
                spec["depth"],
                spec["norm_strategy"],
                spec["dsa"]["fp8_kv_cache"],
            ) != (1, 3, "megatron", False):
                raise ValueError("Unexpected draft configuration")
            self.block = Block(
                r, -1, "*", "E", tiled=model.tiled, graph=model.decoder is not None
            )
            self.norm, self.norm_e, self.norm_h = [
                r.read(f"mtp_norm{x}.weight").cuda() for x in ("", "_e", "_h")
            ]
            w = r.read("mtp_linear.weight").cuda().float().view(3072, 192, 32)
            s = r.read("mtp_linear.qscale_weight").cuda().unsqueeze(-1)
            q = (w / s).clamp(-448, 448).to(torch.float8_e4m3fn)
            self.proj = (q.float() * s).flatten(1).bfloat16()
        self.position = 0
        self.trace = None
        self.cache = {
            -1: (
                model.embed.new_empty(model.capacity, 512),
                model.embed.new_empty(model.capacity, 132, dtype=torch.uint8),
            )
        }
        # Save the recurrent and convolution state at each possible accepted boundary.
        self.slots = {
            b.layer: tuple(t.new_empty((4, *t.shape)) for t in model.cache[b.layer])
            for b in model.blocks
            if b.kind == "M"
        }

        if model.decoder is not None:
            from nano_graph import DecodeGraphs

            model.verifier = DecodeGraphs(model, self.slots)
            if model.math:
                from nano_speed import prepare_draft

                prepare_draft(model, self)

    def predict(self, ids, hidden, *, cache_only=False, constraint=None):
        if self.position + len(ids) > self.target.capacity or len(ids) != len(hidden):
            raise ValueError("MTP history misaligned")
        self.active = len(ids)
        if (self.accelerator is not None and not cache_only and constraint is None
                and self.active == 1 and self.target.visual is None and self.trace is None):
            return self.accelerator.step(self, ids[0], hidden)
        padding = max(0, 4 - self.active)
        tokens = torch.tensor(ids + [0] * padding, device=hidden.device)
        hidden = F.pad(hidden, (0, 0, 0, padding))
        rms = self.block.norm
        embedded = self.target.embed.index_select(0, tokens)
        if self.target.visual is not None:
            # Draft row i embeds token i+1 from the target sequence.
            self.target.visual.splice(embedded, self.position + 1, self.active)
        e = rms(embedded, self.norm_e)
        x = linear_rows(
            mxfp8(torch.cat((e, rms(hidden, self.norm_h)), -1)),
            self.proj,
            ops=self.block.ops,
        )
        b = self.block
        if cache_only:
            # Only the input to the single draft attention block contributes
            # to persistent state. No proposal is consumed for a known token.
            b.sparse(rms(x, b.w["attention_norm.weight"]), self, cache_only=True)
            self.position += len(ids)
            return
        shortcut = rms(x, b.w["shortcut_moe_pre_norm.weight"])
        attn = b.sparse(rms(x, b.w["attention_norm.weight"]), self)
        residual = x + attn
        ffn = b.ffn_output(rms(residual, b.w["ffn_norm.weight"]), shortcut, self)
        y = rms(residual + ffn.bfloat16(), self.norm)[self.active - 1 : self.active]
        self.position += len(ids)
        # Draft predictions historically use one physical row.
        scores = (
            b.ops.dense(y, self.target.out, True)
            if b.ops
            else torch.mm(y, self.target.out.T, out_dtype=torch.float32)
        )
        token = scores.argmax().item() if constraint is None else constraint.choose(scores)
        return token, y

    def verify(self, tokens):
        """Consume a known target token and only the matching draft prefix."""
        from continuation import verify_window

        keep, predictions, _ = verify_window(self.target, self.slots, tokens)
        return keep, predictions[keep - 1]


@torch.inference_mode()
def generate(model, ids, limit, draft=None):
    """Run from an empty state. Count output tokens, including EOS when emitted."""
    if not ids or limit < 1 or len(ids) + limit > model.capacity:
        raise ValueError("Request exceeds sequence capacity or is empty")
    model.reset()
    if draft is not None:
        if draft.target is not model:
            raise ValueError("Draft belongs to another model")
        draft.position = 0
    first = model.forward(ids)[-1].argmax().item()
    history = ids[1:]
    pending = first
    output = []
    accepted = []
    import time

    start = time.perf_counter()
    while True:
        if pending == 2 or len(output) + 1 == limit:
            output.append(pending)
            break
        if draft is None:
            output.append(pending)
            pending = model.forward([pending])[-1].argmax().item()
            continue
        # Rebuild draft inputs for previously accepted tokens with verified hidden
        # states. Advance speculative positions only until the target checks them.
        width = min(3, limit - len(output) - 2)
        trial = [pending]
        boundary = model.position
        if width:
            token, h = draft.predict(history + [pending], model.hidden)
            trial.append(token)
            for _ in range(width - 1):
                if token == 2:
                    break
                token, h = draft.predict([token], h)
                trial.append(token)
            draft.position = boundary
        keep, pending = draft.verify(trial)
        history = trial[1:keep]
        output.extend(trial[:keep])
        accepted.append((keep - 1, len(trial) - 1))
        if output[-1] == 2:
            break
    torch.cuda.synchronize()
    return output, time.perf_counter() - start, accepted
