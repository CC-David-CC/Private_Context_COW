"""Opt-in SM120 text optimizations. Graphs belong to one exclusive model workspace."""

import torch
import torch.nn.functional as F


def causal_tables(device):
    result = {}
    for width in (128, 256, 512, 1024, 2048):
        col = torch.arange(width, dtype=torch.int32, device=device)
        result[width] = torch.where(col[None, :] <= col[:, None], col, -1)
    return result


def reserve():
    free, _ = torch.cuda.mem_get_info()
    if free < 8 * 2**30:
        raise MemoryError("Nano acceleration needs 8 GiB of free headroom")


@torch.inference_mode()
def prepare_model(model):
    reserve()
    model.tables = causal_tables(model.embed.device)
    for block in model.blocks:
        block.tables = model.tables
        for projection in block.packed.values():
            projection.tile()
    if model.math in ("fast95", "fast90"):
        from nano_head import RowInt8

        model.fast_head = RowInt8(model.out, logits=True)
        if model.math == "fast90":
            for block in model.blocks:
                if block.kind == "M":
                    block.fast_qkvg = RowInt8(block.qkvg, logits=False)
    reserve()


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = fn()
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, output


class DraftGraphs:
    """Leave position-dependent attention outside these captures."""

    def __init__(self, draft):
        from mtp import linear_rows, mxfp8

        draft.active = 1
        block = draft.block
        rms = block.norm
        self.tokens = torch.zeros(4, device=draft.target.embed.device, dtype=torch.long)
        self.hidden = draft.target.embed.new_zeros(4, 3072)
        self.attention = torch.zeros_like(self.hidden)

        def front():
            embedded = draft.target.embed.index_select(0, self.tokens)
            e = rms(embedded, draft.norm_e)
            h = rms(self.hidden, draft.norm_h)
            x = linear_rows(mxfp8(torch.cat((e, h), -1)), draft.proj, ops=block.ops)
            return (
                x,
                rms(x, block.w["shortcut_moe_pre_norm.weight"]),
                rms(x, block.w["attention_norm.weight"]),
            )

        self.pre, self.parts = capture(front)

        def back():
            x, shortcut, _ = self.parts
            residual = x + self.attention
            normed = rms(residual, block.w["ffn_norm.weight"])
            ffn = block.ffn_output(normed, shortcut, draft)
            y = rms(residual + ffn.bfloat16(), draft.norm)[:1]
            head = draft.target.fast_head
            scores = head(y) if head else block.ops.dense(y, draft.target.out, True)
            return y, scores.argmax()

        self.post, self.output = capture(back)

    def step(self, draft, token, hidden):
        self.tokens[0].fill_(token)
        self.hidden[:1].copy_(hidden)
        self.pre.replay()
        self.attention.copy_(draft.block.sparse(self.parts[2], draft))
        self.post.replay()
        draft.position += 1
        y, token_id = self.output
        return token_id.item(), y.clone()


def short_attention(block, x, runtime, positions, ids):
    """Same kernels as Block.sparse, with graph-safe writes into live rows only."""
    count = runtime.active
    cache, index = runtime.cache[block.layer]
    k, v = [block.linear(x, "attention.w" + s) for s in "kv"]
    kv = torch.cat((k, v), -1)[:count]
    packed = torch.empty_like(cache[:count])
    block.ops.write_kv(kv, packed)
    cache.index_copy_(0, positions, packed)
    p = "attention.indexer."
    keys = block.linear(x, p + "wk")[:count]
    packed_keys = torch.empty_like(index[:count])
    block.ops.write_index(
        keys, block.w[p + "k_norm.weight"], block.w[p + "k_norm.bias"], packed_keys
    )
    index.index_copy_(0, positions, packed_keys)
    q = block.linear(x, "attention.wq")[:count].view(count, 16, 256).contiguous()
    # IDs are a causal row of the table. No uncommitted or future row is selected.
    y = block.ops.attend(q, cache, ids)
    return block.linear(F.pad(y.flatten(1), (0, 0, 0, len(x) - count)), "attention.wo")


class Window:
    """One full target pass at a fixed batch shape and attention width."""

    def __init__(self, model, slots, count, width):
        from nano import linear_rows

        self.slots = slots
        self.tokens = torch.zeros(4, device=model.embed.device, dtype=torch.long)
        self.start = torch.zeros((), device=model.embed.device, dtype=torch.long)
        model.active = count
        model.staging = slots

        def run():
            rows = self.start + torch.arange(count, device=self.tokens.device)
            ids = model.tables[width].index_select(0, rows)
            h = model.embed.index_select(0, self.tokens)[:, None].expand(-1, 3, -1)
            for b in model.blocks:
                if b.kind == "M":
                    h = b(h, model)
                else:
                    y = short_attention(b, b.read(h, "attention"), model, rows, ids)
                    h = b.finish(h, b.read(h, "shortcut"), y, model)
            hidden = model.readout(h)
            logits = (
                model.fast_head(hidden)
                if model.fast_head
                else linear_rows(hidden, model.out, logits=True, ops=model.ops)
            )
            return hidden[:count], logits[:count]

        try:
            self.graph, self.output = capture(run)
        finally:
            model.reset()

    def step(self, model, ids):
        self.start.fill_(model.position)
        for i, token in enumerate(ids):
            self.tokens[i].fill_(token)
        self.graph.replay()
        model.hidden = self.output[0].clone()
        model.position += len(ids)
        return self.output[1].clone()


@torch.inference_mode()
def prepare_draft(model, draft):
    from nano_graph import DecodeGraphs

    draft.block.tables = model.tables
    model.verifiers = {n: DecodeGraphs(model, draft.slots, width=n) for n in (2, 3)}
    draft.accelerator = DraftGraphs(draft)
    # Capture all recurrent-state copies in one submission per accepted
    # boundary. Slot addresses are fixed for the lifetime of this draft.
    def restore(keep):
        for layer, saved in draft.slots.items():
            for dest, src in zip(model.cache[layer], saved, strict=True):
                dest.copy_(src[keep - 1])

    model.rollbacks = {
        keep: capture(lambda k=keep: restore(k))[0] for keep in (1, 2, 3)
    }
    model.reset()
    model.short_graphs.clear()
    for count in range(1, 5):
        for width in model.tables:
            if model.capacity >= count:
                reserve()
                slots = None if count == 1 else draft.slots
                model.short_graphs[count, width] = Window(model, slots, count, width)
    reserve()
