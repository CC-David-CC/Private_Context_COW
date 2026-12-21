"""Decode and verification CUDA Graphs between the eight position-dependent sparse layers."""

import torch


class DecodeGraphs:
    @torch.inference_mode()
    def __init__(self, model, slots=None, *, width=4):
        # Capture once on a fresh workspace. Restore must copy into the same
        # cache tensors rather than replacing their device pointers.
        if model.position or model.trace is not None or model.staging is not None:
            raise ValueError("capture requires a fresh Nano workspace")
        self.slots = slots
        if width not in (2, 3, 4):
            raise ValueError("invalid proposal window")
        self.width = 1 if slots is None else width
        self.token = torch.zeros(4, device=model.embed.device, dtype=torch.long)
        self.sections = [[]]
        self.sparse = []
        for block in model.blocks:
            if block.kind == "M":
                self.sections[-1].append(block)
            else:
                self.sparse.append(block)
                self.sections.append([])
        self.buffers = [model.embed.new_zeros(4, 3072) for _ in self.sparse]
        self.graphs = []
        self.outputs = []
        stream = torch.cuda.Stream(device=model.embed.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            model.active = self.width
            model.staging = slots
            for i in range(len(self.sections)):
                for _ in range(3):
                    self._part(model, i)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = self._part(model, i)
                self.graphs.append(graph)
                self.outputs.append(out)
                graph.replay()
            model.reset()
        torch.cuda.current_stream().wait_stream(stream)

    def _part(self, model, i):
        from nano import linear_rows

        if i == 0:
            h = model.embed.index_select(0, self.token)[:, None].expand(-1, 3, -1)
        else:
            block = self.sparse[i - 1]
            prior, shortcut, _ = self.outputs[i - 1]
            h = block.finish(prior, shortcut, self.buffers[i - 1], model)
        for block in self.sections[i]:
            h = block(h, model)
        if i < len(self.sparse):
            block = self.sparse[i]
            return h, block.read(h, "shortcut"), block.read(h, "attention")
        hidden = model.readout(h)
        if model.fast_head is not None:
            return hidden[: self.width], model.fast_head(hidden)[: self.width]
        return hidden[: self.width], linear_rows(
            hidden, model.out, logits=True, ops=model.ops
        )[: self.width]

    def step(self, model, ids):
        if len(ids) != self.width or model.staging is not self.slots:
            raise ValueError("incorrect graph window or rollback buffers")
        for j, token in enumerate(ids):
            self.token[j].fill_(token)
        for i, block in enumerate(self.sparse):
            self.graphs[i].replay()
            # Only this operation depends on absolute position and valid length.
            self.buffers[i].copy_(block.sparse(self.outputs[i][2], model))
        self.graphs[-1].replay()
        hidden, logits = self.outputs[-1]
        # Graph outputs are scratch and will be overwritten on the next replay.
        model.hidden = hidden.clone()
        model.position += self.width
        return logits.clone()
