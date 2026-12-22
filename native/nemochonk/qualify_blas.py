"""Isolated CUDA regression. Run in a new process with the SM120 extension."""

import torch

from strata_release import WorkspaceOps


@torch.inference_mode()
def main():
    import _nano_strata as native

    torch.manual_seed(71)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    graphs = []
    for _ in range(2):
        ops = WorkspaceOps(native)
        for n, k, logits in (
            (96, 3072, False),
            (3072, 4096, False),
            (8192, 3072, True),
        ):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                x = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
                expected = native.dense(x, w, logits)
                for _ in range(3):
                    ops.dense(x, w, logits)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    actual = ops.dense(x, w, logits)
                graphs.append((ops, graph, x, w, logits, actual, expected))
    torch.cuda.synchronize()
    # Displace ordinary BLAS temporaries, including those from warm-up. Never
    # clear workspaces on a live host process or between concurrent requests.
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    for i in range(3):
        if clear:
            clear()
        torch.cuda.empty_cache()
        for owner, graph, x, w, logits, actual, expected in graphs:
            if i:
                x.neg_()
                expected.copy_(native.dense(x, w, logits))
            actual.fill_(float("nan"))
            graph.replay()
            if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
                raise AssertionError("captured projection changed after cache release")
        torch.cuda.synchronize()
    print("PASS six graphs, two owners, three workspace releases")


if __name__ == "__main__":
    main()
