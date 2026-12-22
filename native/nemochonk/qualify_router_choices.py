"""Compare selected experts and mix weights for two routing projections on synthetic inputs."""

import argparse
import json
from pathlib import Path

import torch

from nano_speed import reserve
from qualify_extra_weights import candidates
from weights import Release


@torch.inference_mode()
def main():
    import _nano_strata as ops

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(318)
    reserve()
    results = []
    with Release(args.root) as reader:
        names = [n for g, n in candidates(reader) if g == "router"]
        if len(names) != 28:
            raise ValueError("unexpected target router count")
        for name in names:
            w = reader.read(name).cuda()
            if w.dtype != torch.bfloat16:
                raise ValueError("expected BF16 router")
            dense = w.float()
            bias = reader.read(
                name.removesuffix("gate.weight") + "router_biases"
            ).cuda()
            for _ in range(64):
                x = torch.randn(4, w.shape[1], device="cuda", dtype=torch.bfloat16)
                a = ops.dense(x.float(), dense, False)
                b = ops.dense(x, w, True)
                aw, ai = ops.route(a, bias)
                bw, bi = ops.route(b, bias)
                same_order = (ai == bi).all(-1)
                same_set = (ai.sort(-1).values == bi.sort(-1).values).all(-1)
                same_mix = (aw.view(torch.int32) == bw.view(torch.int32)).all(-1)
                finite = torch.cat([a, b, aw, bw], dim=-1).isfinite().all(-1)
                results.append(
                    torch.stack(
                        [
                            ~same_set,
                            same_set & ~same_order,
                            same_order & ~same_mix,
                            same_order & same_mix,
                            ~finite,
                        ]
                    )
                )
    totals = torch.cat(results, dim=1).sum(-1).tolist()
    if totals[-1] or sum(totals[:4]) != len(names) * 256:
        raise ValueError("invalid routing comparison")
    summary = {
        "seed": 318,
        "matrices": len(names),
        "rows_per_matrix": 256,
        "rows_per_call": 4,
        "rows": sum(totals[:4]),
        "changed_set": totals[0],
        "reordered_only": totals[1],
        "same_order_changed_mix": totals[2],
        "identical_ids_and_mix": totals[3],
    }
    with args.out.open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(summary)


if __name__ == "__main__":
    main()
