"""Compare selected rows with the pinned Mistral sparse MQA Triton fallback."""

import argparse
import hashlib
import importlib.util
import tempfile
from pathlib import Path

import torch

from nano import pack_rows
from nano_sparse import attend


def official(folder, work):
    path = folder / "sparse_mqa_triton.py"
    source = path.read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "be480627a7927882ecd835fcc35dce887139dd99ddee4c7099666adc8dc5155b"
    ):
        raise ValueError("Expected the inspected Mistral 16916ca8 sparse MQA kernel")
    # Retain the original kernel bodies. Supply only the dependencies
    # that would otherwise initialize the full vLLM process.
    text = source.decode()
    begin = text.index("from vllm.models.")
    end = text.index("_HEAD_DIM =")
    text = (
        text[:begin]
        + """import triton
import triton.language as tl
import math
FP8_ROW_BYTES = 528
LOG2E = math.log2(math.e)
LOGE2 = math.log(2)
def num_compute_units(index):
    return torch.cuda.get_device_properties(index).multi_processor_count

"""
        + text[end:]
    )
    copy = work / path.name
    copy.write_text(text)
    spec = importlib.util.spec_from_file_location("reference_mqa", copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def sweep(reference, attend=attend):
    torch.manual_seed(543)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    rows = rand(409600, 512)
    for packed in (False, True):
        op = (
            reference.triton_sparse_mqa_fp8_fwd
            if packed
            else reference.triton_sparse_mqa_fwd
        )
        cache = pack_rows(rows) if packed else rows
        # A stale cache suffix cannot influence a restored prefix. Exercise
        # masked rows, an empty query, and rows straddling a split boundary.
        query = rand(4, 16, 256)
        mask = torch.full((4, 256), -1, device="cuda", dtype=torch.int32)
        mask[1, 0] = 0
        mask[2, 127:129] = torch.tensor([10, 22], device="cuda")
        mask[3, 0] = 127
        mask[3, 1] = 128
        visible = cache[:128].clone()
        expected = op(
            query,
            visible[:, None],
            torch.nn.functional.pad(mask, (0, 1792), value=-1)[:, None],
            1 / 16,
        )[0]
        actual = attend(query, visible, mask)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.count_nonzero(actual[0]).item() == 0
        cases = 0
        for length in (
            1,
            2,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            257,
            512,
            513,
            1024,
            1025,
            2047,
            2048,
            4096,
            32768,
            65536,
            131072,
            262144,
            400000,
            409600,
        ):
            for count in (1, 4):
                q = rand(count, 16, 256)
                width = min(2048, max(128, 1 << (length - 1).bit_length()))
                ids = torch.full((count, 2048), -1, dtype=torch.int32, device="cuda")
                for i in range(count):
                    k = max(1, length - i)
                    ids[i, : min(k, 2048)] = torch.randperm(k, device="cuda")[:2048]
                expected = op(q, cache[:, None], ids[:, None], 1 / 16)[0]
                selected = ids[:, :width].contiguous()
                actual = attend(q, cache, selected)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    actual, attend(q, cache, selected), rtol=0, atol=0
                )
                cases += 1
        print("FP8" if packed else "BF16", cases, "exact comparisons and repeats")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, help="Directory containing Mistral's sparse_mqa_triton.py"
    )
    p.add_argument("--profile", choices=("wide", "strata"), default="wide")
    args = p.parse_args()
    if args.profile == "strata":
        import _nano_strata

        attention = _nano_strata.attend
    else:
        attention = attend
    with tempfile.TemporaryDirectory() as tmp:
        sweep(official(args.source, Path(tmp)), attention)
