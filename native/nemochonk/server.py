"""Local single-worker launcher for the existing PCC token API."""

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

repo = Path(__file__).resolve().parents[2]
# Resolve Nano's chat.py before the unrelated CLI at the repository root.
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(repo),
    str(repo / "experimental/branching_context/src"),
]
from context_time_travel.coordinator import ContextCoordinator
from context_time_travel.pools import PoolConfig
from serve.cow_adapter import CowAdapter
from serve.cow_http import make_server

from pcc_backend import open_model


def pool_config(long_pool):
    return (
        PoolConfig(ram_bytes=26 << 30, disk_bytes=14 << 30)
        if long_pool
        else PoolConfig(ram_bytes=512 << 20, disk_bytes=4 << 30)
    )


@contextmanager
def service(store, factory, port, key, *, long_pool=False):
    coordinator = ContextCoordinator(store, pool_config(long_pool), factory)
    try:
        coordinator.ready()
        with make_server(CowAdapter(coordinator), port=port, api_key=key) as http:
            http.daemon_threads = False
            yield http
    finally:
        coordinator.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("library", type=Path)
    p.add_argument("store", type=Path)
    p.add_argument(
        "--visual-prompt", type=Path, help="local image bundle bound to this store"
    )
    p.add_argument(
        "--visual-uploads",
        type=int,
        metavar="COUNT",
        help="serve up to COUNT stored visual prompts on one Strata worker",
    )
    p.add_argument(
        "--conversation",
        action="store_true",
        help="allow text and images on successive turns",
    )
    p.add_argument(
        "--effort",
        choices=("low", "high", "max"),
        help="initial reasoning effort for new conversations",
    )
    p.add_argument("--mtp", action="store_true")
    p.add_argument(
        "--long-pool",
        action="store_true",
        help="allow 26 GiB RAM and 14 GiB disk for long checkpoints",
    )
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--capacity", type=int, default=32768)
    args = p.parse_args()
    if args.effort and not args.conversation:
        p.error("--effort requires --conversation")
    if not 1 <= args.capacity <= 409600:
        p.error("capacity must be between 1 and 409600 tokens")
    key = os.environ.get("PCC_API_KEY")
    if not key:
        p.error("set PCC_API_KEY")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision("highest")

    source = None
    if args.visual_prompt:
        from chat import visual_request

        source, key = visual_request(args.visual_prompt, key)

    def worker(gpu):
        if source is not None:
            source.seek(0)
        torch.cuda.set_device(gpu)
        return open_model(
            args.root,
            args.library,
            args.store,
            draft=args.mtp,
            serving=True,
            capacity=args.capacity,
            visual_prompt=source,
        )

    if args.conversation:
        if (
            args.visual_prompt
            or args.visual_uploads is not None
            or str(args.library) not in ("strata", "strata-humming")
        ):
            p.error(
                "use --conversation with strata or strata-humming and no other image mode"
            )
        from conversation import conversations

        manager = conversations(args, pool_config(args.long_pool), key)
    elif args.visual_uploads is not None:
        if (
            args.visual_prompt
            or str(args.library) != "strata"
            or args.visual_uploads < 1
        ):
            p.error(
                "use --visual-uploads with a positive count, strata and no fixed prompt"
            )
        from visual_service import visual_service

        manager = visual_service(args, pool_config(args.long_pool), key)
    else:
        manager = service(args.store, worker, args.port, key, long_pool=args.long_pool)
    with manager as http:
        print("PCC ready", http.server_address, flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
