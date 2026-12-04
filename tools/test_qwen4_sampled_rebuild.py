"""Qualify explicit reconstruction and continuation of a plain sampled Qwen4 branch."""

import argparse
from contextlib import closing
import copy
import json
from pathlib import Path

from context_time_travel.real import BranchingModel
from context_time_travel.store import IntegrityError
from qwen4_tokenizer import Qwen4Tokenizer
from test_qwen4_recovery import frontier_digest, must_raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    args.output.mkdir(mode=0o700)
    store = args.output / "store"
    tokenizer = Qwen4Tokenizer(profile["model_path"])
    source = [5, *tokenizer.encode("Write a long tutorial about how a freight rail network works.\n")]
    sampling = dict(temperature=0.72, min_p=0.05, top_k=16, top_p=1.0)
    with closing(BranchingModel.load_backend(profile)) as backend:
        model = BranchingModel(store, backend, profile)
        root = model.create(source)
        generated = model.run_sampled_request(root, (), 8, sampling=sampling, stream="sampled-rebuild")
        snapshot = generated["snapshot"]
        history = model.history(snapshot)
        controller = model.controller(snapshot)
        assert controller["schema"] == 3 and controller["next_draw"] >= 8
        assert len(history) == len(source) + 8
        expected_frontier = frontier_digest(model, snapshot)
        retained = model.store.fork("retained", snapshot)
        expected = model.run_sampled_request(snapshot, (), 6, sampling=None, stream="ignored", resume=True)
        target = expected["snapshot"]
        expected_target_frontier = frontier_digest(model, target)
        assert len(expected["tokens"]) == 6

        malformed = copy.deepcopy(controller)
        malformed["seen"][str(source[0])] += 1
        bad = model.store.append(snapshot, (), malformed)
        model.evict_all()

    with closing(BranchingModel.load_backend(profile)) as backend:
        model = BranchingModel(store, backend, profile)
        assert model.store.head("retained") == retained
        must_raise(lambda: model.restore_checkpoint(snapshot), IntegrityError)
        must_raise(lambda: model.rebuild_materialization(bad), IntegrityError)
        assert backend.work_counters()["forward_tokens"] == 0
        rebuild = model.rebuild_materialization(snapshot)
        assert rebuild["forward_tokens"] == len(history)
        assert model.history(snapshot) == history
        assert model.controller(snapshot) == controller
        assert frontier_digest(model, snapshot) == expected_frontier
        model.checkpoint(snapshot)
        actual = model.run_sampled_request(snapshot, (), 6, sampling=None, stream="ignored", resume=True)
        assert actual["snapshot"] == target and actual["tokens"] == expected["tokens"]
        assert frontier_digest(model, target) == expected_target_frontier
        assert backend.work_counters()["forward_tokens"] == len(history) + 6
        assert model.store.head("retained") == retained

    with closing(BranchingModel.load_backend(profile)) as backend:
        model = BranchingModel(store, backend, profile)
        restored = model.restore_checkpoint(snapshot)
        assert restored["forward_tokens"] == 0
        assert model.controller(snapshot) == controller
        assert frontier_digest(model, snapshot) == expected_frontier

    print(json.dumps(dict(rebuilt_prefix_forwards=len(history), restored_prefix_forwards=0,
        retained_draw_cursor=controller["next_draw"], resumed_tokens=6,
        strict_missing_refused=True, inconsistent_controller_refused=True,
        exact_frontiers=True, controller_retained=True)))


if __name__ == "__main__":
    main()
