"""Exercise direct token publication and strict restart on a real native worker."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from context_time_travel.real import BranchingModel
from test_qwen4_recovery import frontier_digest, must_raise


class InterruptedCheckpoint(RuntimeError):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    if profile["execution"].get("durable_token_stream") is not True:
        parser.error("The profile must enable --durable-token-stream")
    args.output.mkdir(mode=0o700)
    store = args.output / "store"
    with closing(BranchingModel.load_backend(profile)) as backend:
        model = BranchingModel(store, backend, profile)
        prefix = (5, 123, 123, 248044)
        root = model.create(prefix)
        start = model.start_generation(root, {"allowed": [88, 123]}, "durable-stream")
        retained = model.store.fork("source", start)
        model.store.grant(root, "append-only", {"read", "append", "materialize"})
        guest = model.for_principal("append-only")
        work_before = backend.work_counters()["forward_tokens"]
        must_raise(lambda: next(guest.stream(start, 1)), PermissionError)
        assert backend.work_counters()["forward_tokens"] == work_before

        def interrupt(point):
            if point == "before_manifest_publish":
                raise InterruptedCheckpoint()

        model._checkpoint_fault = interrupt
        must_raise(lambda: next(model.stream(start, 1)), InterruptedCheckpoint)
        assert not list(model.checkpoint_directory.glob("*.json"))
        assert model.store.head("source") == retained
        assert model.history(start) == prefix
        assert backend.work_counters()["forward_tokens"] == work_before + 1

        model._checkpoint_fault = lambda point: None
        with closing(model.stream(start, 1)) as stream:
            snapshot, token = next(stream)
        assert model.history(snapshot) == (*prefix, token)
        checkpoint = model.validate_checkpoint(snapshot)
        assert checkpoint["consumed"] == len(prefix) + 1
        assert model.store.head("source") == retained
        reference = frontier_digest(model, snapshot)
        controller = model.controller(snapshot)
        assert backend.work_counters()["forward_tokens"] == work_before + 2

    with closing(BranchingModel.load_backend(profile)) as backend:
        reopened = BranchingModel(store, backend, profile)
        restored = reopened.restore_checkpoint(snapshot)
        assert restored["forward_tokens"] == 0
        assert frontier_digest(reopened, snapshot) == reference
        assert reopened.controller(snapshot) == controller
        assert backend.work_counters()["forward_tokens"] == 0

    print(json.dumps(dict(interruption_refused_publication=True,
        ungranted_request_forward_tokens=0, retry_new_forwards=1,
        strict_restart_forwards=0, cold_logits_exact=True, cold_controller_exact=True,
        frontier_sha256=reference, checkpoints=1)))


if __name__ == "__main__":
    main()
