"""Replay one regular response and two real parser continuations without model traffic."""

import argparse
import json
import sys
import tempfile
import threading
from contextlib import closing
from pathlib import Path


def exercise(server, worker_meter, root, scripts, forced=False, budget=None):
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        tok = server.ByteTokenizer()
        engine = server.MockEngine(tok, scripts, max_context=8192)
        original = engine.generate
        prompt_lengths, engine_counts = [], []

        def generate(ids, max_new, sampling, cancel):
            meter = cancel._pcc_meter
            meter.resume("resident", 1 if not prompt_lengths else len(ids) - 1)
            meter.progress(len(ids))
            prompt_lengths.append(len(ids))
            engine_counts.append(0)
            for token in original(ids, max_new, sampling, cancel):
                if token is not None:
                    engine_counts[-1] += 1
                yield token

        engine.generate = generate
        service = server.Service(engine, tok, server.ChatTemplate(root / "serve/chat_template.jinja"))
        meter = worker_meter.PaidMeter(folder, b"fixture", "fixture", "job")
        meter.slot, meter.execution, meter.last_snapshot = "slot", "attempt", 0
        meter.max_output = 512
        with closing(worker_meter.paid_db(folder)) as db, db:
            db.execute(
                "INSERT INTO execution VALUES (?,?,?,?,?,?)", ("job", "attempt", "fixture", "active", "{}", 0)
            )
        cancel = threading.Event()
        cancel._pcc_meter = meter
        tools = (
            [dict(name="sample", description="Test fixture", parameters=dict(type="object", properties={}))]
            if forced
            else None
        )
        from serve.frontend import forced_call

        force = forced_call({"type": "function", "function": {"name": "sample"}}, tools) if forced else None
        sampling = {"reasoning_budget_tokens": budget} if budget else {}
        result = list(
            service.run([1, 2, 3, 4], bool(forced or budget), tools, 512, sampling, cancel, force=force)
        )
        done = [v for k, v in result if k == "done"][-1]
        with closing(worker_meter.paid_db(folder)) as db:
            state, raw = db.execute("SELECT state,receipt FROM execution WHERE job='job'").fetchone()
        receipt = json.loads(raw)
        assert state == "ready" and receipt["outcome"] == "stop" and done["finish"] == "stop"
        assert receipt["native_request"] and receipt["native_instance"]
        assert receipt["counters"] == dict(
            resident=1, host_ram=0, local_disk=0, evaluated=3, accepted=sum(engine_counts), unknown=0
        )
        if forced:
            assert any(k == "event" and v.kind == "tool_call" for k, v in result)
        if not (budget or forced):
            assert len(engine_counts) == 1 and receipt["single_leg"] and "append_only" not in receipt
            assert sum(engine_counts) == done["completion_tokens"]
            return receipt
        assert len(engine_counts) == 2 and not receipt["single_leg"]
        proof = receipt["append_only"]
        inserted = prompt_lengths[1] - prompt_lengths[0] - engine_counts[0]
        assert inserted > 0 and done["completion_tokens"] == sum(engine_counts) + inserted
        assert proof == dict(
            v=1,
            steps=[
                dict(
                    kind="tool_choice" if forced else "budget",
                    kept=engine_counts[0],
                    inserted=inserted,
                    dropped=0,
                )
            ],
            tail=engine_counts[1],
            reported=done["completion_tokens"],
        )
        return receipt


def run(root):
    sys.path.insert(0, str(root))
    from serve import server, worker_meter

    exercise(server, worker_meter, root, "hello")
    forced = exercise(
        server, worker_meter, root, ["note</think>\n\n", "</function>\n</tool_call>"], forced=True
    )
    wrap = exercise(server, worker_meter, root, ["wait for it", "finished"], budget=3)
    return forced, wrap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "terminal", type=Path, help="Terminal root with terminal-tip.patch and the candidate worker_meter.py"
    )
    for receipt in run(parser.parse_args().terminal.resolve()):
        proof = receipt["append_only"]
        print(
            proof["steps"][0]["kind"],
            "accepted",
            receipt["counters"]["accepted"],
            "reported",
            proof["reported"],
        )
