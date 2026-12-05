"""Train a bounded PEFT output-head adapter from frozen official Qwen4 BF16 features."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load, save_file
from tools.pcc_native_training import publish_candidate_version, sha256
from tools.pcc_training_workspace import private_root, write

RANK = 8
HIDDEN = 2048
VOCAB = 248320
NAMES = tuple(f"base_model.model.lm_head.lora_{factor}.weight" for factor in ("A", "B"))
SHAPES = ((RANK, HIDDEN), (VOCAB, RANK))
PEFT = dict(
    peft_type="LORA",
    task_type="CAUSAL_LM",
    r=RANK,
    lora_alpha=RANK,
    target_modules=["lm_head"],
    bias="none",
    lora_dropout=0.0,
    inference_mode=True,
)
FILES = ("adapter_config.json", "adapter_model.safetensors", "optimizer.safetensors")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def verified_bytes(path, expected, error):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(error)
    return raw


def load_features(directory, *, manifest=None):
    if manifest is None:
        manifest = (directory / "features.json").read_bytes()
    data = json.loads(manifest)
    examples = data["examples"]
    base = data["model_weights_sha256"]
    model = Path(data["model"])
    if (
        data["schema"] != 1
        or data["execution"]["dtype"] != "torch.bfloat16"
        or hashlib.sha256(encoded(data["shard_sha256"])).hexdigest() != base
        or sha256(model / "tiktoken.model") != data["tokenizer_sha256"]
        or not 2 <= len(examples) <= 8
    ):
        raise ValueError("Invalid frozen BF16 feature provenance")
    config = json.loads(
        verified_bytes(
            model / "config.json",
            data["model_config_sha256"],
            "Invalid frozen BF16 feature provenance",
        )
    )
    if (
        "quantization_config" in config
        or config["text_config"]["hidden_size"] != HIDDEN
    ):
        raise ValueError("A frozen BF16 Qwen4 base is required")
    limit = 9 * 1024**2
    with (directory / "features.safetensors").open("rb") as file:
        payload = file.read(limit + 1)
    if (
        len(payload) > limit
        or hashlib.sha256(payload).hexdigest() != data["payload_sha256"]
    ):
        raise ValueError(
            "Frozen training features exceed their bound or failed verification"
        )
    tensors = load(payload)
    seen, train, holdout = set(), [], []
    for i, example in enumerate(examples):
        ids, target = tuple(example["tokens"]), example["target"]
        if (
            not 1 <= len(ids) <= 128
            or ids in seen
            or example["split"] not in ("train", "holdout")
            or any(type(v) is not int or not 0 <= v < VOCAB for v in (*ids, target))
        ):
            raise ValueError(
                "Invalid, duplicate or overlapping training and held-out examples"
            )
        seen.add(ids)
        hidden, logits = tensors.pop(f"hidden_{i}"), tensors.pop(f"logits_{i}")
        if (
            hidden.dtype != torch.bfloat16
            or hidden.shape != (HIDDEN,)
            or logits.dtype != torch.float32
            or logits.shape != (VOCAB,)
            or not torch.isfinite(hidden).all()
            or not torch.isfinite(logits).all()
        ):
            raise ValueError("Incomplete or nonfinite frozen head values")
        split = train if example["split"] == "train" else holdout
        split.append((hidden, logits, target))
    if tensors or not train or not holdout:
        raise ValueError("Expected only complete train and held-out head features")
    return (
        base,
        model.resolve(strict=True),
        hashlib.sha256(manifest).hexdigest(),
        train,
        holdout,
    )


def loss(factors, example):
    hidden, logits, target = example
    a, b = (f.to(torch.bfloat16) for f in factors)
    delta = F.linear(F.linear(hidden, a), b)
    adapted = (logits.to(torch.bfloat16) + delta).float()
    return F.cross_entropy(adapted[None], torch.tensor([target]))


@dataclass
class LoadedCandidate:
    version: dict
    checkpoint: dict
    directory: Path
    weights: dict[str, torch.Tensor]
    optimizer_bytes: bytes | None


def load_candidate(version, expected, *, weights_only=False):
    value = json.loads(
        verified_bytes(version, expected, "Candidate manifest digest mismatch")
    )
    root = Path(value["candidate_path"]).parent
    state = json.loads(
        verified_bytes(
            root / "checkpoint.json",
            value["receipt"]["checkpoint_sha256"],
            "Inconsistent candidate and training checkpoint",
        )
    )
    if (
        value["schema"] != 1
        or value["promoted"] is not False
        or value["mode"] != "lora"
        or value["receipt"]["engine"] != "pytorch"
        or set(state["files"]) != set(FILES)
        or state["files"]["adapter_model.safetensors"] != value["candidate_sha256"]
        or state["files"]["optimizer.safetensors"] != value["optimizer_state_sha256"]
        or state["base"] != value["base_sha256"]
    ):
        raise ValueError("Inconsistent candidate and training checkpoint")
    files = state["files"]

    def payload(name):
        return verified_bytes(
            root / name, files[name], "Training checkpoint payload digest mismatch"
        )

    if json.loads(payload("adapter_config.json")) != PEFT:
        raise ValueError("Unexpected adapter geometry or scale")
    weights = load(payload("adapter_model.safetensors"))
    if set(weights) != set(NAMES) or any(
        weights[name].dtype != torch.bfloat16
        or weights[name].shape != shape
        or not torch.isfinite(weights[name]).all()
        for name, shape in zip(NAMES, SHAPES)
    ):
        raise ValueError(
            "Adapter must contain exactly two finite BF16 output-head factors"
        )
    optimizer_bytes = None if weights_only else payload("optimizer.safetensors")
    return LoadedCandidate(value, state, root, weights, optimizer_bytes)


def read_candidate(version, expected, *, weights_only=False):
    loaded = load_candidate(version, expected, weights_only=weights_only)
    return loaded.version, loaded.checkpoint, loaded.directory


def initial_state(optimizer, factors, parent, request):
    if parent is None:
        return 0
    loaded = load_candidate(*parent)
    state = loaded.checkpoint
    if any(state[k] != request[k] for k in ("base", "features", "recipe")):
        raise ValueError(
            "Resume requires the same base, ordered data and training recipe"
        )
    step = state["completed_steps"]
    if type(step) is not int or not 1 <= step <= 16 or step != state["example_cursor"]:
        raise ValueError("Invalid completed AdamW step or data cursor")
    assert loaded.optimizer_bytes is not None
    saved = load(loaded.optimizer_bytes)
    adapter = loaded.weights
    for name, factor, shape in zip(NAMES, factors, SHAPES):
        master, avg, sq = (
            saved.pop(f"{name}.{k}") for k in ("master", "exp_avg", "exp_avg_sq")
        )
        if (
            any(
                t.dtype != torch.float32
                or t.shape != shape
                or not torch.isfinite(t).all()
                for t in (master, avg, sq)
            )
            or (sq < 0).any()
        ):
            raise ValueError("Malformed FP32 optimizer tensors")
        published = adapter.pop(name)
        if published.dtype != torch.bfloat16 or not torch.equal(
            master.bfloat16(), published
        ):
            raise ValueError("Master factors differ from the published BF16 adapter")
        with torch.no_grad():
            factor.copy_(master)
        optimizer.state[factor] = dict(
            step=torch.tensor(float(step)), exp_avg=avg, exp_avg_sq=sq
        )
    if saved or adapter:
        raise ValueError("Unexpected adapter or optimizer tensors")
    return step


def save_run(stage, request, factors, optimizer, completed, metrics):
    moments = {}
    for name, factor in zip(NAMES, factors):
        state = optimizer.state[factor]
        if state["step"].item() != completed:
            raise ValueError("AdamW step and example cursor disagree")
        for k, t in (
            ("master", factor.detach()),
            ("exp_avg", state["exp_avg"]),
            ("exp_avg_sq", state["exp_avg_sq"]),
        ):
            if not torch.isfinite(t).all():
                raise ValueError("Refusing a nonfinite optimizer checkpoint")
            moments[f"{name}.{k}"] = t
    save_file(moments, str(stage / "optimizer.safetensors"))
    save_file(
        {n: f.detach().bfloat16() for n, f in zip(NAMES, factors)},
        str(stage / "adapter_model.safetensors"),
    )
    write(stage / "adapter_config.json", PEFT)
    state = dict(
        schema=1,
        **request,
        completed_steps=completed,
        example_cursor=completed,
        metrics=metrics,
        files={name: sha256(stage / name) for name in FILES},
    )
    write(stage / "checkpoint.json", state)
    for name in (*FILES, "checkpoint.json"):
        with (stage / name).open("rb") as stream:
            os.fsync(stream.fileno())
    sync_dir(stage)
    return state


def sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def train(features, output, versions, *, steps, seed, learning_rate, parent=None):
    if (
        type(steps) is not int
        or not 1 <= steps <= 16
        or not 0 <= seed < 2**63
        or not math.isfinite(learning_rate)
        or not 0 < learning_rate <= 1
    ):
        raise ValueError(
            "Bounded updates and a positive finite learning rate are required"
        )
    torch.set_num_threads(1)
    base, model, dataset, training, holdout = load_features(features)
    workspace = private_root(output.parent)
    output = workspace / output.name
    versions = versions.resolve()
    if output.is_relative_to(model) or versions.is_relative_to(model):
        raise ValueError("Training artifacts must be outside the frozen base")
    versions.mkdir(mode=0o700, parents=True, exist_ok=True)
    private_root(versions)
    recipe = dict(
        engine="torch.optim.AdamW",
        torch=str(torch.__version__),
        seed=seed,
        lr=learning_rate,
        betas=[0.9, 0.999],
        eps=1e-8,
        weight_decay=0.0,
        rank=RANK,
        alpha=RANK,
        compute="bf16",
        optimizer_dtype="fp32",
        threads=1,
    )
    request = dict(
        base=base,
        features=dataset,
        recipe=recipe,
        updates=steps,
        parent_sha256=parent[1] if parent else None,
    )
    rng = torch.Generator().manual_seed(seed)
    factors = [
        torch.nn.Parameter(torch.randn(SHAPES[0], generator=rng) / math.sqrt(HIDDEN)),
        torch.nn.Parameter(torch.zeros(SHAPES[1])),
    ]
    optimizer = torch.optim.AdamW(
        factors,
        lr=learning_rate,
        betas=tuple(recipe["betas"]),
        eps=recipe["eps"],
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    start = initial_state(optimizer, factors, parent, request)
    if start + steps > 16:
        raise ValueError("The bounded training run can complete up to 16 updates")

    def losses(examples):
        with torch.no_grad():
            return [float(loss(factors, x)) for x in examples]

    metrics = dict(
        train_before=losses(training), holdout_before=losses(holdout), updates=[]
    )
    for cursor in range(start, start + steps):
        example = training[cursor % len(training)]
        optimizer.zero_grad(set_to_none=True)
        before = loss(factors, example)
        before.backward()
        if not torch.isfinite(before) or any(
            not torch.isfinite(f.grad).all() for f in factors
        ):
            raise ValueError("Nonfinite training loss or gradients")
        optimizer.step()
        metrics["updates"].append(
            dict(
                step=cursor + 1,
                example=cursor % len(training),
                before=float(before.detach()),
                after=losses([example])[0],
            )
        )
    metrics.update(train_after=losses(training), holdout_after=losses(holdout))
    with tempfile.TemporaryDirectory(prefix=".pcc-training-", dir=workspace) as job:
        stage = Path(job) / "completed"
        stage.mkdir(mode=0o700)
        state = save_run(stage, request, factors, optimizer, start + steps, metrics)
        fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if output.exists():
                if any(
                    sha256(stage / n) != sha256(output / n)
                    for n in (*FILES, "checkpoint.json")
                ):
                    raise FileExistsError("This output already contains another result")
            else:
                stage.rename(output)
            # A previous writer may have stopped between rename and fsync.
            os.fsync(fd)
        finally:
            os.close(fd)
    candidate = state["files"]["adapter_model.safetensors"]
    value = dict(
        schema=1,
        mode="lora",
        base_sha256=base,
        candidate_sha256=candidate,
        candidate_path=str(output / "adapter_model.safetensors"),
        promoted=False,
        optimizer_state_path=str(output / "optimizer.safetensors"),
        optimizer_state_sha256=state["files"]["optimizer.safetensors"],
        optimizer_completed_steps=start + steps,
        receipt=dict(
            engine="pytorch",
            source_precision="bf16",
            frozen_base_sha256=base,
            checkpoint_sha256=sha256(output / "checkpoint.json"),
        ),
    )
    try:
        publish_candidate_version(versions, value)
    except FileExistsError:
        version = versions / (candidate + ".json")
        previous, previous_state, _ = read_candidate(version, sha256(version))
        if previous["optimizer_state_sha256"] != value["optimizer_state_sha256"] or any(
            previous_state[k] != state[k]
            for k in ("base", "features", "recipe", "completed_steps")
        ):
            raise ValueError(
                "Candidate version already binds incompatible optimizer state"
            )
        # The published link can be visible before its directory is durable.
        sync_dir(versions)
    version = versions / (candidate + ".json")
    return dict(
        version=str(version),
        version_sha256=sha256(version),
        candidate_sha256=candidate,
        optimizer_sha256=value["optimizer_state_sha256"],
        completed_steps=start + steps,
        metrics=metrics,
        promoted=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "output", "versions"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    args = parser.parse_args()
    if bool(args.resume) != bool(args.resume_sha256):
        parser.error("Resume requires the candidate manifest and its expected SHA-256")
    result = train(
        args.features,
        args.output,
        args.versions,
        steps=args.steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        parent=(args.resume, args.resume_sha256) if args.resume else None,
    )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
