"""Full-data point distillation with exact row alignment and resumable updates."""

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume


def identity(config, cache_manifest):
    value = {
        "config": config,
        "cache": cache_manifest["array_hashes"],
        "trainer_sha256": sha256_file(__file__),
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def target_arrays(arrays, targets):
    if (
        targets.shape != arrays["y"].shape
        or targets.dtype != np.float32
        or not np.isfinite(targets).all()
    ):
        raise ValueError("finite FP32 Nx3 fixed teacher predictions required")
    if not bool(arrays["mask"].all()):
        raise ValueError("three complete assays required")
    # Retain exact DNA and row order; only the loss targets are replaced.
    return dict(arrays, y=targets)


def distill_loss(prediction, batch):
    target = batch["y_raw"].detach().float()
    if (
        prediction.shape != target.shape
        or target.ndim != 2
        or target.shape[1] != 3
        or not bool(batch["y_mask"].bool().all())
    ):
        raise ValueError("complete matching Nx3 point predictions required")
    if not torch.isfinite(target).all():
        raise ValueError("nonfinite teacher target")
    return (prediction.float() - target).square().mean()


def gradient_evidence(model):
    branches = {}
    for prefix in ["construct.stem.", "expanded.primary.encoder.stem."]:
        params = [p for name, p in model.named_parameters() if name.startswith(prefix)]
        if not params or not all(p.requires_grad for p in params):
            raise ValueError("both convolution stems must be trainable")
        norm = sum(float(p.grad.detach().float().norm()) for p in params if p.grad is not None)
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError("no finite nonzero stem gradient: " + prefix)
        branches[prefix] = norm
    return branches


def profile_step(source, batch, size, lr, precision):
    model = copy.deepcopy(source).requires_grad_(True).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    gradients = None
    for step in range(7):
        torch.cuda.synchronize()
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            loss = distill_loss(forward_batch(model, batch), batch)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite full-encoder profile loss")
        loss.backward()
        if step == 0:
            gradients = gradient_evidence(model)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 2:
            elapsed.append(time.monotonic() - tick)
    seconds = float(np.mean(elapsed))
    return dict(
        status="PASS",
        batch_size=size,
        mean_update_seconds=seconds,
        examples_per_second=size / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
        gradient_evidence=gradients,
    )


def admission(train_cases, inference_cases, config, rows, remaining):
    limit = config["memory_cap_gib"] * 1024**3
    train = [c for c in train_cases if c["status"] == "PASS" and c["peak_bytes"] <= limit]
    infer = [c for c in inference_cases if c["status"] == "PASS" and c["peak_bytes"] <= limit]
    if not train or not infer:
        return dict(
            status="NOT_ADMITTED",
            reason="no memory-safe full recipe",
            train_cases=train_cases,
            inference_cases=inference_cases,
        )
    t = max(train, key=lambda c: c["examples_per_second"])
    p = max(infer, key=lambda c: c["examples_per_second"])
    steps = (math.ceil(rows / t["batch_size"]) + 1) * config["epochs"]
    teacher_seconds = math.ceil(rows / p["batch_size"]) * p["mean_batch_seconds"]
    train_seconds = steps * t["mean_update_seconds"]
    required = (teacher_seconds + train_seconds) * 1.35 + 120
    return dict(
        status="PASS" if required < remaining else "NOT_ADMITTED",
        training_batch_size=t["batch_size"],
        inference_batch_size=p["batch_size"],
        steps_upper_bound=steps,
        full_train_rows=rows,
        epochs=config["epochs"],
        horizon_cut=False,
        required_seconds=required,
        remaining_seconds=remaining,
        train_cases=train_cases,
        inference_cases=inference_cases,
    )


@torch.no_grad()
def cache_targets(model, arrays, scaler, device, batch_size, root, key, deadline):
    root = Path(root)
    target = root / "train_teacher.npy"
    meta_path = root / "teacher_cache.json"
    partial = root / "train_teacher.partial.npy"
    cursor_path = root / "teacher_cursor.json"
    if target.exists():
        meta = json.loads(meta_path.read_text())
        if meta["identity"] != key or sha256_file(target) != meta["sha256"]:
            raise ValueError("fixed teacher cache identity/hash changed")
        result = np.load(target, mmap_mode="r", allow_pickle=False)
        target_arrays(arrays, result)
        return result
    n = len(arrays["y"])
    start = 0
    if cursor_path.exists():
        cursor = json.loads(cursor_path.read_text())
        if cursor["identity"] != key:
            raise ValueError("partial target identity changed")
        start = cursor["rows"]
        if not 0 <= start <= n:
            raise ValueError("invalid target resume offset")
        values = np.lib.format.open_memmap(partial, mode="r+")
        if values.shape != (n, 3) or values.dtype != np.float32:
            raise ValueError("partial target shape/dtype changed")
    else:
        values = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(n, 3))
        values.flush()
        atomic_json(cursor_path, dict(identity=key, rows=0, total_rows=n))
    position = start
    subset = {name: value[start:] for name, value in arrays.items()}
    for batch in make_loader(subset, scaler, batch_size=batch_size):
        if time.monotonic() >= deadline - 120:
            values.flush()
            atomic_json(cursor_path, dict(identity=key, rows=position, total_rows=n))
            raise TimeoutError("fixed stage budget reached while materializing teacher targets")
        inputs = move_batch({k: batch[k] for k in ["x", "pad_mask", "full_length_batch"]}, device)
        mu = forward_batch(model, inputs).float().cpu().numpy()
        if mu.shape != (len(batch["x"]), 3) or not np.isfinite(mu).all():
            raise ValueError("invalid fixed teacher predictions")
        values[position : position + len(mu)] = mu
        position += len(mu)
        values.flush()
        atomic_json(cursor_path, dict(identity=key, rows=position, total_rows=n))
        atomic_json(
            root / "progress.json", dict(phase="teacher_targets", rows=position, total_rows=n)
        )
    if position != n:
        raise ValueError("incomplete full-training teacher cache")
    del values
    # Metadata is durable before rename; a crash cannot produce an unverified cache.
    atomic_json(
        meta_path,
        dict(
            identity=key,
            rows=n,
            sha256=sha256_file(partial),
            units="raw log2 fold change",
            labels_in_target_generation=False,
        ),
    )
    partial.replace(target)
    return np.load(target, mmap_mode="r", allow_pickle=False)


def fit(model, arrays, targets, scaler, config, root, key, device, deadline):
    model.requires_grad_(True).eval()
    loader = grouped_loader(
        target_arrays(arrays, targets),
        scaler,
        batch_size=config["batch_size"],
        shuffle=True,
        seed=config["seed"],
    )
    stream = ReplayStream(loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0)
    bundle = nn.ModuleDict({"student": model})
    root = Path(root)
    latest = root / "resume.pt"
    total = len(loader) * config["epochs"]
    state = dict(step=0, epoch=0, presentations=0, history=[], gradient_evidence=None)
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, "full_dual", {"train": stream})
    if state["step"] > total:
        raise ValueError("resume exceeded the fixed full-data horizon")

    def save():
        state["streams"] = {"train": stream.state_dict()}
        save_resume(latest, bundle, optimizer, key, "full_dual", state)
        atomic_json(
            root / "progress.json",
            dict(
                phase="full_encoder_training",
                step=state["step"],
                total_steps=total,
                epoch=state["epoch"],
                presentations=state["presentations"],
                full_train_rows=len(targets),
                fixed_epochs=config["epochs"],
                last_train_loss=state.get("last_loss"),
            ),
        )

    while state["step"] < total:
        if time.monotonic() >= deadline - 90:
            save()
            raise TimeoutError("saved exact replay before cumulative stage budget limit")
        batch = move_batch(next(stream), device)
        fraction = state["step"] / max(1, total - 1)
        warmup = min(1.0, (state["step"] + 1) / config["warmup_steps"])
        optimizer.param_groups[0]["lr"] = (
            config["lr"] * warmup * 0.5 * (1 + math.cos(math.pi * fraction))
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
            loss = distill_loss(forward_batch(model, batch), batch)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite full-data distillation loss")
        loss.backward()
        if state["gradient_evidence"] is None:
            state["gradient_evidence"] = gradient_evidence(model)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        state["step"] += 1
        state["presentations"] += len(batch["x"])
        state["last_loss"] = float(loss.detach())
        end = state["step"] % len(loader) == 0
        if end:
            state["epoch"] += 1
            state["history"].append(
                dict(
                    epoch=state["epoch"],
                    step=state["step"],
                    presentations=state["presentations"],
                    last_loss=state["last_loss"],
                )
            )
            print(json.dumps(state["history"][-1]), flush=True)
        if end or state["step"] % config["save_steps"] == 0:
            save()
    save()
    if state["presentations"] != len(targets) * config["epochs"]:
        raise ValueError("full train coverage mismatch")
    return {k: v for k, v in state.items() if k != "streams"} | dict(
        status="COMPLETED",
        total_steps=total,
        selection="fixed final epoch, no train-probe or validation checkpoint search",
        full_train_rows=len(targets),
        epochs=config["epochs"],
    )
