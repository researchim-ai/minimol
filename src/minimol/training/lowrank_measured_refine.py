"""Measured-label refinement of the compressed ensemble, with exact replay and EMA."""

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.reg_lowrank_runtime import load_lowrank
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.construct_conditioned_fit import measure, passes_guards
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, predict
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume


def measured_loss(mu, batch, mse_weight):
    if mse_weight not in {0.0, 0.25}:
        raise ValueError("only the two predeclared measured objectives are supported")
    error = mu.float() - batch["y_raw"].float()
    mask = batch["y_mask"].bool()
    if not bool(mask.all()) or error.shape != mask.shape or error.shape[-1] != 3:
        raise ValueError("three complete measured assays required")
    return error.abs().mean() + mse_weight * error.square().mean()


def quality_pass(metric, reference):
    return (
        passes_guards(metric, reference)
        and metric["mae"] <= reference["mae"]
        and (
            metric["mae"] <= reference["mae"] * 0.9975
            or (
                metric["rmse"] <= reference["rmse"] * 0.995
                and metric["strata_mae"]["moderate"] <= reference["strata_mae"]["moderate"] * 0.995
            )
        )
    )


def initialize(config, device):
    # Runtime checks the pinned SHA before deserialization and loads every factor.
    model, metadata = load_lowrank(config["source"], config["source_sha256"], str(device))
    model.requires_grad_(True).eval()
    model.expanded.primary.scale_head.requires_grad_(False)
    return model, metadata


def identity(config, arm):
    return hashlib.sha256(
        json.dumps(
            {"config": config, "arm": arm, "trainer_sha256": sha256_file(__file__)}, sort_keys=True
        ).encode()
    ).hexdigest()


def fit(config, arm, arrays, folder, deadline):
    if set(arrays) != {"train", "validation"} or not all(a["mask"].all() for a in arrays.values()):
        raise ValueError("only complete original train/validation assays accepted")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    key = identity(config, arm)
    final_report = folder / "report.json"
    if final_report.exists():
        previous = json.loads(final_report.read_text())
        if previous["status"] == "COMPLETED":
            if previous["identity"] != key:
                raise ValueError("completed fit identity changed")
            for name, digest in previous["output_hashes"].items():
                if sha256_file(name) != digest:
                    raise ValueError("completed fit outputs changed")
            return previous
    set_seed(config["seed"])
    device = torch.device(config["device"])
    student, metadata = initialize(config, device)
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    ema = EMAReg(student, decay=0.999 ** (config["batch_size"] / 128)).to(device).eval()
    raw = copy.deepcopy(student).requires_grad_(False).eval()
    quality = copy.deepcopy(raw)
    bundle = nn.ModuleDict({"ema": ema, "raw": raw, "quality": quality})
    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad], lr=config["lr"], weight_decay=0
    )
    loader = grouped_loader(
        arrays["train"], scaler, batch_size=config["batch_size"], shuffle=True, seed=config["seed"]
    )
    stream = ReplayStream(loader)
    total = len(loader) * config["epochs"]
    latest = folder / "resume.pt"
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, arm["name"], {"train": stream})
    else:
        mu, _, y, _ = predict(student, arrays["validation"], scaler, device, 128)
        initial = measure(mu, y)
        if abs(initial["mae"] - config["reference"]["mae"]) > 1e-5:
            raise ValueError("pinned source full-validation parity failed")
        state = {
            "step": 0,
            "epoch": 0,
            "presentations": 0,
            "initial": initial,
            "raw": initial,
            "raw_epoch": 0,
            "quality": None,
            "quality_epoch": None,
            "history": [],
        }
    while state["step"] < total:
        if time.monotonic() >= deadline - 90:
            break
        batch = move_batch(next(stream), device)
        # Differentiate the actual deployment mean; BN statistics and dropout stay fixed.
        ema.eval()
        optimizer.param_groups[0]["lr"] = (
            config["lr"] * 0.5 * (1 + math.cos(math.pi * state["step"] / max(1, total - 1)))
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and config["precision"] == "bf16",
        ):
            loss = measured_loss(forward_batch(ema.student, batch), batch, arm["mse_weight"])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite measured refinement loss")
        loss.backward()
        nn.utils.clip_grad_norm_(ema.student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.decay = 0.999 ** (len(batch["x"]) / 128)
        ema.update()
        state["step"] += 1
        state["presentations"] += len(batch["x"])
        end = state["step"] % len(loader) == 0
        if end:
            state["epoch"] += 1
            mu, _, y, _ = predict(ema.average, arrays["validation"], scaler, device, 128)
            metric = measure(mu, y)
            if metric["mae"] < state["raw"]["mae"]:
                raw.load_state_dict(ema.average.state_dict())
                state["raw"], state["raw_epoch"] = metric, state["epoch"]
            if quality_pass(metric, config["reference"]) and (
                state["quality"] is None or metric["rmse"] < state["quality"]["rmse"]
            ):
                quality.load_state_dict(ema.average.state_dict())
                state["quality"], state["quality_epoch"] = metric, state["epoch"]
            state["history"].append(
                {
                    "epoch": state["epoch"],
                    "step": state["step"],
                    "validation": metric,
                    "last_train_loss": float(loss.detach()),
                    "research_quality_pass": quality_pass(metric, config["reference"]),
                }
            )
            print(json.dumps({"arm": arm["name"], **state["history"][-1]}), flush=True)
        if end or state["step"] % config["save_steps"] == 0:
            state["streams"] = {"train": stream.state_dict()}
            save_resume(latest, bundle, optimizer, key, arm["name"], state)
            atomic_json(
                folder / "progress.json",
                {
                    k: state[k]
                    for k in [
                        "step",
                        "epoch",
                        "presentations",
                        "raw",
                        "raw_epoch",
                        "quality",
                        "quality_epoch",
                        "history",
                    ]
                },
            )
    state["streams"] = {"train": stream.state_dict()}
    save_resume(latest, bundle, optimizer, key, arm["name"], state)
    complete = state["step"] == total
    # Source was already SHA-verified by initialize; read its structural specs only.
    if sha256_file(config["source"]) != config["source_sha256"]:
        raise ValueError("pinned source changed before structural-spec deserialization")
    source = torch.load(config["source"], map_location="cpu", weights_only=False)
    exports = {}
    for name, model in [("raw", raw), ("quality", quality)]:
        if state[name] is None:
            continue
        path = folder / (name + ".pt")
        meta = dict(
            metadata,
            test_labels_used=False,
            measured_refinement={
                "arm": arm,
                "identity": key,
                "complete": complete,
                "epochs": state["epoch"],
                "selection_epoch": state[name + "_epoch"],
                "selection": name,
                "source_sha256": config["source_sha256"],
            },
        )
        torch.save(
            {
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "specs": source["specs"],
                "metadata": meta,
            },
            path,
        )
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=False)["model_state"]
        )
        mu, _, y, _ = predict(model, arrays["validation"], scaler, device, 128)
        metric = measure(mu, y)
        if abs(metric["mae"] - state[name]["mae"]) > 1e-5:
            raise ValueError("reloaded full-validation export parity failed")
        pred = folder / (name + "_validation.npz")
        np.savez_compressed(
            pred,
            mu=mu.numpy(),
            y=np.asarray(arrays["validation"]["y"]),
            sequence_hash=arrays["validation"]["sequence_hash"],
            locus_group=arrays["validation"]["locus_group"],
        )
        exports[name] = {
            "epoch": state[name + "_epoch"],
            "metric": metric,
            "checkpoint": str(path),
            "predictions": str(pred),
        }
    report = {
        "status": "COMPLETED" if complete else "INCOMPLETE",
        "identity": key,
        "epochs": state["epoch"],
        "steps": state["step"],
        "presentations": state["presentations"],
        "parameters": student.parameter_count,
        "initial": state["initial"],
        "history": state["history"],
        "exports": exports,
        "test_opened": False,
        "test_inputs_read": False,
        "output_hashes": {
            str(p): sha256_file(p)
            for p in folder.iterdir()
            if p.is_file() and p.name != "report.json"
        },
    }
    atomic_json(final_report, report)
    return report
