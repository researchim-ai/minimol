"""End-to-end peak-pooling refinement with EMA and exact mid-epoch replay."""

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
from minimol.models.construct_peak_pool import ConstructPeakReg
from minimol.reg_ensemble_runtime import _checkpoint_flanks
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.checkpoint import save_checkpoint
from minimol.training.construct_conditioned_fit import measure, passes_guards
from minimol.training.decision_workflow import atomic_json
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, predict
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume


def initialize(config, device):
    if sha256_file(config["source"]) != config["source_sha256"]:
        raise ValueError("pinned train-only base required")
    blob = torch.load(config["source"], map_location="cpu", weights_only=False)
    if blob["metadata"].get("test_labels_used") is not False:
        raise ValueError("pinned train-only base required")
    model = ConstructPeakReg(flanks=config.get("flanks") or _checkpoint_flanks(blob["model_state"]))
    model.load_base(blob["model_state"])
    return model.to(device), blob


def optimizer_for(model, config):
    base = [p for name, p in model.named_parameters() if name != "pool.mix"]
    return torch.optim.AdamW(
        [
            {
                "params": base,
                "lr": config["base_lr"],
                "maximum_lr": config["base_lr"],
                "weight_decay": 0.01,
            },
            {
                "params": [model.pool.mix],
                "lr": config["peak_lr"],
                "maximum_lr": config["peak_lr"],
                "weight_decay": 0.0,
            },
        ],
        lr=config["base_lr"],
    )


def loss(mu, batch):
    mask = batch["y_mask"].float()
    return ((mu.float() - batch["y_raw"]).abs() * mask).sum() / mask.sum().clamp(min=1)


def refine(config, arrays, out, deadline):
    if set(arrays) != {"train", "validation"}:
        raise ValueError("train/validation only")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(config["device"])
    set_seed(config["seed"])
    student, blob = initialize(config, device)
    scaler = LabelScaler().load_state_dict(blob["metadata"]["scaler"])
    ema = EMAReg(student, decay=0.999 ** (config["batch_size"] / 128)).to(device)
    raw_model, guard_model = copy.deepcopy(student).eval(), copy.deepcopy(student).eval()
    bundle = nn.ModuleDict({"ema": ema, "raw": raw_model, "guarded": guard_model})
    optimizer = optimizer_for(ema.student, config)
    loader = grouped_loader(
        arrays["train"], scaler, batch_size=config["batch_size"], shuffle=True, seed=config["seed"]
    )
    stream = ReplayStream(loader)
    total = len(loader) * config["epochs"]
    identity = hashlib.sha256(
        json.dumps(
            {
                "config": config,
                "trainer": sha256_file(__file__),
                "model": sha256_file("src/minimol/models/construct_peak_pool.py"),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if (out / "resume.pt").exists():
        state = restore(
            out / "resume.pt", bundle, optimizer, identity, "peak_pool", {"train": stream}
        )
    else:
        mu, _, y, _ = predict(student, arrays["validation"], scaler, device, 128)
        initial = measure(mu, y)
        if not passes_guards(initial, config["reference"]):
            raise ValueError("zero-init base must pass historical baseline guards")
        state = {
            "step": 0,
            "epoch": 0,
            "presentations": 0,
            "initial": initial,
            "raw": initial,
            "guarded": initial,
            "raw_epoch": 0,
            "guarded_epoch": 0,
            "history": [],
        }
    while state["step"] < total:
        if time.monotonic() > deadline - 50:
            break
        batch = move_batch(next(stream), device)
        ema.train()
        phase = state["step"] / max(1, total - 1)
        for group in optimizer.param_groups:
            group["lr"] = group["maximum_lr"] * 0.5 * (1 + math.cos(math.pi * phase))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and config["precision"] == "bf16",
        ):
            objective = loss(forward_batch(ema.student, batch), batch)
        if not torch.isfinite(objective):
            raise ValueError("nonfinite peak-pool loss")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(ema.student.parameters(), 1.0, error_if_nonfinite=True)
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
                state["raw"], state["raw_epoch"] = metric, state["epoch"]
                raw_model.load_state_dict(ema.average.state_dict())
            if (
                passes_guards(metric, config["reference"])
                and metric["mae"] < state["guarded"]["mae"]
            ):
                state["guarded"], state["guarded_epoch"] = metric, state["epoch"]
                guard_model.load_state_dict(ema.average.state_dict())
            mix = torch.tanh(ema.average.pool.mix.detach())
            item = {
                "epoch": state["epoch"],
                "step": state["step"],
                "validation": metric,
                "guards": passes_guards(metric, config["reference"]),
                "peak_gain": {
                    "rms": float(mix.square().mean().sqrt()),
                    "min": float(mix.min()),
                    "max": float(mix.max()),
                },
            }
            state["history"].append(item)
            print(json.dumps(item), flush=True)
        if state["step"] % config["save_steps"] == 0 or end:
            state["streams"] = {"train": stream.state_dict()}
            save_resume(out / "resume.pt", bundle, optimizer, identity, "peak_pool", state)
            atomic_json(
                out / "progress.json",
                {
                    k: state[k]
                    for k in [
                        "step",
                        "epoch",
                        "presentations",
                        "raw",
                        "guarded",
                        "raw_epoch",
                        "guarded_epoch",
                        "history",
                    ]
                },
            )
    state["streams"] = {"train": stream.state_dict()}
    save_resume(out / "resume.pt", bundle, optimizer, identity, "peak_pool", state)
    complete = state["step"] == total
    exports = {}
    for name, model in [("raw", raw_model), ("guarded", guard_model)]:
        metadata = dict(
            blob["metadata"],
            model_family="construct_peak_pool_v1",
            parameters=model.parameter_count,
            current_stage_complete=complete,
            current_stage_epochs=state["epoch"],
            source_sha256=config["source_sha256"],
            selection=name,
            selection_epoch=state[name + "_epoch"],
            test_labels_used=False,
            objective="measured_MAE_only",
        )
        path = out / (name + ".pt")
        save_checkpoint(path, model, None, metadata)
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=False)["model_state"]
        )
        mu, _, y, _ = predict(model, arrays["validation"], scaler, device, 128)
        metric = measure(mu, y)
        if abs(metric["mae"] - state[name]["mae"]) > 1e-5:
            raise ValueError("full reloaded peak export parity failed")
        pred = out / (name + "_validation.npz")
        np.savez_compressed(
            pred,
            mu=mu.numpy(),
            y=y.numpy(),
            sequence_hash=arrays["validation"]["sequence_hash"],
            locus_group=arrays["validation"]["locus_group"],
        )
        exports[name] = {
            "metric": metric,
            "epoch": state[name + "_epoch"],
            "guards": passes_guards(metric, config["reference"]),
            "checkpoint": str(path),
            "checkpoint_sha256": sha256_file(path),
            "predictions": str(pred),
            "predictions_sha256": sha256_file(pred),
        }
    report = {
        "status": "COMPLETED" if complete else "INCOMPLETE",
        "initial": state["initial"],
        "epochs": state["epoch"],
        "steps": state["step"],
        "presentations": state["presentations"],
        "parameters": student.parameter_count,
        "batch_size": config["batch_size"],
        "history": state["history"],
        "exports": exports,
        "test_labels_opened": False,
        "identity": identity,
        "release": "NOT_READY",
    }
    atomic_json(out / "report.json", report)
    return report
