#!/usr/bin/env python3
"""One train-only calibrated compression of the fixed own ensemble, GPU0 only."""

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.activation_lowrank import (
    MeanOnlyReadout,
    Moments,
    allocate,
    decompose,
    eligible,
    factorize,
    replace,
)
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.construct_conditioned_fit import measure, passes_guards
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_selective_finish import ci_delta

ROOT = Path("artifacts/reg_ensemble_lowrank_v1")
PARENT = Path("artifacts/reg_construct_peak_pool_v2")
CONFIG = Path("configs/evaluation/reg_ensemble_lowrank_v1.json")


def subset(arrays, ids):
    return {key: value[ids] for key, value in arrays.items()}


def inputs(batch, device):
    return move_batch({k: batch[k] for k in ["x", "pad_mask", "full_length_batch"]}, device)


@torch.no_grad()
def outputs(model, batches, device):
    model.eval()
    return torch.cat(
        [forward_batch(model, inputs(batch, device)).float().cpu() for batch in batches]
    )


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def repair(model, train, target, probe, probe_target, scaler, config, deadline):
    """No validation data accepted. Non-resumable fixed calibration repair."""
    device = next(model.parameters()).device
    model.requires_grad_(True).eval()
    model.expanded.primary.scale_head.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config["repair_lr"], weight_decay=0
    )
    loader = make_loader(train, scaler, batch_size=config["batch_size"])
    probe_loader = make_loader(probe, scaler, batch_size=config["batch_size"])
    initial = float((outputs(model, probe_loader, device) - probe_target).square().mean())
    best, best_epoch, best_state = initial, 0, cpu_state(model)
    generator = torch.Generator().manual_seed(config["seed"])
    total = len(loader) * config["repair_epochs"]
    steps, history = 0, []
    for epoch in range(config["repair_epochs"]):
        order = torch.randperm(len(target), generator=generator).numpy()
        shuffled = make_loader(subset(train, order), scaler, batch_size=config["batch_size"])
        position = 0
        for batch in shuffled:
            if time.monotonic() > deadline - 90:
                model.load_state_dict(best_state)
                return {
                    "status": "INCOMPLETE",
                    "epochs": len(history),
                    "steps": steps,
                    "best_epoch": best_epoch,
                    "initial_probe_mse": initial,
                    "best_probe_mse": best,
                    "history": history,
                }
            ids = order[position : position + len(batch["x"])]
            position += len(ids)
            optimizer.param_groups[0]["lr"] = (
                config["repair_lr"] * 0.5 * (1 + math.cos(math.pi * steps / max(1, total - 1)))
            )
            optimizer.zero_grad(set_to_none=True)
            prediction = forward_batch(model, inputs(batch, device))
            loss = (prediction - target[ids].to(device)).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite reconstruction loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        mse = float((outputs(model, probe_loader, device) - probe_target).square().mean())
        if mse < best:
            best, best_epoch, best_state = mse, epoch + 1, cpu_state(model)
        history.append({"epoch": epoch + 1, "steps": steps, "probe_teacher_mse": mse})
        atomic_json(ROOT / "repair_progress.json", {"history": history, "best_epoch": best_epoch})
        print(json.dumps(history[-1]), flush=True)
    model.load_state_dict(best_state)
    return {
        "status": "COMPLETED",
        "epochs": len(history),
        "steps": steps,
        "best_epoch": best_epoch,
        "initial_probe_mse": initial,
        "best_probe_mse": best,
        "history": history,
    }


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    status = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + config["stage_cap_seconds"] - status["elapsed_seconds"] - 20
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    _, arrays = load_author_cache(config["cache"])
    order = np.argsort(arrays["train"]["sequence_hash"], kind="stable")
    n, m, k = [config[key] for key in ["calibration_rows", "repair_rows", "probe_rows"]]
    parts = {
        "calibration": subset(arrays["train"], order[:n]),
        "repair": subset(arrays["train"], order[n : n + m]),
        "probe": subset(arrays["train"], order[n + m : n + m + k]),
    }
    teacher, manifest = load_ensemble(config["manifest"], "cuda:0")
    path = (Path(config["manifest"]).parent / manifest["components"]["construct"]["path"]).resolve()
    scaler = LabelScaler().load_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["metadata"]["scaler"]
    )
    model = copy.deepcopy(teacher)
    model.expanded = MeanOnlyReadout(teacher.expanded).to(device).eval()
    loaders = {
        name: make_loader(part, scaler, batch_size=config["batch_size"])
        for name, part in parts.items()
    }
    batch = inputs(next(iter(loaders["calibration"])), device)
    with torch.no_grad():
        delta = (forward_batch(teacher, batch) - forward_batch(model, batch)).abs()
    if float(delta.max()) > 1e-5:
        raise ValueError("differentiable mean wrapper changes original function")
    modules = eligible(model)
    stats, hooks = {}, []
    for name, layer in modules.items():
        stats[name] = Moments(layer.weight.shape[1], device)
        hooks.append(
            layer.register_forward_pre_hook(
                lambda module, args, moment=stats[name]: moment.add(
                    args[0], isinstance(module, nn.Conv1d)
                )
            )
        )
    try:
        outputs(model, loaders["calibration"], device)
    finally:
        for hook in hooks:
            hook.remove()
    spectra = {}
    for name, layer in modules.items():
        if stats[name].count:
            spectra[name] = decompose(layer, stats[name], config["ridge"])
    original = sum(p.numel() for p in model.parameters())
    choices, count = allocate(spectra, original, config["parameter_cap"])
    specs = []
    for name, choice in choices.items():
        if choice["rank"] is not None:
            layer = modules[name]
            specs.append(
                {
                    "name": name,
                    "incoming": layer.weight.shape[1],
                    "outgoing": layer.weight.shape[0],
                    "rank": choice["rank"],
                    "pointwise": isinstance(layer, nn.Conv1d),
                }
            )
            replace(model, name, factorize(layer, spectra[name], choice["rank"]))
    model.parameter_count = sum(p.numel() for p in model.parameters())
    if model.parameter_count != count or count > config["parameter_cap"]:
        raise ValueError("actual deployment count exceeds allocation")
    atomic_json(
        ROOT / "allocation.json",
        {
            "original_parameters": original,
            "parameters": count,
            "choices": choices,
            "specs": specs,
            "wrapper_max_delta": float(delta.max()),
            "calibration_rows": n,
            "calibration_order_sha256": hashlib.sha256(
                order[: n + m + k].astype("<i8").tobytes()
            ).hexdigest(),
            "criterion": "greedy normalized local reconstruction loss per parameter; train only",
        },
    )
    del stats, spectra, modules
    targets = {name: outputs(teacher, loaders[name], device) for name in ["repair", "probe"]}
    with torch.no_grad():
        source_mu = outputs(teacher, loaders["calibration"], device)
    del teacher
    torch.cuda.empty_cache()
    # Actual training-speed profile on a disposable model, never retained.
    profile = copy.deepcopy(model).requires_grad_(True).eval()
    profile_optimizer = torch.optim.AdamW(profile.parameters(), lr=config["repair_lr"])
    times = []
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(5):
        torch.cuda.synchronize()
        tick = time.monotonic()
        profile_optimizer.zero_grad(set_to_none=True)
        loss = (
            (forward_batch(profile, batch) - source_mu[: len(batch["x"])].to(device))
            .square()
            .mean()
        )
        loss.backward()
        nn.utils.clip_grad_norm_(profile.parameters(), 1.0, error_if_nonfinite=True)
        profile_optimizer.step()
        torch.cuda.synchronize()
        if step >= 2:
            times.append(time.monotonic() - tick)
    required = (
        np.mean(times) * math.ceil(m / config["batch_size"]) * config["repair_epochs"] * 1.3 + 90
    )
    admission = {
        "status": "PASS" if required < deadline - time.monotonic() else "NOT_ADMITTED",
        "required_seconds": float(required),
        "remaining_seconds": deadline - time.monotonic(),
        "batch_size": config["batch_size"],
        "mean_update_seconds": float(np.mean(times)),
        "peak_bytes": torch.cuda.max_memory_allocated(device),
        "horizon_cut": False,
    }
    atomic_json(ROOT / "admission.json", admission)
    del profile_optimizer, profile
    torch.cuda.empty_cache()
    if admission["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            {"status": "NOT_ADMITTED", "admission": admission, "test_labels_opened": False},
        )
        return
    fit = repair(
        model,
        parts["repair"],
        targets["repair"],
        parts["probe"],
        targets["probe"],
        scaler,
        config,
        deadline,
    )
    checkpoint = ROOT / "candidate.pt"
    torch.save(
        {
            "model_state": cpu_state(model),
            "specs": specs,
            "metadata": {
                "model_family": "own_ensemble_activation_lowrank_v1",
                "parameters": count,
                "teacher": manifest,
                "repair": fit,
                "test_labels_used": False,
                "license_status": "LOCAL_USE",
                "scaler": scaler.state_dict(),
            },
        },
        checkpoint,
    )
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"]
    )
    mu, _, y, _ = predict(model, arrays["validation"], scaler, device, config["batch_size"])
    metric = measure(mu, y)
    references = {}
    for name, key, field in [
        ("teacher", "teacher_validation", "mu"),
        ("compact", "compact_validation", "mu"),
        ("malinois", "malinois_validation", "malinois"),
    ]:
        with np.load(config[key]) as ref:
            if not np.array_equal(ref["y"], arrays["validation"]["y"]) or not np.array_equal(
                ref["sequence_hash"], arrays["validation"]["sequence_hash"]
            ):
                raise ValueError("full validation reference identity mismatch: " + name)
            values = torch.from_numpy(ref[field])
            references[name] = {
                "metric": measure(values, y),
                "drift_mae": float((mu - values).abs().mean()),
                "drift_mse": float((mu - values).square().mean()),
                "candidate_minus_reference_CI95": ci_delta(
                    mu.numpy() - y.numpy(), ref[field] - ref["y"], ref["locus_group"]
                ),
            }
    predictions = ROOT / "validation_predictions.npz"
    np.savez_compressed(
        predictions,
        mu=mu.numpy(),
        y=np.asarray(arrays["validation"]["y"]),
        sequence_hash=arrays["validation"]["sequence_hash"],
        locus_group=arrays["validation"]["locus_group"],
    )
    guards = passes_guards(metric, references["compact"]["metric"])
    promising = (
        fit["status"] == "COMPLETED"
        and guards
        and metric["mae"] <= references["compact"]["metric"]["mae"] * 0.9975
        and references["compact"]["candidate_minus_reference_CI95"][1] < 0
    )
    atomic_json(
        ROOT / "report.json",
        {
            "status": "PROMISING_COMPACT"
            if promising
            else "NO_GO_PILOT"
            if fit["status"] == "COMPLETED"
            else "INCOMPLETE_NOT_COMPARABLE",
            "parameters": count,
            "original_parameters": original,
            "fit": fit,
            "validation": metric,
            "references": references,
            "compact_guards": guards,
            "beats_malinois_validation_MAE": metric["mae"]
            < references["malinois"]["metric"]["mae"],
            "test_labels_opened": False,
            "test_inputs_read": False,
            "selection": "train-only probe reconstruction MSE, no validation checkpoint selection",
            "full_train_epochs": 0,
            "repair_train_rows": m,
            "release": "NOT_READY",
            "output_hashes": {
                str(p): sha256_file(p)
                for p in [
                    checkpoint,
                    predictions,
                    ROOT / "allocation.json",
                    ROOT / "admission.json",
                    ROOT / "repair_progress.json",
                ]
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        worker(config)
        return
    if ROOT.exists():
        raise ValueError("preserve existing compression stage; no automatic restart")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("completed verified predecessor required")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("original allocation insufficient")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/models/activation_lowrank.py",
        "tests/unit/test_activation_lowrank.py",
        "tests/unit/test_ensemble_lowrank_execution.py",
        "docs/Reg_Ensemble_Lowrank_Protocol.md",
        config["manifest"],
        config["teacher_validation"],
        config["compact_validation"],
        config["malinois_validation"],
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    manifest_path = Path(config["manifest"])
    manifest = json.loads(manifest_path.read_text())
    for component in manifest["components"].values():
        path = (manifest_path.parent / component["path"]).resolve()
        if sha256_file(path) != component["sha256"]:
            raise ValueError("teacher checksum mismatch before deserialization")
        files.append(str(path))
    hashes = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(
        ROOT / "budget_ledger.json",
        {
            "new_allocation_seconds": 0,
            "short_cap_seconds": config["stage_cap_seconds"],
            "remaining_original_allocation_seconds": remaining,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "budget_reset": False,
            "gpu": "0",
            "automatic_follow_on": False,
            "authorization": "user requests next concrete improvement after peak-pool failure",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            {
                "name": "compress_own_ensemble",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": config["stage_cap_seconds"] - 15,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
