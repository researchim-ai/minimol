#!/usr/bin/env python3
"""Two predeclared train-only compression improvements, shared bounded GPU0 stage."""

import argparse
import copy
import importlib.util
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
from minimol.training.lowrank_output_search import output_rank_search, repair_indices
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_selective_finish import ci_delta

ROOT = Path("artifacts/reg_lowrank_improvements_v1")
PARENT = Path("artifacts/reg_ensemble_lowrank_v1")
CONFIG = Path("configs/evaluation/reg_lowrank_improvements_v1.json")


def helper():
    spec = importlib.util.spec_from_file_location(
        "pinned_lowrank_runner", "scripts/run_reg_ensemble_lowrank.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_candidate(source, spectra, choices, expected_count):
    model = copy.deepcopy(source)
    specs = []
    for name, choice in choices.items():
        if choice["rank"] is None:
            continue
        layer = model.get_submodule(name)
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
    if model.parameter_count != expected_count or model.parameter_count > 2_053_591:
        raise ValueError("deployment parameter cap/count mismatch")
    return model.eval(), specs


def profile(model, batch, target, config):
    disposable = copy.deepcopy(model).requires_grad_(True).eval()
    disposable.expanded.primary.scale_head.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [p for p in disposable.parameters() if p.requires_grad],
        lr=config["repair_lr"],
        weight_decay=0,
    )
    torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(5):
        torch.cuda.synchronize()
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss = (forward_batch(disposable, batch) - target).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(disposable.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 2:
            times.append(time.monotonic() - tick)
    return {
        "mean_update_seconds": float(np.mean(times)),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def finish_candidate(model, specs, fit, folder, config, arrays, scaler, anchor, arm):
    checkpoint = folder / "candidate.pt"
    torch.save(
        {
            "model_state": helper().cpu_state(model),
            "specs": specs,
            "metadata": {
                "model_family": "own_ensemble_activation_lowrank_v1",
                "parameters": model.parameter_count,
                "repair": fit,
                "test_labels_used": False,
                "license_status": "LOCAL_USE",
                "scaler": scaler.state_dict(),
                "arm": arm,
                "teacher_manifest_sha256": sha256_file(config["teacher_manifest"]),
            },
        },
        checkpoint,
    )
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state"]
    )
    mu, _, y, _ = predict(
        model, arrays["validation"], scaler, torch.device("cuda:0"), config["batch_size"]
    )
    metric = measure(mu, y)
    references = {}
    for name, path, field in [
        ("anchor", str(Path(anchor["checkpoint"]).parent / "validation_predictions.npz"), "mu"),
        ("teacher", config["teacher_validation"], "mu"),
        ("compact", config["compact_validation"], "mu"),
        ("malinois", config["malinois_validation"], "malinois"),
    ]:
        with np.load(path) as ref:
            if not np.array_equal(ref["y"], arrays["validation"]["y"]) or not np.array_equal(
                ref["sequence_hash"], arrays["validation"]["sequence_hash"]
            ):
                raise ValueError("validation reference identity mismatch: " + name)
            references[name] = {
                "metric": measure(torch.from_numpy(ref[field]), y),
                "drift_mse": float((mu - torch.from_numpy(ref[field])).square().mean()),
                "candidate_minus_reference_CI95": ci_delta(
                    mu.numpy() - y.numpy(), ref[field] - ref["y"], ref["locus_group"]
                ),
            }
    predictions = folder / "validation_predictions.npz"
    np.savez_compressed(
        predictions,
        mu=mu.numpy(),
        y=np.asarray(arrays["validation"]["y"]),
        sequence_hash=arrays["validation"]["sequence_hash"],
        locus_group=arrays["validation"]["locus_group"],
    )
    guards = passes_guards(metric, references["anchor"]["metric"])
    improved = (
        fit["status"] == "COMPLETED"
        and guards
        and metric["mae"] <= references["anchor"]["metric"]["mae"] * 0.9975
        and references["anchor"]["candidate_minus_reference_CI95"][1] < 0
    )
    result = {
        "status": "IMPROVED_RESEARCH_CANDIDATE"
        if improved
        else "NO_GO_RESEARCH"
        if fit["status"] == "COMPLETED"
        else "INCOMPLETE_NOT_COMPARABLE",
        "parameters": model.parameter_count,
        "fit": fit,
        "validation": metric,
        "references": references,
        "anchor_guards": guards,
        "legacy_compact_guards": passes_guards(metric, references["compact"]["metric"]),
        "beats_malinois_validation_MAE": metric["mae"] < references["malinois"]["metric"]["mae"],
        "test_opened": False,
        "test_inputs_read": False,
        "release": "NOT_READY",
        "output_hashes": {
            str(p): sha256_file(p)
            for p in [checkpoint, predictions, folder / "repair_progress.json"]
        },
    }
    atomic_json(folder / "report.json", result)
    return result


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    status = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + config["stage_cap_seconds"] - status["elapsed_seconds"] - 20
    old = helper()
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda:0")
    _, arrays = load_author_cache(config["cache"])
    order = np.argsort(arrays["train"]["sequence_hash"], kind="stable")
    indices = repair_indices(
        order,
        config["calibration_rows"],
        config["repair_rows"],
        config["probe_rows"],
        config["wide_rows"],
    )
    parts = {name: old.subset(arrays["train"], ids) for name, ids in indices.items()}
    teacher, manifest = load_ensemble(config["teacher_manifest"], "cuda:0")
    path = (
        Path(config["teacher_manifest"]).parent / manifest["components"]["construct"]["path"]
    ).resolve()
    scaler = LabelScaler().load_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["metadata"]["scaler"]
    )
    source = copy.deepcopy(teacher)
    source.expanded = MeanOnlyReadout(teacher.expanded).to(device).eval()
    loaders = {
        name: make_loader(part, scaler, batch_size=config["batch_size"])
        for name, part in parts.items()
    }
    modules = eligible(source)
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
        old.outputs(source, loaders["calibration"], device)
    finally:
        for hook in hooks:
            hook.remove()
    spectra = {
        name: decompose(layer, stats[name], config["ridge"])
        for name, layer in modules.items()
        if stats[name].count
    }
    original_count = sum(p.numel() for p in source.parameters())
    sensitivity = old.subset(parts["calibration"], np.arange(config["sensitivity_rows"]))
    sensitivity_batches = [
        old.inputs(b, device)
        for b in make_loader(sensitivity, scaler, batch_size=config["batch_size"])
    ]
    reference = old.outputs(source, sensitivity_batches, device)
    teacher_delta = float(
        (reference - old.outputs(teacher, sensitivity_batches, device)).abs().max()
    )
    if teacher_delta > 1e-5:
        raise ValueError("mean wrapper source parity failed")
    try:
        choices, count, curves = output_rank_search(
            source,
            spectra,
            lambda model: old.outputs(model, sensitivity_batches, device),
            reference,
            original_count,
            config["parameter_cap"],
            deadline - 400,
        )
    except TimeoutError:
        atomic_json(
            ROOT / "report.json",
            {
                "status": "INCOMPLETE_SENSITIVITY",
                "test_opened": False,
                "no_training_performed": True,
            },
        )
        return
    previous = json.loads(Path(config["previous_allocation"]).read_text())
    models, specs = {}, {}
    for arm in config["arms"]:
        name = arm["name"]
        if arm["allocation"] == "output_MSE":
            models[name], specs[name] = build_candidate(source, spectra, choices, count)
        else:
            models[name], specs[name] = build_candidate(
                source, spectra, previous["choices"], previous["parameters"]
            )
    atomic_json(
        ROOT / "rank_search.json",
        {
            "choices": choices,
            "parameters": count,
            "curves": curves,
            "sensitivity_train_rows": config["sensitivity_rows"],
            "wrapper_max_delta": teacher_delta,
            "criterion": "isolated layer output MSE, not joint error optimum",
            "allocation_indices": {name: ids.tolist() for name, ids in indices.items()},
        },
    )
    targets = {
        name: old.outputs(teacher, loaders[name], device) for name in ["repair", "wide", "probe"]
    }
    batch = sensitivity_batches[0]
    target = reference[: len(batch["x"])].to(device)
    del teacher, source, stats, spectra, modules
    torch.cuda.empty_cache()
    profiles = {name: profile(model, batch, target, config) for name, model in models.items()}
    required = (
        sum(
            profiles[arm["name"]]["mean_update_seconds"]
            * math.ceil(len(parts[arm["repair"]]["y"]) / config["batch_size"])
            * arm["repair_epochs"]
            for arm in config["arms"]
        )
        * 1.3
        + 120
    )
    admission = {
        "status": "PASS" if required < deadline - time.monotonic() else "NOT_ADMITTED",
        "required_seconds": required,
        "remaining_seconds": deadline - time.monotonic(),
        "profiles": profiles,
        "horizon_cut": False,
    }
    atomic_json(ROOT / "admission.json", admission)
    if admission["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            {"status": "NOT_ADMITTED", "admission": admission, "test_opened": False},
        )
        return
    anchor = json.loads(Path(config["anchor_manifest"]).read_text())
    results = {}
    for arm in config["arms"]:
        name = arm["name"]
        folder = ROOT / name
        folder.mkdir()
        old.ROOT = folder
        arm_config = dict(config, repair_epochs=arm["repair_epochs"])
        fit = old.repair(
            models[name],
            parts[arm["repair"]],
            targets[arm["repair"]],
            parts["probe"],
            targets["probe"],
            scaler,
            arm_config,
            deadline,
        )
        results[name] = finish_candidate(
            models[name], specs[name], fit, folder, config, arrays, scaler, anchor, arm
        )
    improved = [
        name
        for name, result in results.items()
        if result["status"] == "IMPROVED_RESEARCH_CANDIDATE"
    ]
    atomic_json(
        ROOT / "report.json",
        {
            "status": "COMPLETED_TWO_ARMS"
            if all(r["fit"]["status"] == "COMPLETED" for r in results.values())
            else "INCOMPLETE",
            "arms": results,
            "improved_research_arms": improved,
            "anchor_checkpoint_unchanged": sha256_file(anchor["checkpoint"]) == anchor["sha256"],
            "test_opened": False,
            "test_inputs_read": False,
            "release": "NOT_READY",
            "automatic_follow_on": False,
            "output_hashes": {
                str(p): sha256_file(p)
                for p in ROOT.rglob("*")
                if p.is_file() and not p.is_relative_to(ROOT / "execution")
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
        raise ValueError("preserve existing two-arm stage; no implicit overwrite/restart")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("completed pinned compression parent required")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("original allocation insufficient")
    anchor = json.loads(Path(config["anchor_manifest"]).read_text())
    for name, digest in anchor["files"].items():
        if sha256_file(name) != digest:
            raise ValueError("frozen anchor changed: " + name)
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/training/lowrank_output_search.py",
        "tests/unit/test_lowrank_output_search.py",
        "docs/Reg_Lowrank_Improvements_Protocol.md",
        config["anchor_manifest"],
        config["previous_allocation"],
        config["teacher_manifest"],
        config["teacher_validation"],
        config["compact_validation"],
        config["malinois_validation"],
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    inputs = dict(parent.input_hashes) | anchor["files"] | {p: sha256_file(p) for p in files}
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
            "authorization": "user explicitly requests freeze current result and experiment with further improvements",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=inputs,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            {
                "name": "lowrank_two_arms",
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
