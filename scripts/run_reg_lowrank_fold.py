#!/usr/bin/env python3
"""Strict-FP32 folding parity, fixed folded control, and one rank68 capacity repair."""

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.models.lowrank_bn_fold import expand_projection, fold_construct
from minimol.models.lowrank_growth import train_added_rank_only
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.reg_folded_runtime import load_folded
from minimol.reg_growth_runtime import load_growth
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training import lowrank_growth_fit as engine
from minimol.training.construct_conditioned_fit import measure, passes_guards
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.lowrank_output_search import repair_indices
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_selective_finish import ci_delta

ROOT = Path("artifacts/reg_lowrank_fold_v1")
PARENT = Path("artifacts/reg_joint_rc_gpu_v1")
CONFIG = Path("configs/evaluation/reg_lowrank_fold_v1.json")


def save_predictions(path, mu, arrays):
    np.savez_compressed(
        path,
        mu=mu.cpu().numpy(),
        y=np.asarray(arrays["y"]),
        sequence_hash=arrays["sequence_hash"],
        locus_group=arrays["locus_group"],
    )


def save_model(path, model, specs, folds, metadata, details):
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "specs": specs,
            "folds": folds,
            "metadata": {
                "model_family": "own_ensemble_folded_mean_v1",
                "parameters": model.parameter_count,
                "test_labels_used": False,
                "verified_execution": "FP32_CUDNN_AND_MATMUL_TF32_DISABLED",
                "scaler": metadata["scaler"],
                "license_status": metadata.get("license_status", "LOCAL_USE"),
                "source_metadata": metadata,
                "folding_experiment": details,
            },
        },
        path,
    )


@torch.no_grad()
def input_outputs(model, arrays, scaler, device):
    result = []
    for batch in make_loader(arrays, scaler, batch_size=128):
        inputs = move_batch({k: batch[k] for k in ["x", "pad_mask", "full_length_batch"]}, device)
        result.append(forward_batch(model, inputs).float().cpu())
    return torch.cat(result)


@torch.no_grad()
def timings(source, folded, arrays, scaler, device):
    cases = {}
    for size in [1, 128]:
        batch = move_batch(next(iter(make_loader(arrays, scaler, batch_size=size))), device)
        models = {"source": source, "folded": folded}
        samples = {name: [] for name in models}
        for model in models.values():
            for _ in range(3):
                forward_batch(model, batch)
        for repeat in range(12):
            order = ["source", "folded"] if repeat % 2 == 0 else ["folded", "source"]
            for name in order:
                torch.cuda.synchronize()
                tick = time.perf_counter()
                forward_batch(models[name], batch)
                torch.cuda.synchronize()
                samples[name].append(time.perf_counter() - tick)
        cases[str(size)] = {
            "source_median_seconds": float(np.median(samples["source"])),
            "folded_median_seconds": float(np.median(samples["folded"])),
            "speedup": float(np.median(samples["source"]) / np.median(samples["folded"])),
            "warmup": 3,
            "repetitions": 12,
        }
    return cases


def compare(mu, y, arrays, refs):
    result = {}
    for label, (path, field) in refs.items():
        with np.load(path) as ref:
            if not np.array_equal(ref["y"], arrays["y"]) or not np.array_equal(
                ref["sequence_hash"], arrays["sequence_hash"]
            ):
                raise ValueError("reference identity mismatch: " + label)
            metric = measure(torch.from_numpy(ref[field]), y)
            result[label] = {
                "metric": metric,
                "candidate_minus_reference_CI95": ci_delta(
                    mu.numpy() - y.numpy(), ref[field] - ref["y"], ref["locus_group"]
                ),
            }
    return result


def gates(metric, refs, trained):
    parent, primary = refs["source_strict"], refs["primary_saved"]
    parent_guard = passes_guards(metric, parent["metric"])
    parent_ci = parent["candidate_minus_reference_CI95"][1] < 0
    incremental = (
        trained and parent_guard and parent_ci and metric["mae"] <= parent["metric"]["mae"] * 0.9975
    )
    cumulative = (
        trained
        and parent_guard
        and parent_ci
        and metric["mae"] <= parent["metric"]["mae"]
        and passes_guards(metric, primary["metric"])
        and metric["mae"] <= primary["metric"]["mae"] * 0.9975
        and primary["candidate_minus_reference_CI95"][1] < 0
    )
    return {
        "incremental_gate": bool(incremental),
        "cumulative_primary_gate": bool(cumulative),
        "parent_nonregression": parent_guard,
        "legacy_guard": passes_guards(metric, refs["legacy_compact"]["metric"]),
    }


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    status = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + config["stage_cap_seconds"] - status["elapsed_seconds"] - 15
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    source_manifest = json.loads(Path(config["source_manifest"]).read_text())
    primary_manifest = json.loads(Path(config["primary_manifest"]).read_text())
    source, metadata = load_growth(source_manifest["checkpoint"], source_manifest["sha256"])
    folded, folds = fold_construct(source)
    if len(folds) != 21 or source.parameter_count - folded.parameter_count != 8384:
        raise ValueError("pinned folding parameter audit changed")
    teacher, _ = load_ensemble(config["teacher_manifest"])
    model, growth = expand_projection(
        folded, teacher.construct.project[1].weight, config["extra_rank"], config["parameter_cap"]
    )
    if growth["old_rank"] != config["old_rank"]:
        raise ValueError("pinned source rank changed")
    if sha256_file(source_manifest["checkpoint"]) != source_manifest["sha256"]:
        raise ValueError("source changed")
    specs = torch.load(source_manifest["checkpoint"], map_location="cpu", weights_only=False)[
        "specs"
    ]
    grown_specs = copy.deepcopy(specs)
    for spec in grown_specs:
        if spec["name"] == "construct.project.1":
            spec["rank"] = growth["new_rank"]
    device = torch.device("cuda:0")
    source, folded, model, teacher = [m.to(device).eval() for m in [source, folded, model, teacher]]
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    _, arrays = load_author_cache(config["cache"])
    val = arrays["validation"]
    source_mu, _, y, _ = predict(source, val, scaler, device, 128)
    folded_mu, _, _, _ = predict(folded, val, scaler, device, 128)
    delta = (source_mu - folded_mu).abs()
    source_metric, folded_metric = measure(source_mu, y), measure(folded_mu, y)
    parity = {
        "rows": len(y),
        "max_delta": float(delta.max()),
        "mean_delta": float(delta.mean()),
        "mae_delta": folded_metric["mae"] - source_metric["mae"],
        "source_metric": source_metric,
        "folded_metric": folded_metric,
        "source_parameters": source.parameter_count,
        "folded_parameters": folded.parameter_count,
        "folded_pairs": len(folds),
        "strict_fp32_both": True,
    }
    atomic_json(ROOT / "folding_parity.json", parity)
    save_predictions(ROOT / "source_strict_validation.npz", source_mu, val)
    save_predictions(ROOT / "folded_validation.npz", folded_mu, val)
    save_model(
        ROOT / "folded_only.pt",
        folded,
        specs,
        folds,
        metadata,
        {
            "selection": "equivalent_folding_only",
            "source_checkpoint_sha256": source_manifest["sha256"],
        },
    )
    if (
        parity["max_delta"] >= 1e-4
        or parity["mean_delta"] >= 1e-5
        or abs(parity["mae_delta"]) >= 1e-6
    ):
        atomic_json(
            ROOT / "report.json",
            {
                "status": "NO_GO_FOLD_PARITY",
                "parity": parity,
                "test_opened": False,
                "training_performed": False,
            },
        )
        return
    atomic_json(
        ROOT / "folded_timing.json",
        timings(source, folded, {k: v[:128] for k, v in arrays["train"].items()}, scaler, device),
    )
    order = np.argsort(arrays["train"]["sequence_hash"], kind="stable")
    ids = repair_indices(order, wide_rows=config["train_rows"], probe_rows=config["probe_rows"])
    parts = {
        "train": {k: v[ids["wide"]] for k, v in arrays["train"].items()},
        "probe": {k: v[ids["probe"]] for k, v in arrays["train"].items()},
    }
    data = {}
    for name, part in parts.items():
        data[name] = engine.extract(model, part, scaler, device, deadline - 90)
        data[name]["target"] = input_outputs(teacher, part, scaler, device).to(device)
    cached_delta = (engine.outputs(model, data["probe"]) - data["probe"]["initial_mu"]).abs()
    control = input_outputs(folded, parts["probe"], scaler, device).to(device)
    zero_delta = (control - data["probe"]["initial_mu"]).abs()
    if float(cached_delta.max()) >= 1e-4 or float(zero_delta.max()) >= 1e-4:
        raise ValueError("zero-output expansion or cache parity failed")
    atomic_json(
        ROOT / "growth_parity.json",
        {
            "cached_max_delta": float(cached_delta.max()),
            "zero_max_delta": float(zero_delta.max()),
            "growth": growth,
        },
    )
    del source, folded, teacher
    torch.cuda.empty_cache()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    disposable = copy.deepcopy(model)
    params = train_added_rank_only(disposable, config["old_rank"])
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(8):
        torch.cuda.synchronize()
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss = (
            (
                engine.from_features(disposable, data["train"], slice(0, config["batch_size"]))
                - data["train"]["target"][: config["batch_size"]]
            )
            .square()
            .mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 3:
            times.append(time.monotonic() - tick)
    required = (
        float(np.mean(times))
        * math.ceil(config["train_rows"] / config["batch_size"])
        * config["epochs"]
        * 1.3
        + 90
    )
    admission = {
        "status": "PASS" if required < deadline - time.monotonic() else "NOT_ADMITTED",
        "required_seconds": required,
        "remaining_seconds": deadline - time.monotonic(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "horizon_cut": False,
    }
    atomic_json(ROOT / "admission.json", admission)
    del disposable, optimizer, params
    torch.cuda.empty_cache()
    if admission["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            {
                "status": "NOT_ADMITTED",
                "parity": parity,
                "admission": admission,
                "test_opened": False,
            },
        )
        return
    fit = engine.fit(model, data["train"], data["probe"], config, deadline)
    for name, value in before.items():
        actual = model.state_dict()[name].cpu()
        if name == "construct.project.1.right.weight":
            value, actual = value[: config["old_rank"]], actual[: config["old_rank"]]
        elif name == "construct.project.1.left.weight":
            value, actual = value[:, : config["old_rank"]], actual[:, : config["old_rank"]]
        if not torch.equal(value, actual):
            raise ValueError("existing folded weights changed: " + name)
    checkpoint = ROOT / "candidate.pt"
    save_model(
        checkpoint,
        model,
        grown_specs,
        folds,
        metadata,
        {"growth": growth, "fit": fit, "source_checkpoint_sha256": source_manifest["sha256"]},
    )
    model, _ = load_folded(checkpoint, sha256_file(checkpoint), "cuda:0")
    direct = input_outputs(model, parts["probe"], scaler, device).to(device)
    post_delta = (direct - engine.outputs(model, data["probe"])).abs()
    if float(post_delta.max()) >= 1e-4:
        raise ValueError("reloaded folded model cache mismatch")
    mu, _, y, _ = predict(model, val, scaler, device, 128)
    metric = measure(mu, y)
    save_predictions(ROOT / "validation_predictions.npz", mu, val)
    primary_path = str(Path(primary_manifest["checkpoint"]).parent / "validation_predictions.npz")
    refs = compare(
        mu,
        y,
        val,
        {
            "source_strict": (str(ROOT / "source_strict_validation.npz"), "mu"),
            "source_saved": (
                str(Path(source_manifest["checkpoint"]).parent / "validation_predictions.npz"),
                "mu",
            ),
            "primary_saved": (primary_path, "mu"),
            "malinois_saved": (config["malinois_validation"], "malinois"),
            "legacy_compact": (config["compact_validation"], "mu"),
        },
    )
    outcome = gates(metric, refs, fit["status"] == "COMPLETED" and fit["best_epoch"] > 0)
    improved = outcome["incremental_gate"] or outcome["cumulative_primary_gate"]
    atomic_json(
        ROOT / "report.json",
        {
            "status": "IMPROVED_RESEARCH_CANDIDATE"
            if improved
            else "NO_GO_RESEARCH"
            if fit["status"] == "COMPLETED"
            else "INCOMPLETE_NOT_COMPARABLE",
            "parameters": model.parameter_count,
            "growth": growth,
            "folding_parity": parity,
            "fit": fit,
            "validation": metric,
            "references": refs,
            "gates": outcome,
            "existing_folded_weights_unchanged": True,
            "postfit_cached_max_delta": float(post_delta.max()),
            "source_unchanged": sha256_file(source_manifest["checkpoint"])
            == source_manifest["sha256"],
            "strict_fp32_both": True,
            "test_opened": False,
            "test_inputs_read": False,
            "release": "NOT_READY",
            "output_hashes": {
                str(p): sha256_file(p)
                for p in ROOT.iterdir()
                if p.is_file() and p.name != "report.json"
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
        raise ValueError("preserve folding stage; no implicit overwrite/restart")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("completed predecessor required; no concurrent GPU benchmark")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("original allocation insufficient")
    source = json.loads(Path(config["source_manifest"]).read_text())
    if sha256_file(source["checkpoint"]) != source["sha256"]:
        raise ValueError("pinned source changed")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/models/lowrank_bn_fold.py",
        "src/minimol/reg_folded_runtime.py",
        "tests/unit/test_lowrank_bn_fold.py",
        "docs/Reg_Lowrank_Folding_Protocol.md",
        config["source_manifest"],
        config["primary_manifest"],
        config["teacher_manifest"],
        source["checkpoint"],
        config["malinois_validation"],
        config["compact_validation"],
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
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
            "authorization": "new user request for further model improvement; one bounded folding plus rank68 experiment",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            {
                "name": "fold_and_grow",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": config["stage_cap_seconds"] - 10,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
