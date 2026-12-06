#!/usr/bin/env python3
"""One bounded intermediate-encoder rank-capacity experiment after projection NO_GO."""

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

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.reg_folded_runtime import load_folded
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training import lowrank_branch_fit as engine
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.lowrank_output_search import repair_indices
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path("artifacts/reg_lowrank_branch_v1")
PARENT = Path("artifacts/reg_lowrank_fold_v1")
CONFIG = Path("configs/evaluation/reg_lowrank_branch_v1.json")


def helpers():
    spec = importlib.util.spec_from_file_location(
        "frozen_fold_helpers", "scripts/run_reg_lowrank_fold.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile_case(model, data, config, batch_size):
    disposable = copy.deepcopy(model)
    params = engine.train_added_only(disposable, config["layer"], config["old_rank"])
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(8):
        torch.cuda.synchronize()
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss = (
            (
                engine.from_features(disposable, data, slice(0, batch_size), config["block_index"])
                - data["target"][:batch_size]
            )
            .square()
            .mean()
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite cached branch profile")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 3:
            times.append(time.monotonic() - tick)
    return {
        "status": "PASS",
        "batch_size": batch_size,
        "mean_update_seconds": float(np.mean(times)),
        "examples_per_second": batch_size / float(np.mean(times)),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def admission(cases, config, remaining):
    passing = [c for c in cases if c["status"] == "PASS" and c["peak_bytes"] <= 20 * 1024**3]
    if not passing:
        return {"status": "NOT_ADMITTED", "reason": "no memory-safe cached profile", "cases": cases}
    chosen = max(passing, key=lambda c: c["examples_per_second"])
    updates = math.ceil(config["train_rows"] / chosen["batch_size"]) * config["epochs"]
    required = chosen["mean_update_seconds"] * updates * 1.3 + 90
    return {
        "status": "PASS" if required < remaining else "NOT_ADMITTED",
        "batch_size": chosen["batch_size"],
        "required_seconds": required,
        "remaining_seconds": remaining,
        "updates": updates,
        "horizon_cut": False,
        "cases": cases,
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
    h = helpers()
    manifest = json.loads(Path(config["source_manifest"]).read_text())
    primary = json.loads(Path(config["primary_manifest"]).read_text())
    source, metadata = load_folded(manifest["checkpoint"], manifest["sha256"])
    teacher, _ = load_ensemble(config["teacher_manifest"])
    model, growth = engine.grow_branch(
        source,
        teacher.get_submodule(config["layer"]).weight,
        config["layer"],
        config["extra_rank"],
        config["parameter_cap"],
    )
    if growth["old_rank"] != config["old_rank"]:
        raise ValueError("pinned encoder rank changed")
    if sha256_file(manifest["checkpoint"]) != manifest["sha256"]:
        raise ValueError("source changed")
    blob = torch.load(manifest["checkpoint"], map_location="cpu", weights_only=False)
    specs = copy.deepcopy(blob["specs"])
    for spec in specs:
        if spec["name"] == config["layer"]:
            spec["rank"] = growth["new_rank"]
    device = torch.device("cuda:0")
    source, model, teacher = [m.to(device).eval() for m in [source, model, teacher]]
    cache_bytes = (config["train_rows"] + config["probe_rows"]) * 432 * 200 * 4
    free, _ = torch.cuda.mem_get_info()
    if free < cache_bytes + 7 * 1024**3:
        atomic_json(
            ROOT / "report.json",
            {
                "status": "NOT_ADMITTED_MEMORY",
                "cache_estimated_bytes": cache_bytes,
                "free_bytes": free,
                "training_performed": False,
                "test_opened": False,
            },
        )
        return
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    _, arrays = load_author_cache(config["cache"])
    order = np.argsort(arrays["train"]["sequence_hash"], kind="stable")
    ids = repair_indices(order, wide_rows=config["train_rows"], probe_rows=config["probe_rows"])
    parts = {
        "train": {k: v[ids["wide"]] for k, v in arrays["train"].items()},
        "probe": {k: v[ids["probe"]] for k, v in arrays["train"].items()},
    }
    data = {}
    for name, part in parts.items():
        data[name] = engine.extract(
            model, part, scaler, device, config["block_index"], deadline - 90
        )
        data[name]["target"] = h.input_outputs(teacher, part, scaler, device).to(device)
    direct_source = h.input_outputs(source, parts["probe"], scaler, device).to(device)
    zero_delta = (direct_source - data["probe"]["initial_mu"]).abs()
    cached_delta = (
        engine.outputs(model, data["probe"], config["block_index"]) - data["probe"]["initial_mu"]
    ).abs()
    if float(zero_delta.max()) >= 1e-4 or float(cached_delta.max()) >= 1e-4:
        raise ValueError("zero branch growth or full remaining encoder cache parity failed")
    atomic_json(
        ROOT / "initial_parity.json",
        {
            "growth": growth,
            "zero_max_delta": float(zero_delta.max()),
            "cached_max_delta": float(cached_delta.max()),
            "train_rows": config["train_rows"],
            "probe_rows": config["probe_rows"],
            "cache_bytes_estimate": cache_bytes,
            "cache_persisted": False,
        },
    )
    del source, teacher, blob
    torch.cuda.empty_cache()
    cases = []
    for batch_size in config["batch_candidates"]:
        try:
            case = profile_case(model, data["train"], config, batch_size)
        except torch.cuda.OutOfMemoryError:
            case = {"status": "OOM", "batch_size": batch_size}
        cases.append(case)
        torch.cuda.empty_cache()
    admitted = admission(cases, config, deadline - time.monotonic())
    atomic_json(ROOT / "admission.json", admitted)
    if admitted["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            {"status": "NOT_ADMITTED", "admission": admitted, "test_opened": False},
        )
        return
    config = dict(config, batch_size=admitted["batch_size"])
    atomic_json(ROOT / "training_config.json", config)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    fit = engine.fit(model, data["train"], data["probe"], config, deadline)
    for name, value in before.items():
        actual = model.state_dict()[name].cpu()
        if name == config["layer"] + ".right.weight":
            value, actual = value[: config["old_rank"]], actual[: config["old_rank"]]
        elif name == config["layer"] + ".left.weight":
            value, actual = value[:, : config["old_rank"]], actual[:, : config["old_rank"]]
        if not torch.equal(value, actual):
            raise ValueError("original frozen weights changed: " + name)
    checkpoint = ROOT / "candidate.pt"
    if sha256_file(manifest["checkpoint"]) != manifest["sha256"]:
        raise ValueError("source changed before structural-spec deserialization")
    source_blob = torch.load(manifest["checkpoint"], map_location="cpu", weights_only=False)
    h.save_model(
        checkpoint,
        model,
        specs,
        source_blob["folds"],
        metadata,
        {"encoder_branch": growth, "fit": fit, "source_checkpoint_sha256": manifest["sha256"]},
    )
    model, _ = load_folded(checkpoint, sha256_file(checkpoint), "cuda:0")
    direct = h.input_outputs(model, parts["probe"], scaler, device).to(device)
    post_delta = (
        direct - engine.outputs(model, data["probe"], config["block_index"], config["batch_size"])
    ).abs()
    if float(post_delta.max()) >= 1e-4:
        raise ValueError("reloaded branch cache/real-DNA inference differs")
    mu, _, y, _ = predict(model, arrays["validation"], scaler, device, 128)
    metric = h.measure(mu, y)
    h.save_predictions(ROOT / "validation_predictions.npz", mu, arrays["validation"])
    refs = h.compare(
        mu,
        y,
        arrays["validation"],
        {
            "source_strict": (manifest["validation_predictions"], "mu"),
            "primary_saved": (
                str(Path(primary["checkpoint"]).parent / "validation_predictions.npz"),
                "mu",
            ),
            "malinois_saved": (config["malinois_validation"], "malinois"),
            "legacy_compact": (config["compact_validation"], "mu"),
            "discarded_rank68": (str(PARENT / "validation_predictions.npz"), "mu"),
        },
    )
    result = h.gates(metric, refs, fit["status"] == "COMPLETED" and fit["best_epoch"] > 0)
    improved = result["incremental_gate"] or result["cumulative_primary_gate"]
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
            "fit": fit,
            "validation": metric,
            "references": refs,
            "gates": result,
            "original_weights_unchanged": True,
            "postfit_cache_max_delta": float(post_delta.max()),
            "strict_fp32_both": True,
            "source_unchanged": sha256_file(manifest["checkpoint"]) == manifest["sha256"],
            "test_opened": False,
            "test_inputs_read": False,
            "release": "NOT_READY",
            "automatic_follow_on": False,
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
        raise ValueError("preserve branch stage; no implicit restart")
    parent, status = verify_receipts(PARENT)
    report = json.loads((PARENT / "report.json").read_text())
    if status["status"] != "completed" or report["status"] != "NO_GO_RESEARCH":
        raise ValueError("one encoder fallback only after completed projection NO_GO")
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
        "src/minimol/training/lowrank_branch_fit.py",
        "tests/unit/test_lowrank_branch_fit.py",
        "docs/Reg_Lowrank_Branch_Protocol.md",
        config["source_manifest"],
        source["checkpoint"],
        source["validation_predictions"],
        config["primary_manifest"],
        config["teacher_manifest"],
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
            "authorization": "user further improvement; one encoder-capacity fallback after projection saturation, no rank sweep",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            {
                "name": "encoder_branch_growth",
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
