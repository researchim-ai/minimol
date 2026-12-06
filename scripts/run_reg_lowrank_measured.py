#!/usr/bin/env python3
"""Matched full-train measured MAE vs MAE+.25MSE refinement, bounded GPU0 only."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.construct_conditioned_fit import measure, passes_guards
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.lowrank_measured_refine import fit, initialize, measured_loss
from minimol.training.reg_array_train import forward_batch
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_selective_finish import ci_delta

ROOT = Path("artifacts/reg_lowrank_measured_v1")
PARENT = Path("artifacts/reg_lowrank_improvements_v1")
CONFIG = Path("configs/evaluation/reg_lowrank_measured_v1.json")


def source_config(config):
    manifest = json.loads(Path(config["source_manifest"]).read_text())
    return dict(
        config,
        source=manifest["checkpoint"],
        source_sha256=manifest["sha256"],
        reference=manifest["validation"],
    ), manifest


def profile_case(config, arrays, batch_size):
    set_seed(config["seed"])
    device = torch.device("cuda:0")
    model, metadata = initialize(config, device)
    ema = EMAReg(model, 0.999 ** (batch_size / 128)).to(device).eval()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config["lr"], weight_decay=0
    )
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    loader = grouped_loader(
        arrays, scaler, batch_size=batch_size, shuffle=True, seed=config["seed"]
    )
    iterator = iter(loader)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(9):
        batch = move_batch(next(iterator), device)
        torch.cuda.synchronize()
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = measured_loss(forward_batch(ema.student, batch), batch, 0.25)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite measured profiling objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ema.student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.decay = 0.999 ** (len(batch["x"]) / 128)
        ema.update()
        torch.cuda.synchronize()
        if step >= 3:
            times.append(time.monotonic() - tick)
    return {
        "status": "PASS",
        "batch_size": batch_size,
        "updates_per_epoch": len(loader),
        "mean_update_seconds": float(np.mean(times)),
        "examples_per_second": batch_size / float(np.mean(times)),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def admit(cases, config, remaining):
    valid = [r for r in cases if r["status"] == "PASS" and r["peak_bytes"] <= 20 * 1024**3]
    if not valid:
        return {"status": "NOT_ADMITTED", "reason": "no finite memory-safe full-step profile"}
    selected = max(valid, key=lambda r: r["examples_per_second"])
    updates = selected["updates_per_epoch"] * config["epochs"] * len(config["arms"])
    required = updates * selected["mean_update_seconds"] * 1.3 + 270
    return {
        "status": "PASS" if required < remaining else "NOT_ADMITTED",
        "selected_batch_size": selected["batch_size"],
        "required_seconds": required,
        "remaining_seconds": remaining,
        "updates_all_arms": updates,
        "epochs_per_arm": config["epochs"],
        "horizon_cut": False,
        "cases": cases,
    }


def evaluate_exports(result, config, arrays, source_manifest):
    references = {
        "source": (str(Path(config["source"]).parent / "validation_predictions.npz"), "mu"),
        "malinois": (config["malinois_validation"], "malinois"),
        "legacy_compact": (config["compact_validation"], "mu"),
    }
    comparison = {}
    for name, export in result["exports"].items():
        comparison[name] = {}
        with np.load(export["predictions"]) as pred:
            if not np.array_equal(
                pred["sequence_hash"], arrays["validation"]["sequence_hash"]
            ) or not np.array_equal(pred["y"], arrays["validation"]["y"]):
                raise ValueError("export prediction identity mismatch")
            for label, (path, field) in references.items():
                with np.load(path) as ref:
                    if not np.array_equal(
                        ref["sequence_hash"], arrays["validation"]["sequence_hash"]
                    ) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
                        raise ValueError("reference identity mismatch: " + label)
                    metric = measure(torch.from_numpy(ref[field]), torch.from_numpy(ref["y"]))
                    comparison[name][label] = {
                        "metric": metric,
                        "candidate_minus_reference_CI95": ci_delta(
                            pred["mu"] - pred["y"], ref[field] - ref["y"], ref["locus_group"]
                        ),
                        "nonregression_guards": passes_guards(export["metric"], metric),
                    }
    if sha256_file(config["source"]) != source_manifest["sha256"]:
        raise ValueError("frozen source changed during refinement")
    return comparison


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    config, manifest = source_config(config)
    state = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + config["stage_cap_seconds"] - state["elapsed_seconds"] - 20
    torch.backends.cudnn.benchmark = True
    _, arrays = load_author_cache(config["cache"])
    if not (ROOT / "admission.json").exists():
        cases = []
        for batch_size in config["batch_candidates"]:
            try:
                case = profile_case(config, arrays["train"], batch_size)
            except torch.cuda.OutOfMemoryError:
                case = {"status": "OOM", "batch_size": batch_size}
            cases.append(case)
            torch.cuda.empty_cache()
        admission = admit(cases, config, deadline - time.monotonic())
        atomic_json(ROOT / "admission.json", admission)
    else:
        admission = json.loads((ROOT / "admission.json").read_text())
    if admission["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            {"status": "NOT_ADMITTED", "admission": admission, "test_opened": False},
        )
        return
    config["batch_size"] = admission["selected_batch_size"]
    atomic_json(ROOT / "training_config.json", config)
    results, comparisons = {}, {}
    for arm in config["arms"]:
        result = fit(config, arm, arrays, ROOT / arm["name"], deadline)
        results[arm["name"]] = result
        if result["status"] != "COMPLETED":
            atomic_json(
                ROOT / "report.json",
                {
                    "status": "INCOMPLETE_NOT_COMPARABLE",
                    "arms": results,
                    "test_opened": False,
                    "automatic_follow_on": False,
                },
            )
            raise TimeoutError(
                "full matched horizon incomplete; preserve state, no implicit restart"
            )
        comparisons[arm["name"]] = evaluate_exports(result, config, arrays, manifest)
    # Predeclared comparisons expose ALL arms/epochs; no threshold changes after fit.
    atomic_json(
        ROOT / "report.json",
        {
            "status": "COMPLETED_MATCHED_MEASURED",
            "arms": results,
            "comparisons": comparisons,
            "parameters": manifest["parameters"],
            "source_sha256": manifest["sha256"],
            "source_unchanged": sha256_file(config["source"]) == manifest["sha256"],
            "test_opened": False,
            "test_inputs_read": False,
            "release": "NOT_READY",
            "automatic_follow_on": False,
            "output_hashes": {
                str(p): sha256_file(p)
                for p in ROOT.rglob("*")
                if p.is_file()
                and not p.is_relative_to(ROOT / "execution")
                and p != ROOT / "report.json"
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        worker(config)
        return
    if args.resume:
        run_stage(ROOT / "execution_plan.json", resume=True)
        return
    if ROOT.exists():
        raise ValueError("preserve previous stage; explicit unchanged-budget resume only")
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
    expanded, manifest = source_config(config)
    if sha256_file(expanded["source"]) != manifest["sha256"]:
        raise ValueError("pinned source changed")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/training/lowrank_measured_refine.py",
        "src/minimol/reg_lowrank_runtime.py",
        "tests/unit/test_lowrank_measured_refine.py",
        "docs/Reg_Lowrank_Measured_Protocol.md",
        config["source_manifest"],
        expanded["source"],
        config["malinois_validation"],
        config["compact_validation"],
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    inputs = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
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
            "authorization": "user requests maximal further improvements after frozen compression success",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=inputs,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            {
                "name": "measured_refinement",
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
