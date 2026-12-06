#!/usr/bin/env python3
"""Recover report packing; reuse completed MSE, run L1KL within original remaining cap."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path("artifacts/reg_construct_loss_pair_recovery_v1")
PARENT = Path("artifacts/reg_construct_loss_pair_v1")
PREVIOUS = Path("artifacts/reg_construct_teacher_regression_v1")
CONTROL = Path("artifacts/reg_construct_own_distill_v2/supervised")
CONFIG = Path("configs/evaluation/reg_construct_loss_pair_recovery_v1.json")


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    from minimol.training.construct_loss_finish import refine
    from minimol.training.reg_author_split_data import load_author_cache
    from minimol.training.reg_selective_finish import ci_delta

    state = json.loads((ROOT / "execution/status.json").read_text())
    cap = json.loads((ROOT / "budget_ledger.json").read_text())["short_cap_seconds"]
    deadline = time.monotonic() + cap - state["elapsed_seconds"] - 15
    torch.backends.cudnn.benchmark = True
    _, arrays = load_author_cache(config["cache"])
    old_config = json.loads(
        Path("configs/evaluation/reg_construct_own_distill_v2.json").read_text()
    )
    for name in ["source", "seed", "epochs", "batch_size", "precision", "lr", "patience", "cache"]:
        if config[name] != old_config[name]:
            raise ValueError("historical supervised recipe mismatch: " + name)
    reference = json.loads(Path("artifacts/reg_construct_own_distill_v2/teacher.json").read_text())[
        "reference"
    ]
    control = json.loads((CONTROL / "report.json").read_text())
    previous = json.loads((PREVIOUS / "report.json").read_text())["previous_weak_distillation"]
    speed = json.loads(Path("artifacts/reg_construct_speed_v1/report.json").read_text())
    rate = next(
        r["examples_per_second"]
        for r in speed["cases"]
        if r["status"] == "PASS" and r["batch_size"] == 512 and r["precision"] == "bf16"
    )
    # The completed same-size/batch/precision three-epoch predecessor includes
    # teacher diagnostics that these arms omit. Use both measured end-to-end
    # time and the independent throughput profile, with explicit margins.
    predecessor = json.loads((PREVIOUS / "execution/status.json").read_text())
    empirical = len(config["objectives"]) * predecessor["elapsed_seconds"] * 1.15 + 30
    profiled = (
        len(config["objectives"]) * config["epochs"] * len(arrays["train"]["y"]) / rate * 1.2 + 120
    )
    required = max(empirical, profiled)
    admitted = required < deadline - time.monotonic()
    atomic_json(
        ROOT / "admission.json",
        {
            "status": "PASS" if admitted else "NOT_ADMITTED",
            "required_seconds": required,
            "empirical_projection_seconds": empirical,
            "throughput_projection_seconds": profiled,
            "remaining_stage_seconds": deadline - time.monotonic(),
            "horizon_cut": False,
        },
    )
    if not admitted:
        atomic_json(ROOT / "report.json", {"status": "NOT_ADMITTED", "test_opened": False})
        return
    mse = json.loads((PARENT / "measured_mse/report.json").read_text())
    if mse["reason"] != "max_epochs" or mse["steps"] != control["steps"]:
        raise ValueError("completed fixed-horizon MSE required")
    results = {
        "measured_mse": {
            "fit": mse,
            "status": "NO_GO_PILOT",
            "scope": "preserved fully completed MSE arm; last MAE worse than starting checkpoint",
            "source": str(PARENT / "measured_mse/report.json"),
        }
    }
    for kind in config["objectives"]:
        arm = dict(config, objective=kind, reference=reference)
        report = refine(arm, arrays, ROOT / kind, deadline)
        with (
            np.load(ROOT / kind / "validation_predictions.npz") as a,
            np.load(CONTROL / "validation_predictions.npz") as b,
        ):
            for name in ["y", "sequence_hash", "locus_group"]:
                if not np.array_equal(a[name], b[name]):
                    raise ValueError("historical control order mismatch")
            ci = ci_delta(a["mu"] - a["y"], b["mu"] - b["y"], a["locus_group"])
        metric = report["best"]
        complete = (
            report["epochs"] == config["epochs"]
            and report["steps"] == control["steps"]
            and report["reason"] == "max_epochs"
        )
        promising = (
            complete
            and metric["mae"] <= min(control["best"]["mae"], previous["mae"]) * 0.9975
            and ci[1] < 0
            and all(
                a <= b * 1.005
                for a, b in zip(
                    metric["per_cell_mae"], control["best"]["per_cell_mae"], strict=True
                )
            )
            and all(
                metric["strata_mae"][s] <= control["best"]["strata_mae"][s] * 1.005
                for s in ["weak", "moderate", "strong"]
            )
        )
        results[kind] = {
            "fit": report,
            "status": "PROMISING_PILOT"
            if promising
            else "NO_GO_PILOT"
            if complete
            else "INCOMPLETE_NOT_COMPARABLE",
            "candidate_minus_historical_L1_control_group_CI95": ci,
        }
        atomic_json(ROOT / "progress.json", {"arms": results, "test_opened": False})
        if not complete:
            break
    complete = len(results) == len(config["objectives"]) + 1 and all(
        r["fit"]["reason"] == "max_epochs" for r in results.values()
    )
    atomic_json(
        ROOT / "report.json",
        {
            "status": "COMPLETED_LOSS_COMPARISON" if complete else "INCOMPLETE_NOT_COMPARABLE",
            "arms": results,
            "parameters": 1884227,
            "recovery_reuses_MSE_without_retraining": True,
            "previous_failed_stage_elapsed_seconds": json.loads(
                (PARENT / "execution/status.json").read_text()
            )["elapsed_seconds"],
            "historical_L1_control": control["best"],
            "previous_weak_KD": previous,
            "control_scope": "historical matched L1 refinement; two new loss arms share init/seed/data/optimizer/steps",
            "test_opened": False,
            "test_metrics_used_for_selection": False,
            "release": "NOT_READY",
            "automatic_follow_on": False,
            "output_hashes": {
                str(p): sha256_file(p)
                for kind in config["objectives"]
                for p in (ROOT / kind).rglob("*")
                if p.is_file()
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
        raise ValueError("preserve previous run; explicit --resume required")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "failed":
        raise ValueError("verified failed report-packing predecessor required")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    cap = 1200 - status["elapsed_seconds"]
    if remaining < cap or cap < 600:
        raise ValueError("original allocation exhausted")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/training/construct_loss_finish.py",
        "src/minimol/training/construct_loss_objectives.py",
        "tests/unit/test_construct_loss_pair.py",
        "tests/unit/test_construct_loss_recovery.py",
        "docs/Reg_Compact_Loss_Comparison.md",
        "docs/Reg_Compact_Loss_Recovery.md",
        str(PREVIOUS / "report.json"),
        str(PARENT / "measured_mse/report.json"),
        str(PARENT / "measured_mse/candidate.pt"),
        str(PARENT / "measured_mse/validation_predictions.npz"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
        "src/minimol/training/reg_assay_objectives.py",
    ]
    inputs = dict(parent.input_hashes) | {str(Path(p)): sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(
        ROOT / "budget_ledger.json",
        {
            "new_allocation_seconds": 0,
            "short_cap_seconds": cap,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "remaining_original_allocation_seconds": remaining,
            "gpu": "0",
            "budget_reset": False,
            "automatic_follow_on": False,
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=inputs,
        max_wall_seconds=cap,
        jobs=[
            {
                "name": "loss_pair",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": cap - 15,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
