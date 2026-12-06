#!/usr/bin/env python3
"""Single full measured candidate, reusing the verified preprofile and charged cap."""

import argparse
import importlib.util
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path("artifacts/reg_lowrank_measured_v2")
PARENT = Path("artifacts/reg_lowrank_measured_v1")
CONFIG = Path("configs/evaluation/reg_lowrank_measured_v2.json")
INITIAL_CONFIG = Path("configs/evaluation/reg_lowrank_measured_v1.json")


def previous_runner():
    spec = importlib.util.spec_from_file_location(
        "original_measured_runner", "scripts/run_reg_lowrank_measured.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_scope(config, previous):
    for key, value in previous.items():
        if key not in {"arms", "stage_cap_seconds"} and config[key] != value:
            raise ValueError("only arm scope/cap may change; preserve full recipe/horizon")
    if config["arms"] != [{"name": "measured_balanced", "mse_weight": 0.25}]:
        raise ValueError("one declared measured balanced arm required")


def worker(config):
    validate_scope(config, json.loads(INITIAL_CONFIG.read_text()))
    old = previous_runner()
    old.ROOT = ROOT
    if not (ROOT / "admission.json").exists():
        status = json.loads((ROOT / "execution/status.json").read_text())
        remaining = config["stage_cap_seconds"] - status["elapsed_seconds"] - 20
        cases = json.loads((PARENT / "admission.json").read_text())["cases"]
        admission = old.admit(cases, config, remaining)
        admission["profile_reused"] = True
        admission["preprofile_sha256"] = sha256_file(PARENT / "admission.json")
        atomic_json(ROOT / "admission.json", admission)
    old.worker(config)
    report = json.loads((ROOT / "report.json").read_text())
    if report["status"] == "COMPLETED_MATCHED_MEASURED":
        report["status"] = "COMPLETED_SINGLE_MEASURED"
    report["scientific_scope"] = (
        "single full measured continuation vs frozen source; no MAE-only control or isolated MSE attribution"
    )
    atomic_json(ROOT / "report.json", report)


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
        raise ValueError("preserve stage; explicit unchanged-budget resume only")
    parent, status = verify_receipts(PARENT)
    if (
        status["status"] != "completed"
        or json.loads((PARENT / "report.json").read_text())["status"] != "NOT_ADMITTED"
    ):
        raise ValueError("completed preprofile-only NOT_ADMITTED parent required")
    validate_scope(config, json.loads(INITIAL_CONFIG.read_text()))
    if abs(config["stage_cap_seconds"] + status["elapsed_seconds"] - 1500) > 1e-6:
        raise ValueError("preprofile must be charged inside cumulative25min cap")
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
        "tests/unit/test_lowrank_measured_execution_v2.py",
        "docs/Reg_Lowrank_Measured_Execution_v2.md",
        str(PARENT / "admission.json"),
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
            "preprofile_elapsed_charged_seconds": status["elapsed_seconds"],
            "cumulative_trial_cap_seconds": 1500,
            "budget_reset": False,
            "gpu": "0",
            "automatic_follow_on": False,
            "authorization": "user requests maximal continuation; prioritize one full candidate, retain horizon and charge preprofile",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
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
