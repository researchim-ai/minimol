#!/usr/bin/env python3
"""One final cached joint-readout fallback, preserving the frozen recipe."""

import argparse
import importlib.util
import json
from pathlib import Path

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training import lowrank_dual_joint as engine
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path("artifacts/reg_dual_joint_v1")
PARENT = Path("artifacts/reg_dual_tail_v1")
CONFIG = Path("configs/evaluation/reg_dual_joint_v1.json")


def worker(config):
    spec = importlib.util.spec_from_file_location(
        "isolated_joint_runner", "scripts/run_reg_dual_tail_v1.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.ROOT = ROOT
    runner.engine = engine
    runner.cache_engine = engine
    helpers = runner.helpers()
    save_model = helpers.save_model

    def save_joint(path, model, specs, folds, metadata, details):
        details = dict(
            details,
            recipe="fixed_dual_teacher_joint_readout_and_encoder_tail",
            trainable_construct="project[1:] and heads; convolution prefix frozen",
        )
        return save_model(path, model, specs, folds, metadata, details)

    helpers.save_model = save_joint
    runner.helpers = lambda: helpers
    runner.worker(config)
    report = json.loads((ROOT / "report.json").read_text())
    report.update(
        recipe="fixed_dual_teacher_joint_readout_and_encoder_tail",
        trainable_construct="project[1:] and heads; convolution prefix frozen",
        final_fallback_in_series=True,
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
        raise ValueError("preserve existing run; explicit resume only")
    parent, status = verify_receipts(PARENT)
    report = json.loads((PARENT / "report.json").read_text())
    if status["status"] != "completed" or report["status"] != "NO_GO_RESEARCH":
        raise ValueError("one final joint fallback after completed tail failure only")
    for p, digest in report["output_hashes"].items():
        if sha256_file(p) != digest:
            raise ValueError("parent output changed")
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
        "docs/Reg_Dual_Joint_Protocol.md",
        "src/minimol/training/lowrank_dual_joint.py",
        "tests/unit/test_lowrank_dual_joint.py",
        "scripts/run_reg_dual_tail_v1.py",
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    hashes = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(
        ROOT / "budget_ledger.json",
        dict(
            new_allocation_seconds=0,
            budget_reset=False,
            remaining_original_allocation_seconds=remaining,
            parent_elapsed_charged_seconds=status["elapsed_seconds"],
            short_cap_seconds=config["stage_cap_seconds"],
            gpu="0",
            automatic_follow_on=False,
            authorization="user maximal compact improvement; final jointly trainable readouts, no test labels",
        ),
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            dict(
                name="dual_joint",
                argv=[".venv/bin/python", __file__, "--worker"],
                timeout_seconds=config["stage_cap_seconds"] - 10,
                expected_outputs=[str(ROOT / "report.json")],
            )
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
