#!/usr/bin/env python3
"""Fresh fixed-mixture versus published-component comparison on reused public test."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import (
    event_calibration,
    event_metrics,
    paired_interval,
    regression_metrics,
    win_summary,
)
from minimol.reg_dual_runtime import load_dual
from minimol.reg_folded_runtime import load_folded
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import (
    frame_arrays,
    load_author_cache,
    load_public_frame,
)

ROOT = Path("artifacts/reg_dual_public_benchmark_v1")
PARENT = Path("artifacts/reg_dual_full_v1")
CONFIG = Path("configs/evaluation/reg_dual_public_benchmark_v1.json")


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    manifest, arrays = load_author_cache(config["cache"])
    for path, digest in manifest["source_hashes"].items():
        if sha256_file(path) != digest:
            raise ValueError("public source changed")
    frame, counts = load_public_frame("data/raw/malinois", "test")
    test = frame_arrays(frame)
    with np.load(config["test_reference"]) as ref:
        if (
            not np.array_equal(ref["sequence_hash"], test["sequence_hash"])
            or not np.array_equal(ref["y"], test["y"].astype(np.float32))
            or not bool(ref["mask"].all())
        ):
            raise ValueError("historical public test row identity changed")
        test["locus_group"] = ref["locus_group"].copy()
        cached = ref["mu"].astype(float)
    for split in ["train", "validation"]:
        if set(test["sequence_hash"]) & set(arrays[split]["sequence_hash"]):
            raise ValueError("exact public split sequence overlap")
    model, meta = load_dual(config["teacher_manifest"], device=device)
    # Scaler does not transform point outputs or raw assay targets.
    scaler = LabelScaler().fit(arrays["train"]["y"], arrays["train"]["mask"])
    models = {"mixture": model, "malinois": model.published}
    parent_report = json.loads((PARENT / "report.json").read_text())
    student_eligible = config["include_student_if_all_validation_gates_pass"] and all(
        parent_report["gates"].values()
    )
    if student_eligible:
        digest = parent_report["output_hashes"][config["student_checkpoint"]]
        student, _ = load_folded(config["student_checkpoint"], digest, device)
        models["student"] = student
    metrics, rows, calibrations, files = {}, {}, {}, []
    for name in models:
        with np.load(config["validation_" + name]) as ref:
            if not np.array_equal(
                ref["sequence_hash"], arrays["validation"]["sequence_hash"]
            ) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
                raise ValueError("calibration validation row identity changed")
            calibrations[name] = event_calibration(ref["mu"], ref["y"])
    for name, network in models.items():
        atomic_json(ROOT / "progress.json", dict(phase="test_inference", model=name))
        mu, _, y, mask = predict(network, test, scaler, device, config["batch_size"])
        if not bool(mask.all()) or not np.array_equal(y.numpy(), test["y"].astype(np.float32)):
            raise ValueError("test observation mismatch")
        values = mu.numpy().astype(float)
        if name == "malinois":
            drift = float(np.abs(values - cached).mean())
            if drift > 0.001:
                raise ValueError("fresh published predictions differ from historical cache")
        reg = regression_metrics(values, test["y"])
        events, brier, nll = event_metrics(values, test["y"], calibrations[name])
        metrics[name] = dict(regression=reg, events=events)
        rows[name] = dict(
            mae=np.abs(values - test["y"]).mean(1),
            mse=np.square(values - test["y"]).mean(1),
            brier=brier,
            nll=nll,
        )
        path = ROOT / f"test_{name}.npz"
        np.savez_compressed(
            path,
            mu=values,
            y=test["y"],
            sequence_hash=test["sequence_hash"],
            locus_group=test["locus_group"],
        )
        files.append(path)
    a, b = metrics["mixture"]["regression"], metrics["malinois"]["regression"]
    wins = win_summary(a, b)
    wins["events"] = {
        key: metrics["mixture"]["events"][key] < metrics["malinois"]["events"][key]
        for key in ["brier", "nll", "ece_10_equal_width_bins"]
    }
    wins["strictly_better_on_all_listed_metrics"] = wins[
        "strictly_better_on_all_listed_regression_metrics"
    ] and all(wins["events"].values())
    intervals = {
        name: {
            key: paired_interval(rows[name][key], rows["malinois"][key], test["locus_group"])
            for key in rows[name]
        }
        for name in metrics
        if name != "malinois"
    }
    atomic_json(
        ROOT / "report.json",
        dict(
            status="COMPLETED_FIXED_BENCHMARK",
            rows=len(test["y"]),
            test_counts=counts,
            models=metrics,
            parameters={
                name: sum(p.numel() for p in network.parameters())
                for name, network in models.items()
            },
            forward_views={
                name: {"mixture": 5, "malinois": 2, "student": 3}[name] for name in models
            },
            student_eligible_from_validation=student_eligible,
            comparisons_vs_malinois={
                name: win_summary(values["regression"], b)
                for name, values in metrics.items()
                if name != "malinois"
            },
            paired_intervals_by_candidate=intervals,
            blend=[0.5, 0.5],
            published_model_in_mixture=True,
            wins=wins,
            relative_mae_improvement_percent=100 * (1 - a["macro_mae"] / b["macro_mae"]),
            paired_intervals=intervals["mixture"],
            fresh_malinois_mean_delta_vs_cache=drift,
            calibration="same residual-sigma/scalar-temperature fit only on full development validation",
            scope="previously inspected public test; no independent holdout or universal superiority claim",
            runtime=dict(
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0),
                batch_size=config["batch_size"],
                fp32=True,
                cudnn_tf32=False,
                matmul_tf32=False,
            ),
            weights_fitted=False,
            model_or_alpha_selected_on_test=False,
            public_test_previously_used=True,
            release="NOT_READY",
            license_status=meta["license_status"],
            output_hashes={str(p): sha256_file(p) for p in files},
        ),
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
        raise ValueError("preserve existing benchmark; explicit resume only")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("completed verified full-data stage required")
    report = json.loads((PARENT / "report.json").read_text())
    if report["status"] not in {"NO_GO_RESEARCH", "IMPROVED_RESEARCH_CANDIDATE"}:
        raise ValueError("completed full horizon and teacher validation required")
    if not all(sha256_file(p) == h for p, h in report["output_hashes"].items()):
        raise ValueError("parent nested outputs changed")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("remaining original allocation insufficient")
    files = [
        __file__,
        str(CONFIG),
        "docs/Reg_Dual_Public_Benchmark_Protocol.md",
        config["validation_mixture"],
        config["validation_malinois"],
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    if config["include_student_if_all_validation_gates_pass"] and all(report["gates"].values()):
        files += [config["student_checkpoint"], config["validation_student"]]
    hashes = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(
        ROOT / "budget_ledger.json",
        dict(
            new_allocation_seconds=0,
            budget_reset=False,
            remaining_original_allocation_seconds=remaining,
            parent_elapsed_charged_seconds=status["elapsed_seconds"],
            stage_cap_seconds=config["stage_cap_seconds"],
            gpu="0",
            authorization=config["authorization"],
        ),
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            dict(
                name="fixed_dual_test",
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
