#!/usr/bin/env python3
"""Fixed user-authorized comparison; never fits weights or selects on test."""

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
from minimol.models.reg_published_malinois import PublishedMalinois
from minimol.reg_folded_runtime import load_folded
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import (
    frame_arrays,
    load_author_cache,
    load_public_frame,
)

ROOT = Path("artifacts/reg_encoder_mix20_benchmark_v1")
PARENT = Path("artifacts/reg_lowrank_branch_v1")
CONFIG = Path("configs/evaluation/reg_encoder_mix20_benchmark_v1.json")


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    source = json.loads(Path(config["candidate_manifest"]).read_text())
    if sha256_file(config["malinois_checkpoint"]) != config["malinois_sha256"]:
        raise ValueError("published Malinois checkpoint changed")
    manifest, arrays = load_author_cache(config["cache"])
    for path, digest in manifest["source_hashes"].items():
        if sha256_file(path) != digest:
            raise ValueError("public raw source changed")
    frame, counts = load_public_frame("data/raw/malinois", "test")
    test = frame_arrays(frame)
    with np.load(config["test_reference"]) as ref:
        if not (
            np.array_equal(ref["sequence_hash"], test["sequence_hash"])
            and np.array_equal(ref["y"], test["y"].astype(np.float32))
            and bool(ref["mask"].all())
        ):
            raise ValueError("historical public test identities/targets differ")
        test["locus_group"] = ref["locus_group"].copy()
        cached_test = ref["mu"].astype(float)
    for split in ["train", "validation"]:
        if set(test["sequence_hash"]) & set(arrays[split]["sequence_hash"]):
            raise ValueError("exact held-out sequence overlap")
    candidate, metadata = load_folded(source["checkpoint"], source["sha256"], device)
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    malinois = PublishedMalinois().to(device).eval()
    models = {"candidate": candidate, "malinois": malinois}
    predictions = {name: {} for name in models}
    output_hashes = {}
    for split, ar in [("validation", arrays["validation"]), ("test", test)]:
        for name, model in models.items():
            atomic_json(
                ROOT / "progress.json", {"phase": "inference", "split": split, "model": name}
            )
            mu, _, y, mask = predict(model, ar, scaler, device, config["batch_size"])
            if not bool(mask.all()) or not np.array_equal(y.numpy(), ar["y"].astype(np.float32)):
                raise ValueError("target/mask mismatch")
            values = mu.numpy().astype(float)
            if not np.isfinite(values).all():
                raise ValueError("nonfinite prediction")
            predictions[name][split] = values
            path = ROOT / f"{split}_{name}.npz"
            np.savez_compressed(
                path,
                mu=values,
                y=ar["y"],
                mask=ar["mask"],
                sequence_hash=ar["sequence_hash"],
                locus_group=ar["locus_group"],
            )
            output_hashes[str(path)] = sha256_file(path)
    drift = float(np.abs(predictions["malinois"]["test"] - cached_test).mean())
    if drift > 0.001:
        raise ValueError("fresh published prediction differs from historical reference")
    calibrations = {
        name: event_calibration(p["validation"], arrays["validation"]["y"])
        for name, p in predictions.items()
    }
    result = {
        "status": "COMPLETED_FIXED_BENCHMARK",
        "weights_fitted": False,
        "candidate_selected_on_test": False,
        "test_previously_inspected": True,
        "scope": "same public author splits and QC; exploratory reused test, not independent holdout",
        "test_counts": counts,
        "malinois_mean_test_delta_vs_cached": drift,
        "calibration": "residual sigma and scalar temperature fit on validation only, frozen for test",
        "runtime": {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "fp32": True,
            "cudnn_tf32": False,
            "matmul_tf32": False,
            "batch_size": config["batch_size"],
        },
        "models": {
            name: {
                "parameters": sum(p.numel() for p in model.parameters()),
                "checkpoint_sha256": source["sha256"]
                if name == "candidate"
                else config["malinois_sha256"],
            }
            for name, model in models.items()
        },
        "splits": {},
        "output_hashes": output_hashes,
        "release": "NOT_READY",
        "license_status": "LOCAL_USE",
    }
    for split, ar in [("validation", arrays["validation"]), ("test", test)]:
        y = ar["y"].astype(float)
        metrics, rows = {}, {}
        for name, values in predictions.items():
            mu = values[split]
            events, brier, nll = event_metrics(mu, y, calibrations[name])
            metrics[name] = {"regression": regression_metrics(mu, y), "events": events}
            rows[name] = {
                "mae": np.abs(mu - y).mean(1),
                "mse": ((mu - y) ** 2).mean(1),
                "brier": brier,
                "nll": nll,
            }
        a, b = [metrics[name]["regression"] for name in ["candidate", "malinois"]]
        result["splits"][split] = {
            "rows": len(y),
            "models": metrics,
            "wins": win_summary(a, b),
            "relative_mae_improvement_percent": 100 * (1 - a["macro_mae"] / b["macro_mae"]),
            "paired_intervals": {
                key: paired_interval(
                    rows["candidate"][key], rows["malinois"][key], ar["locus_group"]
                )
                for key in ["mae", "mse", "brier", "nll"]
            },
        }
    atomic_json(ROOT / "report.json", result)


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
        raise ValueError("preserve existing comparison; explicit resume only")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("completed verified candidate stage required")
    report = json.loads((PARENT / "report.json").read_text())
    for path, digest in report.get("output_hashes", {}).items():
        if sha256_file(path) != digest:
            raise ValueError("candidate artifact changed")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["cap_seconds"]:
        raise ValueError("original allocation insufficient")
    source = json.loads(Path(config["candidate_manifest"]).read_text())
    files = [
        __file__,
        str(CONFIG),
        "docs/Reg_EncoderMix20_Benchmark_Protocol.md",
        config["candidate_manifest"],
        source["checkpoint"],
        config["test_reference"],
        config["malinois_checkpoint"],
        "src/minimol/evaluation/reg_ensemble_metrics.py",
        "src/minimol/reg_folded_runtime.py",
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
            "budget_reset": False,
            "remaining_original_allocation_seconds": remaining,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "evaluation_cap_seconds": config["cap_seconds"],
            "gpu": "0",
            "authorization": config["authorization"],
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["cap_seconds"],
        jobs=[
            {
                "name": "fixed_comparison",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": config["cap_seconds"] - 10,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
