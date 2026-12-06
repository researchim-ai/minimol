#!/usr/bin/env python3
"""Bounded GPU0 joint-RC timing and full-validation numerical equivalence check."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.reg_growth_runtime import load_growth
from minimol.reg_joint_rc_runtime import JointRCEnsemble
from minimol.reg_lowrank_runtime import load_lowrank
from minimol.tracking import sha256_file
from minimol.training.construct_conditioned_fit import measure
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path("artifacts/reg_joint_rc_gpu_v1")
PARENT = Path("artifacts/reg_lowrank_growth_v1")


def worker(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    manifest = json.loads(Path(args.manifest).read_text())
    loader = load_growth if manifest.get("runtime_loader") == "growth" else load_lowrank
    base, metadata = loader(manifest["checkpoint"], manifest["sha256"], "cuda:0")
    joint = JointRCEnsemble(base).eval()
    torch.backends.cudnn.benchmark = True
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    _, arrays = load_author_cache("data/processed/malinois_full_author_v1")
    subset = {k: v[:512] for k, v in arrays["train"].items()}
    cases = {}
    with torch.inference_mode():
        for size in [1, 128, 512]:
            batch = move_batch(
                next(iter(make_loader(subset, scaler, batch_size=size))), torch.device("cuda:0")
            )
            a, b = forward_batch(base, batch), forward_batch(joint, batch)
            drift = (a - b).abs()
            timings = {"original": [], "joint": []}
            peaks = {}
            models = {"original": base, "joint": joint}
            for model in models.values():
                for _ in range(3):
                    forward_batch(model, batch)
            for repeat in range(12):
                order = ["original", "joint"] if repeat % 2 == 0 else ["joint", "original"]
                for name in order:
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    tick = time.perf_counter()
                    forward_batch(models[name], batch)
                    torch.cuda.synchronize()
                    timings[name].append(time.perf_counter() - tick)
                    peaks[name] = max(
                        peaks.get(name, 0), torch.cuda.max_memory_allocated() - before
                    )
            cases[str(size)] = {
                "original_median_seconds": float(np.median(timings["original"])),
                "joint_median_seconds": float(np.median(timings["joint"])),
                "speedup": float(np.median(timings["original"]) / np.median(timings["joint"])),
                "peak_incremental_bytes": peaks,
                "prediction_max_delta": float(drift.max()),
                "prediction_mean_delta": float(drift.mean()),
                "repetitions": 12,
                "warmup": 3,
            }
    mu, _, y, _ = predict(joint, arrays["validation"], scaler, torch.device("cuda:0"), 128)
    metric = measure(mu, y)
    with np.load(args.predictions) as ref:
        if not np.array_equal(ref["y"], arrays["validation"]["y"]) or not np.array_equal(
            ref["sequence_hash"], arrays["validation"]["sequence_hash"]
        ):
            raise ValueError("original full-validation reference identity mismatch")
        delta = np.abs(mu.numpy() - ref["mu"])
        reference = measure(torch.from_numpy(ref["mu"]), y)
    parity = (
        float(delta.max()) < 0.001
        and float(delta.mean()) < 0.0001
        and abs(metric["mae"] - reference["mae"]) < 1e-5
    )
    if sha256_file(manifest["checkpoint"]) != manifest["sha256"]:
        raise ValueError("source checkpoint changed")
    np.savez_compressed(
        ROOT / "validation_predictions.npz",
        mu=mu.numpy(),
        sequence_hash=arrays["validation"]["sequence_hash"],
    )
    atomic_json(
        ROOT / "report.json",
        {
            "status": "PARITY_PASS" if parity else "NO_GO_PARITY",
            "checkpoint_sha256": manifest["sha256"],
            "parameters": joint.parameter_count,
            "device": "cuda:0",
            "precision": "fp32_both",
            "tf32_allowed": {
                "cudnn": torch.backends.cudnn.allow_tf32,
                "matmul": torch.backends.cuda.matmul.allow_tf32,
            },
            "forward_views": 3,
            "cases": cases,
            "validation_rows": len(y),
            "original_validation": reference,
            "joint_validation": metric,
            "validation_prediction_max_delta": float(delta.max()),
            "validation_prediction_mean_delta": float(delta.mean()),
            "scope": "same weights/train timing inputs/resident tensors; excludes encoding/loading/transfer; validation checks numerical drift, not new biological learning",
            "default_runtime_changed": False,
            "test_opened": False,
            "source_unchanged": True,
            "output_hashes": {
                str(ROOT / "validation_predictions.npz"): sha256_file(
                    ROOT / "validation_predictions.npz"
                )
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if ROOT.exists():
        raise ValueError("preserve existing runtime benchmark")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed" or json.loads((PARENT / "report.json").read_text())[
        "status"
    ] not in {"IMPROVED_RESEARCH_CANDIDATE", "NO_GO_RESEARCH", "NOT_ADMITTED"}:
        raise ValueError("wait for the full training job; never benchmark concurrent GPU work")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < 120:
        raise ValueError("original allocation insufficient")
    manifest = json.loads(Path(args.manifest).read_text())
    if sha256_file(manifest["checkpoint"]) != manifest["sha256"]:
        raise ValueError("pinned model changed")
    files = [
        __file__,
        "src/minimol/reg_joint_rc_runtime.py",
        "tests/unit/test_reg_joint_rc_runtime.py",
        "docs/Reg_Joint_RC_Runtime.md",
        args.manifest,
        manifest["checkpoint"],
        args.predictions,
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
            "short_cap_seconds": 120,
            "remaining_original_allocation_seconds": remaining,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "budget_reset": False,
            "gpu": "0",
            "automatic_follow_on": False,
            "authorization": "user maximal continuation; one bounded runtime comparison after GPU0 training ends",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=120,
        jobs=[
            {
                "name": "joint_rc_runtime",
                "argv": [
                    ".venv/bin/python",
                    __file__,
                    "--manifest",
                    args.manifest,
                    "--predictions",
                    args.predictions,
                    "--worker",
                ],
                "timeout_seconds": 110,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
