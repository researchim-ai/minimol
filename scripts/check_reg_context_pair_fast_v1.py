#!/usr/bin/env python3
"""Validate batched RC inference on validation only; no training or test reads."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.reg_context_pair_fast_runtime import BatchedRCPair
from minimol.reg_context_pair_runtime import load_context_pair
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict

ROOT = Path("artifacts/reg_context_pair_fast_v1")
PARENT = Path("artifacts/reg_context_pair_benchmark_v1")


@torch.no_grad()
def timing(model, batch, device):
    import time

    batch = move_batch(batch, device)
    for _ in range(5):
        forward_batch(model, batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    values = []
    for _ in range(20):
        tick = time.perf_counter()
        forward_batch(model, batch)
        torch.cuda.synchronize()
        values.append(time.perf_counter()-tick)
    return dict(median_seconds=float(np.median(values)), batch_size=len(batch["x"]),
                examples_per_second=float(len(batch["x"])/np.median(values)),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())


def worker():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    spec = json.loads((PARENT / "manifest.json").read_text())
    source, _ = load_context_pair(spec["checkpoint"], spec["sha256"], device)
    fast = BatchedRCPair(source)
    # Read only validation arrays, never reopen test or refit any parameter.
    folder = Path("data/processed/malinois_full_author_v1")
    manifest = json.loads((folder / "manifest.json").read_text())
    arrays = {}
    for path, h in manifest["array_hashes"].items():
        if path.startswith("validation/"):
            if sha256_file(folder/path) != h:
                raise ValueError("validation array hash changed")
            arrays[Path(path).stem] = np.load(folder/path)
    scaler = LabelScaler().fit(np.zeros((2, 3)), np.ones((2, 3), bool))
    # Deterministic mixed-native subset, selected without target values.
    ids = np.unique(np.r_[np.argsort(arrays["lengths"], kind="stable")[:512],
                            np.linspace(0, len(arrays["y"])-1, 1536, dtype=int)])
    subset = {k: v[ids] for k, v in arrays.items()}
    checks = []
    for batch in [1, 128, 256]:
        ar = {k: v[:32] for k, v in subset.items()} if batch == 1 else subset
        a, _, _, _ = predict(source, ar, scaler, device, batch)
        b, _, _, _ = predict(fast, ar, scaler, device, batch)
        checks.append(dict(batch_size=batch, rows=len(ar["y"]), max_delta=float((a-b).abs().max()),
                           mean_abs_delta=float((a-b).abs().mean())))
    batch = next(iter(make_loader(subset, scaler, batch_size=128)))
    # Alternate order across repeated sessions to limit order/thermal bias.
    speed = []
    for order in [(source, fast), (fast, source), (source, fast)]:
        row = {}
        for model in order:
            row["fast" if model is fast else "source"] = timing(model, batch, device)
        speed.append(row)
    ratio = float(np.median([r["source"]["median_seconds"]/r["fast"]["median_seconds"] for r in speed]))
    passed = all(c["max_delta"] <= 1e-5 and c["mean_abs_delta"] <= 1e-6 for c in checks)
    result = dict(status="PASS" if passed and ratio >= 1.05 else "NO_RUNTIME_PROMOTION",
                  validation_only=True, test_opened=False, training_performed=False,
                  checkpoint_sha256=sha256_file(spec["checkpoint"]), weights_unchanged=True,
                  parameters=fast.parameter_count, forward_logical_views=5, branch_calls=3,
                  checks=checks, speed_sessions=speed, median_speedup=ratio,
                  tolerance="FP32 batch-shape numerical changes <=1e-5max/1e-6mean; not bitwise equivalence",
                  scope="residentGPU0 batch128/all views; excludes encoding/transfer; same source graphweights",
                  automatic_follow_on=False)
    atomic_json(ROOT / "report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    if ROOT.exists():
        raise ValueError("preserve runtime check")
    parent, state = verify_receipts(PARENT)
    report = json.loads((PARENT / "report.json").read_text())
    if state["status"] != "completed" or not all(sha256_file(p) == h for p, h in report["output_hashes"].items()):
        raise ValueError("completed fixed benchmark required")
    remaining = json.loads((PARENT / "budget_ledger.json").read_text())["remaining_original_allocation_seconds"]-state["elapsed_seconds"]
    if remaining < 300:
        raise ValueError("original budget exhausted")
    inputs = dict(parent.input_hashes)
    files = [__file__, "src/minimol/reg_context_pair_fast_runtime.py",
             "tests/unit/test_reg_context_pair_fast.py", str(PARENT/"report.json"),
             str(PARENT/"manifest.json"), str(PARENT/"model.pt"), str(PARENT/"execution/status.json")]
    inputs.update({p: sha256_file(p) for p in files})
    ROOT.mkdir()
    atomic_json(ROOT/"budget_ledger.json", dict(remaining_original_allocation_seconds=remaining,
                parent_elapsed_charged_seconds=state["elapsed_seconds"], stage_cap_seconds=300,
                new_allocation_seconds=0, budget_reset=False, gpu="0"))
    plan = StagePlan(gpu="0", journal_dir=str(ROOT/"execution"), input_hashes=inputs,
                     max_wall_seconds=300, jobs=[dict(name="runtime", argv=[".venv/bin/python", __file__, "--worker"],
                     timeout_seconds=270, expected_outputs=[str(ROOT/"report.json")])])
    atomic_json(ROOT/"execution_plan.json", plan.model_dump())
    run_stage(ROOT/"execution_plan.json")


if __name__ == "__main__":
    main()
