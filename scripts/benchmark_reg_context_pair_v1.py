#!/usr/bin/env python3
"""Freeze the validation-qualified own pair, then compare fixed public-test models."""

import argparse
import json
import os
import time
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
from minimol.reg_context_pair_runtime import OwnContextPair, load_context_pair
from minimol.reg_folded_runtime import load_folded
from minimol.reg_independent_window_runtime import load_independent
from minimol.reg_own_standard_runtime import load_own_standard
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import (
    frame_arrays,
    load_author_cache,
    load_public_frame,
)

ROOT = Path("artifacts/reg_context_pair_benchmark_v1")
PARENT = Path("artifacts/reg_context_control_v1")
COMPACT = Path("configs/models/reg_lowrank_branch_research_v1.json")
STANDARD = Path("configs/models/reg_own_standard_v1.json")
REFERENCE = Path("artifacts/reg_encoder_mix20_benchmark_v1")


def verified_report(root):
    plan, state = verify_receipts(root)
    report = json.loads((root / "report.json").read_text())
    if state["status"] != "completed" or not all(
        sha256_file(p) == h for p, h in report["output_hashes"].items()
    ):
        raise ValueError("completed immutable parent/reference required")
    return plan, state, report


@torch.no_grad()
def timing(model, batch, device):
    batch = move_batch(batch, device)
    for _ in range(3):
        forward_batch(model, batch)
    torch.cuda.synchronize()
    times = []
    for _ in range(12):
        tick = time.perf_counter()
        forward_batch(model, batch)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - tick)
    return dict(batch_size=len(batch["x"]), median_batch_seconds=float(np.median(times)),
                examples_per_second=float(len(batch["x"])/np.median(times)),
                scope="resident GPU0 FP32 input/model, all native views; excludes encoding and transfer")


def worker():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    source = json.loads((PARENT / "report.json").read_text())
    if not source["full_training_completed"] or not all(source["pair_gates"].values()):
        raise ValueError("validation gates must pass before test")
    compact_spec = json.loads(COMPACT.read_text())
    standard_spec = json.loads(STANDARD.read_text())
    expert_path = PARENT / "pair_expert.pt"
    expert_sha = source["output_hashes"][str(expert_path)]
    compact, _ = load_folded(compact_spec["checkpoint"], compact_spec["sha256"], device)
    expert, _ = load_independent(expert_path, expert_sha, device)
    pair = OwnContextPair(compact, expert).to(device).eval()
    meta = dict(
        model_family="own_context_pair_selfcontained_v1", model_id="Minimol-Reg-OwnPair-3.938M-v1",
        parameters=pair.parameter_count, forward_views=5, weights=[0.5, 0.5],
        published_malinois_component=False, test_labels_used=False,
        validation_gates_passed=True, clean_from_scratch=False,
        lineage="new expert clean scratch; compact retains disclosed historical transfer",
        source_stage=str(PARENT), selected_epoch=source["fit"]["pair_epoch"],
        source_expert_sha256=expert_sha, source_compact_sha256=compact_spec["sha256"],
        license_status="LOCAL_USE", release="NOT_READY",
    )
    if pair.parameter_count != 3937767:
        raise ValueError("fixed parameter budget changed")
    atomic_json(ROOT / "selection.json", meta | dict(test_opened=False))
    path = ROOT / "model.pt"
    torch.save(dict(
        metadata=meta,
        compact=torch.load(compact_spec["checkpoint"], map_location="cpu", weights_only=False),
        expert=torch.load(expert_path, map_location="cpu", weights_only=False),
    ), path)
    loaded, _ = load_context_pair(path, sha256_file(path), device)
    _, arrays = load_author_cache("data/processed/malinois_full_author_v1")
    scaler = LabelScaler().fit(arrays["train"]["y"], arrays["train"]["mask"])
    ids = np.r_[np.argsort(arrays["validation"]["lengths"], kind="stable")[:64],
                np.flatnonzero(arrays["validation"]["lengths"] == 200)[:64]]
    sample = {k: v[ids] for k, v in arrays["validation"].items()}
    expected, _, _, _ = predict(pair, sample, scaler, device, 128)
    actual, _, _, _ = predict(loaded, sample, scaler, device, 128)
    parity = float((actual-expected).abs().max())
    if parity >= 1e-6:
        raise ValueError("single-file pair changed native predictions")
    del pair, compact, expert
    old, _ = load_own_standard(standard_spec["checkpoint"], standard_spec["sha256"], device)
    published = PublishedMalinois().to(device).eval()
    models = dict(own_pair=loaded, own_standard=old, malinois=published)
    val = arrays["validation"]
    predictions = {}
    for name, model in models.items():
        atomic_json(ROOT / "progress.json", dict(phase="validation", model=name, test_opened=False))
        predictions[name] = dict(validation=predict(model, val, scaler, device, 128)[0].numpy())
    with np.load(PARENT / "validation_pair.npz") as d:
        if not np.array_equal(d["sequence_hash"], val["sequence_hash"]) or not np.array_equal(d["y"], val["y"]):
            raise ValueError("selected validation identity changed")
        validation_delta = float(np.abs(predictions["own_pair"]["validation"]-d["mu"]).max())
        if validation_delta >= 1e-5:
            raise ValueError("frozen selected pair validation mismatch")
    calibrators = {name: event_calibration(p["validation"], val["y"]) for name, p in predictions.items()}
    # Selection and model bytes already frozen above. No test-based fitting,
    # coefficient search, checkpoint choice, or additional training follows.
    atomic_json(ROOT / "progress.json", dict(phase="fixed_public_test", test_opened=True))
    frame, counts = load_public_frame("data/raw/malinois", "test")
    test = frame_arrays(frame)
    with np.load(REFERENCE / "test_malinois.npz") as d:
        if not np.array_equal(d["sequence_hash"], test["sequence_hash"]) or not np.array_equal(d["y"], test["y"]):
            raise ValueError("known test cohort differs")
        test["locus_group"] = d["locus_group"].copy()
        reference_mu = d["mu"].copy()
    if len(test["y"]) != 62582:
        raise ValueError("expected common public test cohort")
    for split in ["train", "validation"]:
        if set(test["sequence_hash"]) & set(arrays[split]["sequence_hash"]):
            raise ValueError("exact train/validation test overlap")
    for name, model in models.items():
        atomic_json(ROOT / "progress.json", dict(phase="test_inference", model=name, test_opened=True))
        predictions[name]["test"] = predict(model, test, scaler, device, 128)[0].numpy()
    reference_delta = float(np.abs(predictions["malinois"]["test"]-reference_mu).max())
    if reference_delta > 1e-4:
        raise ValueError("fresh strict FP32 Malinois differs from verified strict cache")
    result = dict(status="COMPLETED_FIXED_PUBLIC_BENCHMARK", model=meta, test_opened=True,
                  test_counts=counts, reload_max_delta=parity, validation_max_delta=validation_delta,
                  published_test_max_delta=reference_delta, splits={}, weights_fitted_on_test=False,
                  scope="reused public Gosai test; descriptive adaptive-development evidence, not independent holdout",
                  foreign_network_role="evaluation baseline only; no training or inference product component",
                  license_status="LOCAL_USE", release="NOT_READY", automatic_follow_on=False)
    for split, ar in [("validation", val), ("test", test)]:
        summaries = {}
        for name, values in predictions.items():
            mu = values[split]
            events, _, _ = event_metrics(mu, ar["y"], calibrators[name])
            summaries[name] = dict(regression=regression_metrics(mu, ar["y"]), events=events)
            np.savez_compressed(ROOT / f"{split}_{name}.npz", mu=mu, y=ar["y"],
                                sequence_hash=ar["sequence_hash"], locus_group=ar["locus_group"])
        comparisons = {}
        p = predictions["own_pair"][split]
        for name in ["own_standard", "malinois"]:
            ref = predictions[name][split]
            comparisons[name] = dict(
                wins=win_summary(summaries["own_pair"]["regression"], summaries[name]["regression"]),
                relative_mae_gain_percent=100*(1-summaries["own_pair"]["regression"]["macro_mae"]/summaries[name]["regression"]["macro_mae"]),
                relative_rmse_gain_percent=100*(1-summaries["own_pair"]["regression"]["macro_rmse"]/summaries[name]["regression"]["macro_rmse"]),
                mae_interval=paired_interval(np.abs(p-ar["y"]).mean(1), np.abs(ref-ar["y"]).mean(1), ar["locus_group"]),
                mse_interval=paired_interval(np.square(p-ar["y"]).mean(1), np.square(ref-ar["y"]).mean(1), ar["locus_group"]),
            )
        result["splits"][split] = dict(rows=len(ar["y"]), models=summaries, comparisons=comparisons)
    batch = next(iter(make_loader(sample, scaler, batch_size=128)))
    result["gpu_timing"] = {name: timing(model, batch, device) for name, model in models.items()}
    atomic_json(ROOT / "manifest.json", meta | dict(
        checkpoint=str(path), sha256=sha256_file(path), runtime_loader="context_pair",
        cli="scripts/predict_reg_context_pair.py", evidence=str(ROOT / "report.json"),
    ))
    result["output_hashes"] = {str(p): sha256_file(p) for p in ROOT.iterdir()
                               if p.is_file() and p.name != "report.json"}
    atomic_json(ROOT / "report.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    if args.resume:
        raise ValueError("no automatic rerun of partially opened test; inspect journal first")
    if ROOT.exists():
        raise ValueError("preserve fixed benchmark")
    parent, state, report = verified_report(PARENT)
    ref_plan, _, _ = verified_report(REFERENCE)
    if not report["full_training_completed"] or not all(report["pair_gates"].values()):
        raise ValueError("no test before full validation qualification")
    remaining = json.loads((PARENT / "budget_ledger.json").read_text())["remaining_original_allocation_seconds"]-state["elapsed_seconds"]
    if remaining < 900:
        raise ValueError("original allocation insufficient")
    compact, standard = json.loads(COMPACT.read_text()), json.loads(STANDARD.read_text())
    files = [__file__, str(COMPACT), str(STANDARD), compact["checkpoint"], standard["checkpoint"],
             str(PARENT / "pair_expert.pt"), str(PARENT / "report.json"),
             str(PARENT / "validation_pair.npz"), str(PARENT / "execution/status.json"),
             str(REFERENCE / "report.json"), str(REFERENCE / "test_malinois.npz"),
             "src/minimol/reg_context_pair_runtime.py", "scripts/predict_reg_context_pair.py",
             "tests/unit/test_reg_context_pair_runtime.py", "docs/Reg_Context_Pair_Benchmark_Protocol.md",
             "src/minimol/models/reg_published_malinois.py", "src/minimol/models/specialist_adapters.py",
             "artifacts/specialist_sources_v1/malinois_checkpoint.pt"]
    inputs = dict(parent.input_hashes) | dict(ref_plan.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(ROOT / "budget_ledger.json", dict(
        remaining_original_allocation_seconds=remaining, parent_elapsed_charged_seconds=state["elapsed_seconds"],
        stage_cap_seconds=900, new_allocation_seconds=0, budget_reset=False, gpu="0",
        authorization="Continue improving own models; freeze qualified own pair and perform previously requested fixed comparison with Malinois on known public test; evaluation only, no fitting or publication",
    ))
    plan = StagePlan(gpu="0", journal_dir=str(ROOT / "execution"), input_hashes=inputs,
                     max_wall_seconds=900, jobs=[dict(name="benchmark", argv=[".venv/bin/python", __file__, "--worker"],
                     timeout_seconds=870, expected_outputs=[str(ROOT / "report.json")])])
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
