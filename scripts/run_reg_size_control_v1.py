#!/usr/bin/env python3
"""One standalone 3.603M own encoder, full horizon, matched successful recipe."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import paired_interval, regression_metrics
from minimol.reg_size_control_runtime import load_independent
from minimol.tracking import sha256_file
from minimol.training import reg_size_control as engine
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path("artifacts/reg_size_control_v1")
PARENT = Path("artifacts/reg_context_pair_fast_v1")
CONTROL = Path("artifacts/reg_context_control_v1")
CONFIG = Path("configs/evaluation/reg_size_control_v1.json")



def validate_control(config, baseline):
    operational = {"recipe", "primary_target_validation", "batch_size", "stage_cap_seconds", "authorization"}
    if ({k: v for k, v in config.items() if k not in operational}
            != {k: v for k, v in baseline.items() if k not in operational}):
        raise ValueError("only encoder size recipe may change scientific configuration")
    if config.get("recipe") != "construct_4m" or config["window_bp"] != 600:
        raise ValueError("predeclared 3.603M full600 architecture required")
    if baseline["batch_size"] != 512 or config["batch_candidates"] != [512]:
        raise ValueError("matched batch512 required")


def pair_gates(metric, reference, config):
    return dict(
        mae=metric["macro_mae"] <= reference["macro_mae"] * (1 - config["mae_gain"]),
        rmse=metric["macro_rmse"] <= reference["macro_rmse"] * (1 - config["rmse_gain"]),
        cells=all(
            metric["per_cell"][c]["mae"]
            <= reference["per_cell"][c]["mae"] * (1 + config["guard_regression"])
            for c in reference["per_cell"]
        ),
        strata=all(
            metric["strata"][s]["mae"]
            <= reference["strata"][s]["mae"] * (1 + config["guard_regression"])
            for s in reference["strata"]
        ),
    )


def save_predictions(path, mu, arrays):
    np.savez_compressed(
        path,
        mu=mu.cpu().numpy() if isinstance(mu, torch.Tensor) else mu,
        y=arrays["y"],
        sequence_hash=arrays["sequence_hash"],
        locus_group=arrays["locus_group"],
    )


def worker(config):
    baseline = json.loads((CONTROL / "training_config.json").read_text())
    validate_control(config, baseline)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    elapsed = json.loads((ROOT / "execution/status.json").read_text())["elapsed_seconds"]
    deadline = time.monotonic() + config["stage_cap_seconds"] - elapsed - 20
    _, arrays = load_author_cache(config["cache"])
    if len(arrays["train"]["y"]) != 627661 or len(arrays["validation"]["y"]) != 58811:
        raise ValueError("full author train and validation required")
    compact = json.loads(Path(config["compact_manifest"]).read_text())
    if sha256_file(compact["checkpoint"]) != compact["sha256"]:
        raise ValueError("own compact anchor changed")
    with np.load(compact["validation_predictions"]) as ref:
        if not np.array_equal(
            ref["sequence_hash"], arrays["validation"]["sequence_hash"]
        ) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
            raise ValueError("compact validation identity changed")
        compact_mu = ref["mu"].copy()
    with np.load(config["own_standard_validation"]) as ref:
        if not np.array_equal(
            ref["sequence_hash"], arrays["validation"]["sequence_hash"]
        ) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
            raise ValueError("own standard validation identity changed")
        standard_mu = ref["mu"].copy()
    reference = regression_metrics(standard_mu, arrays["validation"]["y"])
    with np.load(config["primary_target_validation"]) as ref:
        if not np.array_equal(ref["sequence_hash"], arrays["validation"]["sequence_hash"]) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
            raise ValueError("qualified own pair target identity changed")
        target_mu = ref["mu"].copy()
    target_metric = regression_metrics(target_mu, arrays["validation"]["y"])

    device = torch.device("cuda:0")
    model, scaler = engine.fresh_model(config, arrays["train"], device)
    initial_stem_sha = hashlib.sha256(
        model.stem[0].weight.detach().cpu().numpy().tobytes()
    ).hexdigest()
    admission_file = ROOT / "admission.json"
    if admission_file.exists():
        admitted = json.loads(admission_file.read_text())
    else:
        atomic_json(
            ROOT / "progress.json", dict(phase="fresh_encoder_profile", seed=config["seed"])
        )
        ids = np.flatnonzero(arrays["train"]["lengths"] == 200)[: max(config["batch_candidates"])]
        sample = {k: v[ids] for k, v in arrays["train"].items()}
        cases = []
        for size in config["batch_candidates"]:
            batch = move_batch(next(iter(make_loader(sample, scaler, batch_size=size))), device)
            try:
                case = engine.profile(model, batch, config)
            except torch.cuda.OutOfMemoryError:
                case = dict(status="OOM", batch_size=size)
            cases.append(case)
            atomic_json(ROOT / "profile_progress.json", dict(cases=cases))
            torch.cuda.empty_cache()
        tick = time.monotonic()
        predict(model, arrays["validation"], scaler, device, 128)
        validation_seconds = time.monotonic() - tick
        # Shape/runtime estimate only: these fresh random weights carry no
        # biological quality result. Native eval includes both whole RC views.
        inference_batch = move_batch(next(iter(make_loader(sample, scaler, batch_size=128))), device)
        with torch.no_grad():
            for _ in range(3):
                forward_batch(model, inference_batch)
            torch.cuda.synchronize()
            elapsed = []
            for _ in range(12):
                tick = time.perf_counter()
                forward_batch(model, inference_batch)
                torch.cuda.synchronize()
                elapsed.append(time.perf_counter()-tick)
        atomic_json(ROOT / "inference_profile.json", dict(
            parameters=model.parameter_count, forward_views=2, batch_size=128,
            median_seconds=float(np.median(elapsed)),
            examples_per_second=float(128/np.median(elapsed)),
            scope="fresh random model timing only, GPU0 strictFP32, resident tensors, includes both RC views",
            quality_evidence=False,
        ))
        active = int((arrays["train"]["y"].max(1) >= 0.5).sum())
        exposures = len(arrays["train"]["y"]) + active
        admitted = engine.admit(
            cases, exposures, validation_seconds, config, deadline - time.monotonic()
        )
        admitted["initial_stem_sha256"] = initial_stem_sha
        atomic_json(admission_file, admitted)
    del model
    torch.cuda.empty_cache()
    if admitted["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            dict(
                status="NOT_ADMITTED",
                admission=admitted,
                training_performed=False,
                full_training_completed=False,
                horizon_cut=False,
                test_labels_parsed=False,
            ),
        )
        return
    parent_report = json.loads((CONTROL / "report.json").read_text())
    # Different channel counts imply different random tensors: matched seed,
    # not identical initialization or copied previous weights.
    if config["seed"] != 29:
        raise ValueError("matched seed29 required")
    config = dict(config, batch_size=admitted["batch_size"])
    atomic_json(ROOT / "training_config.json", config)

    def evaluate(mu, epoch):
        values = mu.numpy()
        pair = (values + compact_mu) * 0.5
        metric = regression_metrics(pair, arrays["validation"]["y"])
        gates = pair_gates(metric, reference, config)
        return dict(
            epoch=epoch,
            standalone=regression_metrics(values, arrays["validation"]["y"]),
            pair=metric,
            pair_gates=gates,
            pair_qualified=all(gates.values()),
        )

    standalone, pair_expert, scaler, fit = engine.fit(config, arrays, ROOT, deadline, evaluate)
    own_mu, _, _, _ = predict(standalone, arrays["validation"], scaler, device, 128)
    expert_mu, _, _, _ = predict(pair_expert, arrays["validation"], scaler, device, 128)
    pair_mu = (expert_mu.numpy() + compact_mu) * 0.5
    save_predictions(ROOT / "validation_expert.npz", own_mu, arrays["validation"])
    save_predictions(ROOT / "validation_pair_expert.npz", expert_mu, arrays["validation"])
    save_predictions(ROOT / "validation_pair.npz", pair_mu, arrays["validation"])
    path = ROOT / "expert.pt"
    loaded, _ = load_independent(path, sha256_file(path), device)
    ids = np.r_[
        np.argsort(arrays["train"]["lengths"], kind="stable")[:64],
        np.flatnonzero(arrays["train"]["lengths"] == 200)[:64],
    ]
    sample = {k: v[ids] for k, v in arrays["train"].items()}
    expected, _, _, _ = predict(standalone, sample, scaler, device, 128)
    actual, _, _, _ = predict(loaded, sample, scaler, device, 128)
    parity = float((expected - actual).abs().max())
    if parity >= 1e-5:
        raise ValueError("fresh own encoder export parity failed")
    score = regression_metrics(pair_mu, arrays["validation"]["y"])
    own_metric = regression_metrics(own_mu.numpy(), arrays["validation"]["y"])
    single_gates = pair_gates(own_metric, target_metric, config)
    result = dict(
        status="IMPROVED_SINGLE_OWN_ENCODER" if all(single_gates.values()) else "COMPLETED_SINGLE_NO_PROMOTION",
        primary_product="standalone expert.pt only, two RC views",
        primary_gates=single_gates,
        primary_target_validation=target_metric,
        standalone_mae_interval=paired_interval(
            np.abs(own_mu.numpy()-arrays["validation"]["y"]).mean(1),
            np.abs(target_mu-arrays["validation"]["y"]).mean(1), arrays["validation"]["locus_group"]),
        diagnostic_pair_is_not_product=True,
        diagnostic_pair_role="preserved fixed companion only for unchanged dual-patience stopping; exceeds standalone parameter budget",
        primary_forward_views=2,

        controlled_factor="encoder_size_recipe",
        control_stage=str(CONTROL),
        control_recipe="construct_2m",
        candidate_recipe=config["recipe"],
        matched_seed_not_identical_weights=True,
        control_standalone_validation=parent_report["standalone_validation"],
        control_pair_validation=parent_report["pair_validation"],
        comparison_scope="paired seed29 development ablation; identical stopping policy may yield different epochs; no test or multiseed confirmation",
        full_training_completed=fit["terminal"],
        fit=fit,
        parameters=standalone.parameter_count,
        pair_parameters=standalone.parameter_count + compact["parameters"],
        pair_forward_views=5,
        pair_weights=[0.5, 0.5],
        standalone_validation=regression_metrics(own_mu.numpy(), arrays["validation"]["y"]),
        pair_validation=score,
        own_standard_validation=reference,
        pair_gates=pair_gates(score, reference, config),
        pair_mae_interval=paired_interval(
            np.abs(pair_mu - arrays["validation"]["y"]).mean(1),
            np.abs(standard_mu - arrays["validation"]["y"]).mean(1),
            arrays["validation"]["locus_group"],
        ),
        clean_expert_from_scratch=True,
        pair_has_legacy_compact_transfer=True,
        learned_parameter_import=False,
        foreign_model_loaded=False,
        foreign_teacher_targets_used=False,
        initial_stem_sha256=admitted["initial_stem_sha256"],
        reload_max_delta=parity,
        test_labels_parsed=False,
        test_inference=False,
        release="NOT_READY",
        automatic_follow_on=False,
        output_hashes={
            str(p): sha256_file(p)
            for p in ROOT.iterdir()
            if p.is_file() and p.name != "report.json"
        },
    )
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
        raise ValueError("preserve run; explicit resume retains cumulative cap")
    parent, status = verify_receipts(PARENT)
    report = json.loads((PARENT / "report.json").read_text())
    if status["status"] != "completed" or not all(
        sha256_file(p) == h for p, h in report.get("output_hashes", {}).items()
    ):
        raise ValueError("verified completed own training parent required")
    _, control_status = verify_receipts(CONTROL)
    control_report = json.loads((CONTROL / "report.json").read_text())
    if control_status["status"] != "completed" or not all(
        sha256_file(p) == h for p, h in control_report["output_hashes"].items()
    ):
        raise ValueError("completed immutable context control required")
    validate_control(config, json.loads((CONTROL / "training_config.json").read_text()))
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("original allocation insufficient for declared max horizon")
    compact = json.loads(Path(config["compact_manifest"]).read_text())
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/training/reg_size_control.py",
        "src/minimol/reg_size_control_runtime.py",
        "src/minimol/models/reg_construct_window.py",
        "tests/unit/test_reg_independent_window.py",
        "docs/Reg_Independent_Window_Protocol.md",
        "docs/Reg_Size_Control_Protocol.md",
        "tests/unit/test_reg_size_control.py",
        config["primary_target_validation"],
        "artifacts/reg_construct_campaign_v1/trials/construct_4m/seed_11/trial_report.json",
        "artifacts/reg_context_pair_benchmark_v1/report.json",
        str(CONTROL / "report.json"),
        str(CONTROL / "training_config.json"),
        config["assay_context_checkpoint"],
        config["compact_manifest"],
        compact["validation_predictions"],
        compact["checkpoint"],
        config["own_standard_validation"],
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
                name="fresh_own_encoder",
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
