#!/usr/bin/env python3
"""Profile and run two complete train epochs against a fixed pinned mixture."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import paired_interval, regression_metrics, win_summary
from minimol.reg_dual_runtime import load_dual
from minimol.reg_folded_runtime import load_folded
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training import reg_dual_full as engine
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path("artifacts/reg_dual_full_v1")
PARENT = Path("artifacts/reg_dual_joint_v1")
CONFIG = Path("configs/evaluation/reg_dual_full_v1.json")


@torch.no_grad()
def inference_profile(model, batch, size):
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for step in range(7):
        torch.cuda.synchronize()
        started = time.monotonic()
        mu = forward_batch(model, batch)
        if not torch.isfinite(mu).all():
            raise ValueError("nonfinite teacher inference profile")
        torch.cuda.synchronize()
        if step >= 2:
            samples.append(time.monotonic() - started)
    seconds = float(np.mean(samples))
    return dict(
        status="PASS",
        batch_size=size,
        mean_batch_seconds=seconds,
        examples_per_second=size / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def save_predictions(path, mu, arrays):
    np.savez_compressed(
        path,
        mu=np.asarray(mu),
        y=arrays["y"],
        sequence_hash=arrays["sequence_hash"],
        locus_group=arrays["locus_group"],
    )


def teacher_validation(teacher, arrays, scaler, device, key):
    path = ROOT / "teacher_validation.json"
    if path.exists():
        report = json.loads(path.read_text())
        if report["identity"] != key or not all(
            sha256_file(p) == h for p, h in report["output_hashes"].items()
        ):
            raise ValueError("teacher validation changed on resume")
        return report
    values = {}
    files = []
    for name, model in [("own", teacher.own), ("malinois", teacher.published)]:
        atomic_json(ROOT / "progress.json", dict(phase="teacher_validation", model=name))
        mu, _, _, mask = predict(model, arrays, scaler, device, 128)
        if not bool(mask.all()):
            raise ValueError("complete teacher validation required")
        values[name] = mu.numpy()
    values["mixture"] = (values["own"] + values["malinois"]) * np.float32(0.5)
    for name, mu in values.items():
        file = ROOT / f"validation_{name}.npz"
        save_predictions(file, mu, arrays)
        files.append(file)
    # Verify the actual saved inference runtime agrees with the component mean.
    sample = {k: v[:128] for k, v in arrays.items()}
    direct, _, _, _ = predict(teacher, sample, scaler, device, 128)
    delta = float(np.abs(direct.numpy() - values["mixture"][:128]).max())
    if delta >= 1e-5:
        raise ValueError("live mixture disagrees with fixed component average")
    models = {name: regression_metrics(mu, arrays["y"]) for name, mu in values.items()}
    report = dict(
        identity=key,
        rows=len(arrays["y"]),
        models=models,
        wins_vs_malinois=win_summary(models["mixture"], models["malinois"]),
        paired_mae_interval=paired_interval(
            np.abs(values["mixture"] - arrays["y"]).mean(1),
            np.abs(values["malinois"] - arrays["y"]).mean(1),
            arrays["locus_group"],
        ),
        runtime_component_max_delta=delta,
        scope="reused development validation, not test or independent holdout",
        parameters=teacher.parameter_count,
        forward_views=5,
        strict_fp32=True,
        output_hashes={str(p): sha256_file(p) for p in files},
    )
    atomic_json(path, report)
    return report


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    elapsed = json.loads((ROOT / "execution/status.json").read_text())["elapsed_seconds"]
    deadline = time.monotonic() + config["stage_cap_seconds"] - elapsed - 15
    device = torch.device("cuda:0")
    manifest, arrays = load_author_cache(config["cache"])
    if len(arrays["train"]["y"]) != 627661 or len(arrays["validation"]["y"]) != 58811:
        raise ValueError("unexpected full author-split coverage")
    key = engine.identity(config, manifest)
    source = json.loads(Path(config["source_manifest"]).read_text())
    student, metadata = load_folded(source["checkpoint"], source["sha256"], device)
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    teacher, teacher_meta = load_dual(config["teacher_manifest"], device=device)
    teacher.requires_grad_(False).eval()
    if student.parameter_count > config["parameter_cap"]:
        raise ValueError("student parameter cap exceeded")
    admission_path = ROOT / "admission.json"
    if admission_path.exists():
        admitted = json.loads(admission_path.read_text())
        if admitted["identity"] != key:
            raise ValueError("profile recipe changed")
    else:
        atomic_json(ROOT / "progress.json", dict(phase="profiling"))
        sizes = config["inference_batches"] + config["train_batches"]
        ids = np.flatnonzero(arrays["train"]["lengths"] == 200)[: max(sizes)]
        if len(ids) != max(sizes):
            raise ValueError("longest-input profile unavailable")
        profile_arrays = {k: v[ids] for k, v in arrays["train"].items()}
        train_cases, infer_cases = [], []
        for size in config["inference_batches"]:
            batch = move_batch(
                next(iter(make_loader(profile_arrays, scaler, batch_size=size))), device
            )
            try:
                case = inference_profile(teacher, batch, size)
            except torch.cuda.OutOfMemoryError:
                case = dict(status="OOM", batch_size=size)
            infer_cases.append(case)
            torch.cuda.empty_cache()
        for size in config["train_batches"]:
            batch = move_batch(
                next(iter(make_loader(profile_arrays, scaler, batch_size=size))), device
            )
            with torch.no_grad():
                batch["y_raw"] = forward_batch(teacher, batch).detach()
            try:
                case = engine.profile_step(student, batch, size, config["lr"], config["precision"])
            except torch.cuda.OutOfMemoryError:
                case = dict(status="OOM", batch_size=size)
            train_cases.append(case)
            torch.cuda.empty_cache()
        admitted = engine.admission(
            train_cases, infer_cases, config, len(arrays["train"]["y"]), deadline - time.monotonic()
        )
        admitted["identity"] = key
        atomic_json(admission_path, admitted)
    if admitted["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            dict(
                status="NOT_ADMITTED",
                admission=admitted,
                training_performed=False,
                test_labels_parsed=False,
                source_unchanged=True,
            ),
        )
        return
    teaching = teacher_validation(teacher, arrays["validation"], scaler, device, key)
    targets = engine.cache_targets(
        teacher,
        arrays["train"],
        scaler,
        device,
        admitted["inference_batch_size"],
        ROOT,
        key,
        deadline,
    )
    del teacher, teacher_meta
    torch.cuda.empty_cache()
    training = dict(config, batch_size=admitted["training_batch_size"])
    atomic_json(ROOT / "training_config.json", training)
    before = {name: value.detach().cpu().clone() for name, value in student.state_dict().items()}
    fit = engine.fit(
        student, arrays["train"], targets, scaler, training, ROOT, key, device, deadline
    )
    changed = {
        prefix: sum(
            not torch.equal(value.cpu(), before[name])
            for name, value in student.state_dict().items()
            if name.startswith(prefix)
        )
        for prefix in ["construct.stem.", "expanded.primary.encoder.stem."]
    }
    if not all(changed.values()):
        raise ValueError("both convolution encoders must actually change")
    for name, value in student.named_buffers():
        if not torch.equal(value.cpu(), before[name]):
            raise ValueError("immutable inference buffer changed: " + name)
    if sha256_file(source["checkpoint"]) != source["sha256"]:
        raise ValueError("source checkpoint changed")
    blob = torch.load(source["checkpoint"], map_location="cpu", weights_only=False)
    export = ROOT / "candidate.pt"
    temporary = ROOT / "candidate.partial.pt"
    meta = dict(
        metadata,
        test_labels_used=False,
        parameters=student.parameter_count,
        full_data_distillation=dict(
            identity=key,
            fit=fit,
            teacher_manifest_sha256=sha256_file(config["teacher_manifest"]),
            published_malinois_teacher_used=True,
            labels_in_gradients=False,
            precision=config["precision"],
            source_sha256=source["sha256"],
        ),
    )
    torch.save(
        dict(
            model_state={k: v.detach().cpu() for k, v in student.state_dict().items()},
            specs=blob["specs"],
            folds=blob["folds"],
            metadata=meta,
        ),
        temporary,
    )
    temporary.replace(export)
    # Reload must preserve variable-length real-DNA predictions.
    ids = np.argsort(arrays["train"]["lengths"], kind="stable")[:128]
    sample = {k: v[ids] for k, v in arrays["train"].items()}
    expected, _, _, _ = predict(student, sample, scaler, device, 128)
    del student
    torch.cuda.empty_cache()
    student, _ = load_folded(export, sha256_file(export), device)
    actual, _, _, _ = predict(student, sample, scaler, device, 128)
    reload_delta = float((actual - expected).abs().max())
    if reload_delta >= 1e-5:
        raise ValueError("export/reload FP32 parity failed")
    atomic_json(ROOT / "progress.json", dict(phase="student_validation", epoch=fit["epochs"]))
    mu, _, _, mask = predict(student, arrays["validation"], scaler, device, 128)
    if not bool(mask.all()):
        raise ValueError("incomplete validation observations")
    save_predictions(ROOT / "validation_student.npz", mu.numpy(), arrays["validation"])
    with np.load(source["validation_predictions"]) as ref:
        if not np.array_equal(
            ref["sequence_hash"], arrays["validation"]["sequence_hash"]
        ) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
            raise ValueError("source validation identity changed")
        parent = regression_metrics(ref["mu"], ref["y"])
        interval = paired_interval(
            np.abs(mu.numpy() - ref["y"]).mean(1),
            np.abs(ref["mu"] - ref["y"]).mean(1),
            ref["locus_group"],
        )
    metric = regression_metrics(mu.numpy(), arrays["validation"]["y"])
    guard = config["guard_max_relative_regression"]
    nonregression = all(
        metric["per_cell"][c]["mae"] <= parent["per_cell"][c]["mae"] * (1 + guard)
        for c in parent["per_cell"]
    ) and all(
        metric["strata"][s]["mae"] <= parent["strata"][s]["mae"] * (1 + guard)
        for s in parent["strata"]
    )
    gates = dict(
        full_horizon=fit["status"] == "COMPLETED"
        and fit["presentations"] == 627661 * config["epochs"],
        mae=metric["macro_mae"] <= parent["macro_mae"] * (1 - config["mae_min_relative_gain"]),
        rmse=metric["macro_rmse"] <= parent["macro_rmse"] * (1 - config["rmse_min_relative_gain"]),
        nonregression=nonregression,
    )
    result = dict(
        status="IMPROVED_RESEARCH_CANDIDATE" if all(gates.values()) else "NO_GO_RESEARCH",
        identity=key,
        parameters=student.parameter_count,
        fit=fit,
        validation=metric,
        source_validation=parent,
        source_relative_mae_interval=interval,
        gates=gates,
        teacher_validation=teaching,
        wins_vs_malinois=win_summary(metric, teaching["models"]["malinois"]),
        changed_stem_tensors=changed,
        reload_max_delta=reload_delta,
        source_unchanged=True,
        labels_in_gradients=False,
        test_labels_parsed=False,
        test_inference=False,
        automatic_follow_on=False,
        release="NOT_READY",
        license_status="LOCAL_USE",
        runtime=dict(
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(0),
            training_precision=config["precision"],
            evaluation_precision="fp32",
            cudnn_tf32=False,
            matmul_tf32=False,
        ),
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
        raise ValueError("preserve existing run; explicit resume only")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("completed verified parent required")
    report = json.loads((PARENT / "report.json").read_text())
    if not all(sha256_file(p) == h for p, h in report["output_hashes"].items()):
        raise ValueError("parent nested output changed")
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
        "src/minimol/training/reg_dual_full.py",
        "src/minimol/reg_dual_runtime.py",
        "scripts/predict_reg_dual.py",
        "tests/unit/test_reg_dual_full.py",
        "tests/unit/test_reg_dual_runtime.py",
        "docs/Reg_Dual_Full_Protocol.md",
        config["teacher_manifest"],
        config["source_manifest"],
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
            automatic_follow_on=False,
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
                name="full_train_distillation",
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
