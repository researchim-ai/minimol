#!/usr/bin/env python3
"""One fixed dual-teacher adaptation, no test inference or label parsing."""

import argparse
import copy
import importlib.util
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import paired_interval, regression_metrics, win_summary
from minimol.models.reg_published_malinois import PublishedMalinois
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.reg_folded_runtime import load_folded
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training import lowrank_branch_fit as cache_engine
from minimol.training import lowrank_dual_teacher as engine
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.lowrank_output_search import repair_indices
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path("artifacts/reg_dual_teacher_v1")
PARENT = Path("artifacts/reg_encoder_mix20_benchmark_v1")
CONFIG = Path("configs/evaluation/reg_dual_teacher_v1.json")


def helpers():
    spec = importlib.util.spec_from_file_location(
        "dual_teacher_save_helpers", "scripts/run_reg_lowrank_fold.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile(model, data, config, batch_size):
    disposable = copy.deepcopy(model)
    _, params = engine.configure(disposable, config["block_index"])
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0)
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    for step in range(7):
        torch.cuda.synchronize()
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        values = cache_engine.from_features(
            disposable, data, slice(0, batch_size), config["block_index"]
        )
        loss = (values - data["target"][:batch_size]).square().mean()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite profile")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 2:
            elapsed.append(time.monotonic() - started)
    seconds = float(np.mean(elapsed))
    return dict(
        status="PASS",
        batch_size=batch_size,
        mean_update_seconds=seconds,
        examples_per_second=batch_size / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def admit(cases, config, remaining):
    cases_ok = [c for c in cases if c["status"] == "PASS" and c["peak_bytes"] <= 20 * 1024**3]
    if not cases_ok:
        return dict(status="NOT_ADMITTED", reason="no memory safe batch", cases=cases)
    selected = max(cases_ok, key=lambda c: c["examples_per_second"])
    steps = math.ceil(config["train_rows"] / selected["batch_size"]) * config["epochs"]
    required = selected["mean_update_seconds"] * steps * 1.35 + 100
    return dict(
        status="PASS" if required < remaining else "NOT_ADMITTED",
        batch_size=selected["batch_size"],
        steps=steps,
        required_seconds=required,
        remaining_seconds=remaining,
        horizon_cut=False,
        cases=cases,
    )


def worker(config):
    started = time.monotonic()
    deadline = started + config["stage_cap_seconds"] - 15
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    set_seed(config["seed"])
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    source = json.loads(Path(config["source_manifest"]).read_text())
    model, metadata = load_folded(source["checkpoint"], source["sha256"], device)
    if sha256_file(config["malinois_checkpoint"]) != config["malinois_sha256"]:
        raise ValueError("Malinois checkpoint changed")
    own, _ = load_ensemble(config["teacher_manifest"], device=device)
    malinois = PublishedMalinois().to(device).eval()
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    cache_bytes = (config["train_rows"] + config["probe_rows"]) * 432 * 200 * 4
    free, _ = torch.cuda.mem_get_info()
    if free < cache_bytes + 7 * 1024**3:
        atomic_json(
            ROOT / "report.json",
            dict(
                status="NOT_ADMITTED_MEMORY",
                free_bytes=free,
                cache_bytes=cache_bytes,
                training_performed=False,
                test_labels_parsed=False,
            ),
        )
        return
    _, arrays = load_author_cache(config["cache"])
    order = np.argsort(arrays["train"]["sequence_hash"], kind="stable")
    ids = repair_indices(order, wide_rows=config["train_rows"], probe_rows=config["probe_rows"])
    if set(ids["wide"]) & set(ids["probe"]):
        raise ValueError("train repair/probe overlap")
    parts = {
        name: {k: v[ids[key]] for k, v in arrays["train"].items()}
        for name, key in [("train", "wide"), ("probe", "probe")]
    }
    h = helpers()
    data, diagnosis = {}, {}
    for name, part in parts.items():
        atomic_json(ROOT / "progress.json", dict(phase="cache_and_diagnosis", split=name))
        data[name] = cache_engine.extract(
            model, part, scaler, device, config["block_index"], deadline - 100
        )
        own_mu = h.input_outputs(own, part, scaler, device)
        published_mu = h.input_outputs(malinois, part, scaler, device)
        target = engine.fixed_target(own_mu, published_mu)
        data[name]["target"] = target.to(device)
        choices = {
            "source": data[name]["initial_mu"].cpu().numpy(),
            "own_teacher": own_mu.numpy(),
            "malinois_teacher": published_mu.numpy(),
            "fixed_dual_teacher": target.numpy(),
        }
        diagnosis[name] = {
            key: regression_metrics(value, part["y"]) for key, value in choices.items()
        }
        np.savez_compressed(
            ROOT / f"{name}_diagnosis.npz",
            **choices,
            y=part["y"],
            sequence_hash=part["sequence_hash"],
            locus_group=part["locus_group"],
        )
    atomic_json(ROOT / "train_diagnosis.json", diagnosis)
    del own, malinois, own_mu, published_mu, target
    torch.cuda.empty_cache()
    parity = float(
        (
            cache_engine.outputs(model, data["probe"], config["block_index"])
            - data["probe"]["initial_mu"]
        )
        .abs()
        .max()
    )
    if parity >= 1e-4:
        raise ValueError("initial full-DNA feature cache parity failed")
    cases = []
    for size in config["batch_candidates"]:
        try:
            case = profile(model, data["train"], config, size)
        except torch.cuda.OutOfMemoryError:
            case = dict(status="OOM", batch_size=size)
        cases.append(case)
        torch.cuda.empty_cache()
    admission = admit(cases, config, deadline - time.monotonic())
    atomic_json(ROOT / "admission.json", admission)
    if admission["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            dict(
                status="NOT_ADMITTED",
                admission=admission,
                training_performed=False,
                test_labels_parsed=False,
            ),
        )
        return
    config = dict(config, batch_size=admission["batch_size"])
    atomic_json(ROOT / "training_config.json", config)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    fit = engine.fit(
        model,
        data["train"],
        data["probe"],
        config,
        deadline,
        progress=lambda record: atomic_json(
            ROOT / "progress.json", dict(phase="training", **record)
        ),
    )
    prefixes = tuple(
        f"expanded.primary.encoder.blocks.{config['block_index']}.{name}."
        for name in ["mix", "output"]
    )
    frozen_count, changed_count = 0, 0
    for name, value in model.state_dict().items():
        if not name.startswith(prefixes):
            if not torch.equal(value.cpu(), before[name]):
                raise ValueError("frozen state changed: " + name)
            frozen_count += 1
        elif not torch.equal(value.cpu(), before[name]):
            changed_count += 1
    if (
        model.parameter_count != source["parameters"]
        or model.parameter_count > config["parameter_cap"]
    ):
        raise ValueError("parameter count changed or cap exceeded")
    blob = torch.load(source["checkpoint"], map_location="cpu", weights_only=False)
    checkpoint = ROOT / "candidate.pt"
    details = {
        "recipe": "fixed_own_plus_published_malinois_distillation",
        "source_checkpoint_sha256": source["sha256"],
        "malinois_sha256": config["malinois_sha256"],
        "teacher_blend": [0.5, 0.5],
        "labels_in_gradients": False,
        "fit": fit,
    }
    h.save_model(checkpoint, model, blob["specs"], blob["folds"], metadata, details)
    model, _ = load_folded(checkpoint, sha256_file(checkpoint), "cuda:0")
    direct = h.input_outputs(model, parts["probe"], scaler, device).to(device)
    post_parity = float(
        (
            direct
            - cache_engine.outputs(
                model, data["probe"], config["block_index"], config["batch_size"]
            )
        )
        .abs()
        .max()
    )
    if post_parity >= 1e-4:
        raise ValueError("final checkpoint reload/full DNA parity failed")
    atomic_json(ROOT / "progress.json", dict(phase="validation"))
    mu, _, _, mask = predict(model, arrays["validation"], scaler, device, 128)
    if not bool(mask.all()):
        raise ValueError("incomplete validation assay observations")
    h.save_predictions(ROOT / "validation_predictions.npz", mu, arrays["validation"])
    y = arrays["validation"]["y"]
    candidate = regression_metrics(mu.numpy(), y)
    refs, values = {}, {}
    for name, path in [
        ("source", source["validation_predictions"]),
        ("malinois", config["malinois_validation"]),
        ("own_teacher", config["own_validation"]),
    ]:
        with np.load(path) as ref:
            if not np.array_equal(
                ref["sequence_hash"], arrays["validation"]["sequence_hash"]
            ) or not np.array_equal(ref["y"], y):
                raise ValueError("validation reference identity mismatch: " + name)
            values[name] = ref["mu"].copy()
            refs[name] = dict(
                metrics=regression_metrics(ref["mu"], y),
                mae_interval=paired_interval(
                    np.abs(mu.numpy() - y).mean(1),
                    np.abs(ref["mu"] - y).mean(1),
                    arrays["validation"]["locus_group"],
                ),
            )
    mixture = engine.fixed_target(
        torch.from_numpy(values["own_teacher"]), torch.from_numpy(values["malinois"])
    ).numpy()
    refs["dual_teacher_descriptive_only"] = dict(metrics=regression_metrics(mixture, y))
    parent = refs["source"]["metrics"]
    guard = config["guard_max_relative_regression"]
    guards = all(
        candidate["per_cell"][c]["mae"] <= parent["per_cell"][c]["mae"] * (1 + guard)
        for c in parent["per_cell"]
    ) and all(
        candidate["strata"][s]["mae"] <= parent["strata"][s]["mae"] * (1 + guard)
        for s in parent["strata"]
    )
    gates = dict(
        completed=fit["status"] == "COMPLETED" and fit["best_epoch"] > 0,
        mae=candidate["macro_mae"] <= parent["macro_mae"] * (1 - config["mae_min_relative_gain"]),
        rmse=candidate["macro_rmse"]
        <= parent["macro_rmse"] * (1 - config["rmse_min_relative_gain"]),
        nonregression=guards,
    )
    result = dict(
        status="IMPROVED_RESEARCH_CANDIDATE"
        if all(gates.values())
        else "NO_GO_RESEARCH"
        if fit["status"] == "COMPLETED"
        else "INCOMPLETE_NOT_COMPARABLE",
        parameters=model.parameter_count,
        fit=fit,
        validation=candidate,
        references=refs,
        gates=gates,
        wins_vs_malinois=win_summary(candidate, refs["malinois"]["metrics"]),
        frozen_state_tensors_verified=frozen_count,
        changed_state_tensors=changed_count,
        initial_cache_max_delta=parity,
        final_cache_max_delta=post_parity,
        train_rows=config["train_rows"],
        probe_rows=config["probe_rows"],
        recipe=details["recipe"],
        published_teacher_used=True,
        teacher_blend=[0.5, 0.5],
        labels_in_gradients=False,
        test_labels_parsed=False,
        test_inference=False,
        ancestry_receipt_hashing=True,
        cache_persisted=False,
        strict_fp32=True,
        source_unchanged=sha256_file(source["checkpoint"]) == source["sha256"],
        automatic_follow_on=False,
        release="NOT_READY",
        license_status="LOCAL_USE",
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
        raise ValueError("preserve prior run; explicit resume only")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("verified completed benchmark parent required")
    parent_report = json.loads((PARENT / "report.json").read_text())
    for p, digest in parent_report["output_hashes"].items():
        if sha256_file(p) != digest:
            raise ValueError("parent output changed")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("insufficient original allocation")
    source = json.loads(Path(config["source_manifest"]).read_text())
    files = [
        __file__,
        str(CONFIG),
        "docs/Reg_Dual_Teacher_Protocol.md",
        "src/minimol/training/lowrank_dual_teacher.py",
        "tests/unit/test_lowrank_dual_teacher.py",
        "src/minimol/training/lowrank_branch_fit.py",
        config["source_manifest"],
        source["checkpoint"],
        config["teacher_manifest"],
        config["malinois_checkpoint"],
        config["malinois_validation"],
        config["own_validation"],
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
            authorization="user maximally improve compact model; bounded fixed dual-teacher encoder recipe, train/validation only",
        ),
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            dict(
                name="dual_teacher_encoder",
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
