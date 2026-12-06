#!/usr/bin/env python3
"""Measured full-train cross-feature fusion of own backbones, no foreign teacher."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import paired_interval, regression_metrics
from minimol.models.reg_own_fusion import OwnFusionReg
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.reg_own_fusion_runtime import load_own_fusion
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training import reg_own_fusion_fit as engine
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.reg_array_train import predict
from minimol.training.reg_author_split_data import load_author_cache

ROOT = Path("artifacts/reg_own_fusion_v1")
PARENT = Path("artifacts/reg_dual_public_benchmark_v1")
CONFIG = Path("configs/evaluation/reg_own_fusion_v1.json")


def profile(model, data, size, lr):
    head = copy.deepcopy(model.fusion).train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    sample = {k: v[:size] for k, v in data.items()}
    elapsed = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(12):
        torch.cuda.synchronize()
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        mu = head(sample["construct"], sample["expanded"], sample["a"], sample["b"])
        loss = engine.objective(mu, sample)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite profile loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 4:
            elapsed.append(time.monotonic() - start)
    seconds = float(np.mean(elapsed))
    return dict(
        status="PASS",
        batch_size=size,
        mean_update_seconds=seconds,
        examples_per_second=size / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def gate(metric, source, config):
    return dict(
        mae=metric["macro_mae"] <= source["macro_mae"] * (1 - config["mae_gain"]),
        rmse=metric["macro_rmse"] <= source["macro_rmse"] * (1 - config["rmse_gain"]),
        cells=all(
            metric["per_cell"][c]["mae"]
            <= source["per_cell"][c]["mae"] * (1 + config["guard_regression"])
            for c in source["per_cell"]
        ),
        strata=all(
            metric["strata"][s]["mae"]
            <= source["strata"][s]["mae"] * (1 + config["guard_regression"])
            for s in source["strata"]
        ),
    )


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    deadline = time.monotonic() + config["stage_cap_seconds"] - 20
    device = torch.device("cuda:0")
    manifest, arrays = load_author_cache(config["cache"])
    if len(arrays["train"]["y"]) != 627661:
        raise ValueError("full measured train split required")
    base, source = load_ensemble(config["source_manifest"], device=device)
    source_info = json.loads(Path(config["source_manifest"]).read_text())
    component = source_info["components"]["construct"]
    checkpoint = (Path(config["source_manifest"]).parent / component["path"]).resolve()
    if sha256_file(checkpoint) != component["sha256"]:
        raise ValueError("own initialization changed")
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=False)["metadata"]
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    model = OwnFusionReg(base, width=config["width"], hidden=config["hidden"]).to(device).eval()
    if model.parameter_count > config["parameter_cap"]:
        raise ValueError("own model exceeds fixed size cap")
    before = {k: v.detach().cpu().clone() for k, v in model.base.state_dict().items()}
    bytes_needed = sum(len(a["y"]) for a in arrays.values()) * (384 + 144 + 3 + 3 + 3) * 4
    free, _ = torch.cuda.mem_get_info()
    if free < bytes_needed + 4 * 1024**3:
        atomic_json(
            ROOT / "report.json",
            dict(
                status="NOT_ADMITTED_MEMORY",
                cache_bytes=bytes_needed,
                free_bytes=free,
                training_performed=False,
            ),
        )
        return
    data = {}
    for split in ["train", "validation"]:
        atomic_json(ROOT / "progress.json", dict(phase="own_feature_cache", split=split))
        data[split] = engine.extract(
            model,
            arrays[split],
            scaler,
            device,
            deadline,
            progress=lambda rows: atomic_json(
                ROOT / "progress.json",
                dict(
                    phase="own_feature_cache", split=split, rows=rows, total=len(arrays[split]["y"])
                ),
            ),
        )
    source_mu = engine.outputs(model, data["validation"]).cpu().numpy()
    reference = regression_metrics(source_mu, arrays["validation"]["y"])
    with np.load(config["source_validation"]) as ref:
        if not np.array_equal(
            ref["sequence_hash"], arrays["validation"]["sequence_hash"]
        ) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
            raise ValueError("own-source validation identity changed")
        source_delta = float(np.abs(source_mu - ref["mu"]).max())
        if source_delta >= 1e-4:
            raise ValueError("zero fusion source reference parity failed")
    # Mixed-length subset preserves full native inference semantics.
    ids = np.r_[
        np.argsort(arrays["train"]["lengths"], kind="stable")[:64],
        np.flatnonzero(arrays["train"]["lengths"] == 200)[:64],
    ]
    probe = {k: v[ids] for k, v in arrays["train"].items()}
    native, _, _, _ = predict(model, probe, scaler, device, 128)
    cached = (
        model.forward_features({k: v[ids] for k, v in data["train"].items() if k != "y"})
        .detach()
        .cpu()
    )
    parity = float((native - cached).abs().max())
    if parity >= 1e-4:
        raise ValueError("mixed-length feature cache parity failed")
    cases = []
    for size in config["batch_candidates"]:
        try:
            case = profile(model, data["train"], size, config["lr"])
        except torch.cuda.OutOfMemoryError:
            case = dict(status="OOM", batch_size=size)
        cases.append(case)
        torch.cuda.empty_cache()
    passing = [
        c
        for c in cases
        if c["status"] == "PASS" and c["peak_bytes"] <= config["memory_cap_gib"] * 1024**3
    ]
    if not passing:
        atomic_json(
            ROOT / "report.json",
            dict(
                status="NOT_ADMITTED",
                reason="no valid profile",
                cases=cases,
                training_performed=False,
            ),
        )
        return
    selected = max(passing, key=lambda c: c["examples_per_second"])
    required = (
        int(np.ceil(len(data["train"]["y"]) / selected["batch_size"]))
        * config["epochs"]
        * selected["mean_update_seconds"]
        * 1.35
        + 60
    )
    admitted = dict(
        status="PASS" if required < deadline - time.monotonic() else "NOT_ADMITTED",
        cases=cases,
        batch_size=selected["batch_size"],
        required_seconds=required,
        remaining_seconds=deadline - time.monotonic(),
        horizon_cut=False,
    )
    atomic_json(ROOT / "admission.json", admitted)
    if admitted["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            dict(status="NOT_ADMITTED", admission=admitted, training_performed=False),
        )
        return
    config = dict(config, batch_size=admitted["batch_size"])
    atomic_json(ROOT / "training_config.json", config)

    def evaluate(mu, epoch):
        metric = regression_metrics(mu.cpu().numpy(), arrays["validation"]["y"])
        gates = gate(metric, reference, config)
        return dict(
            epoch=epoch, metrics=metric, gates=gates, quality_pass=epoch > 0 and all(gates.values())
        )

    fit, last_head = engine.fit(
        model,
        data["train"],
        data["validation"],
        config,
        deadline,
        evaluate,
        progress=lambda r: atomic_json(
            ROOT / "progress.json", dict(phase="measured_fusion_training", **r)
        ),
    )
    if not all(torch.equal(value.cpu(), before[k]) for k, value in model.base.state_dict().items()):
        raise ValueError("frozen own backbones changed")
    checkpoint = ROOT / "candidate.pt"
    meta = dict(
        model_family="own_cross_fusion_v1",
        parameters=model.parameter_count,
        width=config["width"],
        hidden=config["hidden"],
        published_malinois_component=False,
        foreign_teacher_in_this_run=False,
        clean_from_scratch=False,
        test_labels_used=False,
        license_status="LOCAL_USE",
        scaler=metadata["scaler"],
        source_own_manifest_sha256=sha256_file(config["source_manifest"]),
        source_components=source_info["components"],
        source_training_lineage="Own checkpoints retain earlier feature-transfer history; not a clean scratch claim",
        source_model_id=source["model_id"],
        fit=fit,
        export_role="VALIDATION_GATED_RESEARCH"
        if fit["quality_pass"]
        else "FAILED_FINAL_CANDIDATE",
    )
    torch.save(
        dict(
            model_state={k: v.detach().cpu() for k, v in model.state_dict().items()}, metadata=meta
        ),
        checkpoint,
    )
    torch.save(last_head, ROOT / "final_head.pt")
    selected_mu = engine.outputs(model, data["validation"]).cpu().numpy()
    metric = regression_metrics(selected_mu, arrays["validation"]["y"])
    native, _, _, _ = predict(model, probe, scaler, device, 128)
    cached = (
        model.forward_features({k: v[ids] for k, v in data["train"].items() if k != "y"})
        .detach()
        .cpu()
    )
    post_delta = float((native - cached).abs().max())
    loaded, _ = load_own_fusion(checkpoint, sha256_file(checkpoint), device)
    reloaded, _, _, _ = predict(loaded, probe, scaler, device, 128)
    reload_delta = float((native - reloaded).abs().max())
    if max(post_delta, reload_delta) >= 1e-4:
        raise ValueError("final native/cache/self-contained reload parity failed")
    np.savez_compressed(
        ROOT / "validation_predictions.npz",
        mu=selected_mu,
        y=arrays["validation"]["y"],
        sequence_hash=arrays["validation"]["sequence_hash"],
        locus_group=arrays["validation"]["locus_group"],
    )
    interval = paired_interval(
        np.abs(selected_mu - arrays["validation"]["y"]).mean(1),
        np.abs(source_mu - arrays["validation"]["y"]).mean(1),
        arrays["validation"]["locus_group"],
    )
    result = dict(
        status="IMPROVED_OWN_RESEARCH_CANDIDATE" if fit["quality_pass"] else "NO_GO_RESEARCH",
        parameters=model.parameter_count,
        source_parameters=base.parameter_count,
        trainable_parameters=sum(p.numel() for p in model.fusion.parameters()),
        source_validation=reference,
        validation=metric,
        fit=fit,
        source_relative_mae_interval=interval,
        frozen_base_unchanged=True,
        zero_source_max_delta=source_delta,
        initial_cache_max_delta=parity,
        final_cache_max_delta=post_delta,
        reload_max_delta=reload_delta,
        full_train_rows=len(data["train"]["y"]),
        foreign_model_loaded=False,
        foreign_teacher_targets_used=False,
        source_lineage="Own trained backbones, inherited earlier feature transfer; not newly trained from scratch",
        test_labels_parsed=False,
        test_inference=False,
        feature_cache_persisted=False,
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
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        worker(config)
        return
    if ROOT.exists():
        raise ValueError("immutable single bounded architecture run; no silent rerun")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("verified completed budget parent required")
    parent_report = json.loads((PARENT / "report.json").read_text())
    if not all(sha256_file(p) == h for p, h in parent_report["output_hashes"].items()):
        raise ValueError("parent prediction receipt changed")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("insufficient original allocation")
    files = [
        __file__,
        str(CONFIG),
        "docs/Reg_Own_Fusion_Protocol.md",
        "src/minimol/models/reg_own_fusion.py",
        "src/minimol/reg_own_fusion_runtime.py",
        "src/minimol/training/reg_own_fusion_fit.py",
        "tests/unit/test_reg_own_fusion.py",
        config["source_manifest"],
        config["source_validation"],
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
            ancestry_hashing_may_read_old_foreign_artifact_bytes=True,
            automatic_follow_on=False,
        ),
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            dict(
                name="own_cross_feature_fusion",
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
