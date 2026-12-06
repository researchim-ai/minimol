#!/usr/bin/env python3
"""Measured-MAE paired control after donor-prefix strong-signal regression."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path("artifacts/reg_construct_prefix_supervised_v1")
PARENT = Path("artifacts/reg_construct_prefix_v1")
CONFIG = Path("configs/evaluation/reg_construct_prefix_supervised_v1.json")
TEACHER = Path("artifacts/reg_construct_own_distill_v2")


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    from minimol.data.normalize import LabelScaler
    from minimol.models.construct_prefix import ConstructPrefixReg
    from minimol.reg_ensemble_runtime import load_ensemble
    from minimol.seeding import set_seed
    from minimol.training.checkpoint import save_checkpoint
    from minimol.training.construct_prefix_supervised_fit import fit_head
    from minimol.training.loop import move_batch
    from minimol.training.reg_activity_corrector import score
    from minimol.training.reg_array_train import make_loader, predict
    from minimol.training.reg_author_split_data import load_author_cache
    from minimol.training.reg_selective_finish import ci_delta

    ledger = json.loads((ROOT / "budget_ledger.json").read_text())
    state = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + ledger["short_cap_seconds"] - state["elapsed_seconds"] - 10
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = True
    _, arrays = load_author_cache(config["cache"])
    if not all(np.asarray(ar["mask"]).all() for ar in arrays.values()):
        raise ValueError("this feature diagnostic requires complete measured assay rows")
    teacher_info = json.loads((TEACHER / "teacher.json").read_text())
    if (
        sha256_file(TEACHER / "teacher_train.npy") != teacher_info["teacher_train_sha256"]
        or sha256_file(Path(config["cache"]) / "train/sequence_hash.npy")
        != teacher_info["identity"]["train_order"]
    ):
        raise ValueError("teacher/train identity mismatch")
    donor, _ = load_ensemble("configs/models/reg_ensemble_research_v1.json", "cpu")
    if sha256_file(config["source"]) != config["source_sha256"]:
        raise ValueError("best compact source changed")
    blob = torch.load(config["source"], map_location="cpu", weights_only=False)
    if blob["metadata"].get("test_labels_used") is not False:
        raise ValueError("train-only base required")
    donor.construct.load_state_dict(blob["model_state"])
    model = ConstructPrefixReg(donor.construct, donor.expanded.primary.encoder).to("cuda:0").eval()
    del donor
    scaler = LabelScaler().load_state_dict(blob["metadata"]["scaler"])
    probe = {k: v[:512] for k, v in arrays["train"].items()}
    batches = list(make_loader(probe, scaler, batch_size=128))

    @torch.inference_mode()
    def parts(batch):
        batch = move_batch(batch, torch.device("cuda:0"))
        mask = None if batch["full_length_batch"] else batch["pad_mask"]
        return model.base(batch["x"], mask), model.prefix_features(batch["x"], mask)

    for batch in batches[:2]:
        parts(batch)
    torch.cuda.synchronize()
    tick = time.monotonic()
    for batch in batches:
        parts(batch)
    torch.cuda.synchronize()
    rate = len(probe["y"]) / (time.monotonic() - tick)
    required = sum(len(ar["y"]) for ar in arrays.values()) / rate * 1.3 + 80
    admitted = required < deadline - time.monotonic()
    atomic_json(
        ROOT / "admission.json",
        {
            "status": "PASS" if admitted else "NOT_ADMITTED",
            "examples_per_second": rate,
            "required_seconds": required,
            "remaining_seconds": deadline - time.monotonic(),
            "parameters": model.parameter_count,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
    )
    if not admitted:
        atomic_json(ROOT / "report.json", {"status": "NOT_ADMITTED", "test_labels_opened": False})
        return
    data = {}
    for split, ar in arrays.items():
        features = torch.empty((len(ar["y"]), 576), device="cuda:0")
        mu = torch.empty((len(ar["y"]), 3), device="cuda:0")
        digest = hashlib.sha256()
        cursor = 0
        for batch in make_loader(ar, scaler, batch_size=128):
            if time.monotonic() > deadline - 70:
                atomic_json(
                    ROOT / "report.json",
                    {"status": "INCOMPLETE_FEATURE_CACHE", "test_labels_opened": False},
                )
                return
            a, b = parts(batch)
            features[cursor : cursor + len(a)] = b
            mu[cursor : cursor + len(a)] = a
            digest.update(a.cpu().numpy().tobytes())
            digest.update(b.cpu().numpy().tobytes())
            cursor += len(a)
            if cursor % 64000 == 0:
                atomic_json(
                    ROOT / "progress.json", {"phase": "features", "split": split, "rows": cursor}
                )
        data[split] = {
            "features": features,
            "base_mu": mu,
            "y": torch.tensor(np.asarray(ar["y"]), device="cuda:0", dtype=torch.float32),
        }
        atomic_json(
            ROOT / (split + "_features.json"),
            {"rows": cursor, "feature_sha256": digest.hexdigest(), "disk_cache_written": False},
        )
    data["train"]["teacher_mu"] = torch.tensor(
        np.load(TEACHER / "teacher_train.npy"), device="cuda:0"
    )
    data["train"]["probe_ids"] = torch.tensor(
        np.argsort(arrays["train"]["sequence_hash"], kind="stable")[:8192], device="cuda:0"
    )
    with np.load(config["source_validation"]) as source:
        for key in ["y", "sequence_hash", "locus_group"]:
            if not np.array_equal(source[key], arrays["validation"][key]):
                raise ValueError("base validation identity mismatch")
        delta = np.abs(data["validation"]["base_mu"].cpu().numpy() - source["mu"])
        if delta.max() > 0.005 or delta.mean() > 0.0005:
            raise ValueError("base prediction parity failed")
    old = json.loads(Path("configs/evaluation/reg_construct_own_distill_v2.json").read_text())
    with np.load(old["saved_current_validation"]) as a, np.load(old["saved_other_validation"]) as b:
        for record in [a, b]:
            if not np.array_equal(record["y"], arrays["validation"]["y"]) or not np.array_equal(
                record["locus_group"], arrays["validation"]["locus_group"]
            ):
                raise ValueError("teacher validation identity mismatch")
        data["validation"]["teacher_mu"] = torch.tensor(
            (a["mu"] + b["summary"]) * 0.5, device="cuda:0"
        )
    fit = fit_head(model.correction, data["train"], data["validation"], config, deadline)
    model.eval()
    metadata = dict(
        blob["metadata"],
        model_family="construct_donor_prefix",
        current_stage_objective="measured_MAE_only",
        current_stage_teacher_gradient=False,
        parameters=model.parameter_count,
        source_sha256=config["source_sha256"],
        frozen_base=True,
        trainable_parameters=18563,
        donor_manifest_sha256=sha256_file("configs/models/reg_ensemble_research_v1.json"),
        test_labels_used=False,
    )
    save_checkpoint(ROOT / "candidate.pt", model, None, metadata)
    # Export reload and full validation forward, independently of feature fitting.
    exported = torch.load(ROOT / "candidate.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(exported["model_state"])
    mu, _, y, _ = predict(model, arrays["validation"], scaler, torch.device("cuda:0"), 128)
    with torch.inference_mode():
        cached = data["validation"]["base_mu"] + model.correction(data["validation"]["features"])
    diff = np.abs(mu.numpy() - cached.cpu().numpy())
    if (
        diff.max() > 0.005
        or diff.mean() > 0.0005
        or abs(score(mu, y)["mae"] - fit["best"]["mae"]) > 1e-5
    ):
        raise ValueError("end-to-end export parity failed")
    metric = score(mu, y)
    ci = ci_delta(
        mu.numpy() - y.numpy(),
        data["validation"]["base_mu"].cpu().numpy() - y.numpy(),
        arrays["validation"]["locus_group"],
    )
    base = fit["initial"]
    other = json.loads((PARENT / "report.json").read_text())["fit"]["best"]
    promising = (
        fit["status"] == "COMPLETED"
        and metric["mae"] <= min(base["mae"], other["mae"]) * 0.9975
        and ci[1] < 0
        and all(
            a <= b * 1.005
            for a, b in zip(metric["per_cell_mae"], base["per_cell_mae"], strict=True)
        )
        and all(
            metric["strata_mae"][s] <= base["strata_mae"][s] * 1.005
            for s in ["weak", "moderate", "strong"]
        )
    )
    np.savez_compressed(
        ROOT / "validation_predictions.npz",
        mu=mu.numpy(),
        y=y.numpy(),
        sequence_hash=arrays["validation"]["sequence_hash"],
        locus_group=arrays["validation"]["locus_group"],
    )
    atomic_json(
        ROOT / "report.json",
        {
            "status": "PROMISING_PILOT"
            if promising
            else "NO_GO_PILOT"
            if fit["status"] == "COMPLETED"
            else "INCOMPLETE_NOT_COMPARABLE",
            "fit": fit,
            "verified_end_to_end": metric,
            "parameters": model.parameter_count,
            "candidate_minus_base_group_CI95": ci,
            "previous_KD_prefix_best": other,
            "training_objective": "measured_MAE_only",
            "parity": {"max_abs": float(diff.max()), "mean_abs": float(diff.mean())},
            "test_labels_opened": False,
            "release": "NOT_READY",
            "automatic_follow_on": False,
            "output_hashes": {
                str(p): sha256_file(p)
                for p in [ROOT / "candidate.pt", ROOT / "validation_predictions.npz"]
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    if args.worker:
        worker(config)
        return
    if ROOT.exists():
        raise ValueError("preserve this short non-resumable diagnostic, no budget reset")
    parent, status = verify_receipts(PARENT)
    result = json.loads((PARENT / "report.json").read_text())
    if status["status"] != "completed" or result["status"] != "NO_GO_PILOT":
        raise ValueError("requires reviewed completed negative KD-prefix pilot")
    cap = (
        json.loads((PARENT / "budget_ledger.json").read_text())["short_cap_seconds"]
        - status["elapsed_seconds"]
    )
    if cap < 240:
        raise ValueError("not enough time remains within original shared1200s allowance")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < cap:
        raise ValueError("original allocation exhausted")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/models/construct_prefix.py",
        "src/minimol/training/construct_prefix_supervised_fit.py",
        "tests/unit/test_construct_prefix.py",
        "tests/unit/test_construct_prefix_supervised_fit.py",
        "docs/Reg_Prefix_Correction_Candidate.md",
        "docs/Reg_Prefix_Supervised_Control.md",
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
        config["source"],
        config["source_validation"],
    ]
    inputs = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(
        ROOT / "budget_ledger.json",
        {
            "new_allocation_seconds": 0,
            "short_cap_seconds": cap,
            "remaining_original_allocation_seconds": remaining,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "shared_cap_seconds": 1200,
            "budget_reset": False,
            "gpu": "0",
            "automatic_follow_on": False,
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=inputs,
        max_wall_seconds=cap,
        jobs=[
            {
                "name": "prefix",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": cap - 10,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
