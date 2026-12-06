#!/usr/bin/env python3
"""One train-neighbourhood distillation pilot, capped end-to-end on GPU0."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.construct_neighborhood import SYMBOLS, canonical_hash, mutate_train
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path("artifacts/reg_construct_neighborhood_v1")
PARENT = Path("artifacts/reg_construct_loss_pair_recovery_v1")
PREVIOUS = Path("artifacts/reg_construct_teacher_regression_v1")
TEACHER = Path("artifacts/reg_construct_own_distill_v2")
CONFIG = Path("configs/evaluation/reg_construct_neighborhood_v1.json")


def assess(fit, previous):
    old = previous["fit"]
    strongest = previous["previous_weak_distillation"]
    complete = (
        fit["epochs"] == old["epochs"]
        and fit["steps"] == old["steps"]
        and fit["reason"] == "max_epochs"
    )
    metric = fit["best"]
    gain = metric["mae"] <= min(old["best"]["mae"], strongest["mae"]) * 0.9975
    guarded = all(
        a <= b * 1.005
        for a, b in zip(metric["per_cell_mae"], old["best"]["per_cell_mae"], strict=True)
    ) and all(
        metric["strata_mae"][s] <= old["best"]["strata_mae"][s] * 1.005
        for s in ["weak", "moderate", "strong"]
    )
    return complete, gain and guarded


@torch.inference_mode()
def teacher_batch(model, codes, lengths, start, batch_size=128):
    rows = np.array(codes[start : start + batch_size], dtype=np.int64)
    x = torch.nn.functional.one_hot(torch.from_numpy(rows), 5).permute(0, 2, 1).float().to("cuda:0")
    valid = torch.tensor(
        np.arange(rows.shape[1])[None, :]
        < np.asarray(lengths[start : start + batch_size])[:, None],
        device="cuda:0",
    )
    output = model(x, None if bool(valid.all()) else valid)
    if not torch.isfinite(output).all():
        raise ValueError("nonfinite surrogate predictions")
    return output.float().cpu().numpy()


def prepare(arrays, config, deadline):
    from minimol.reg_ensemble_runtime import load_ensemble

    folder = ROOT / "neighborhood"
    if (folder / "manifest.json").exists():
        manifest = json.loads((folder / "manifest.json").read_text())
        expected = {
            "version": "train_snv_neighborhood_v1",
            "rows": len(arrays["train"]["y"]),
            "source_sha256": sha256_file(Path(config["cache"]) / "train/sequence_hash.npy"),
            "original_teacher_sha256": sha256_file(TEACHER / "teacher_train.npy"),
            "teacher_manifest_sha256": sha256_file("configs/models/reg_ensemble_research_v1.json"),
            "mutation_seed": config["mutation_seed"],
            "mutation_fraction": config["mutation_fraction"],
        }
        if any(manifest.get(k) != v for k, v in expected.items()):
            raise ValueError("neighborhood cache provenance mismatch")
        if set(manifest["hashes"]) != {"codes.npy", "mutation_count.npy", "teacher_mu.npy"}:
            raise ValueError("neighborhood cache hash coverage incomplete")
        for name, digest in manifest["hashes"].items():
            if sha256_file(folder / name) != digest:
                raise ValueError("neighborhood cache changed")
        return manifest
    if folder.exists():
        raise ValueError("preserve incomplete cache; no silent overwrite")
    train, val = arrays["train"], arrays["validation"]
    folder.mkdir()
    blocked = {
        canonical_hash(SYMBOLS[row[: int(n)]].tobytes())
        for row, n in zip(val["codes"], val["lengths"], strict=True)
    }
    test_inputs = 0
    # Explicit sequence-only exclusion. No test activity/SE/metric column is read.
    for path in sorted(Path("data/raw/malinois/data").glob("test-*.parquet")):
        for sequence in pq.read_table(path, columns=["sequence"]).column("sequence").to_pylist():
            blocked.add(canonical_hash(sequence.strip().upper()))
            test_inputs += 1
    if not test_inputs:
        raise ValueError("test input-only exclusion source required")
    codes, counts, audit = mutate_train(
        train["codes"],
        train["lengths"],
        blocked,
        config["mutation_seed"],
        config["mutation_fraction"],
    )
    np.save(folder / "codes.npy", codes, allow_pickle=False)
    np.save(folder / "mutation_count.npy", counts, allow_pickle=False)
    model, manifest = load_ensemble("configs/models/reg_ensemble_research_v1.json", "cuda:0")
    model.requires_grad_(False).eval()
    # Identical teacher and original train order, checked numerically before any
    # new pseudo-target can be used for optimization.
    clean = np.concatenate(
        [teacher_batch(model, train["codes"], train["lengths"], i) for i in range(0, 1024, 128)]
    )
    cached = np.load(TEACHER / "teacher_train.npy", mmap_mode="r")[:1024]
    delta = np.abs(clean - cached)
    parity = {"rows": 1024, "max_abs": float(delta.max()), "mean_abs": float(delta.mean())}
    if parity["max_abs"] > 0.005 or parity["mean_abs"] > 0.0005:
        raise ValueError("original teacher/train-order parity failed")
    for i in range(2):
        teacher_batch(model, codes, train["lengths"], i * 128)
    torch.cuda.synchronize()
    started = time.monotonic()
    for i in range(4):
        teacher_batch(model, codes, train["lengths"], i * 128)
    torch.cuda.synchronize()
    rate = 512 / (time.monotonic() - started)
    previous_status = json.loads((PREVIOUS / "execution/status.json").read_text())
    required = len(codes) / rate * 1.3 + previous_status["elapsed_seconds"] * 1.2 + 90
    admitted = required < deadline - time.monotonic()
    atomic_json(
        ROOT / "admission.json",
        {
            "status": "PASS" if admitted else "NOT_ADMITTED",
            "teacher_examples_per_second": rate,
            "required_remaining_seconds": required,
            "remaining_seconds": deadline - time.monotonic(),
            "teacher_parity": parity,
            "mutations": audit,
            "test_input_only_exclusion_rows": test_inputs,
            "test_labels_opened": False,
        },
    )
    if not admitted:
        return None
    target = np.lib.format.open_memmap(
        folder / "teacher_mu.npy", mode="w+", dtype=np.float32, shape=train["y"].shape
    )
    for start in range(0, len(codes), 128):
        if time.monotonic() > deadline - previous_status["elapsed_seconds"] * 1.1 - 90:
            raise TimeoutError(
                "cache generation exceeded admitted estimate; no partial-cache training"
            )
        target[start : start + 128] = teacher_batch(model, codes, train["lengths"], start)
        if start % (128 * 500) == 0:
            atomic_json(
                ROOT / "cache_progress.json",
                {"completed": min(start + 128, len(codes)), "rows": len(codes)},
            )
    # Failed/nonmutable variants are never sampled as augmentations.
    target[counts == 0] = np.load(TEACHER / "teacher_train.npy", mmap_mode="r")[counts == 0]
    target.flush()
    output = {
        "version": "train_snv_neighborhood_v1",
        "rows": len(codes),
        "audit": audit,
        "source_sha256": sha256_file(Path(config["cache"]) / "train/sequence_hash.npy"),
        "original_teacher_sha256": sha256_file(TEACHER / "teacher_train.npy"),
        "teacher_manifest_sha256": sha256_file("configs/models/reg_ensemble_research_v1.json"),
        "teacher_components": manifest["components"],
        "teacher_parity": parity,
        "mutation_seed": config["mutation_seed"],
        "mutation_fraction": config["mutation_fraction"],
        "test_input_sequences_read_only_for_exclusion": test_inputs,
        "test_labels_opened": False,
        "outcome_kind": "surrogate_prediction",
        "experimental_labels_generated": 0,
        "hashes": {p.name: sha256_file(p) for p in folder.glob("*.npy")},
    }
    atomic_json(folder / "manifest.json", output)
    del model, target, codes
    torch.cuda.empty_cache()
    return output


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    from minimol.training.construct_neighborhood_finish import refine
    from minimol.training.reg_author_split_data import load_author_cache
    from minimol.training.reg_selective_finish import ci_delta

    state = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + 1200 - state["elapsed_seconds"] - 30
    torch.backends.cudnn.benchmark = True
    _, arrays = load_author_cache(config["cache"])
    original_teacher = json.loads((TEACHER / "teacher.json").read_text())
    if (
        sha256_file(TEACHER / "teacher_train.npy") != original_teacher["teacher_train_sha256"]
        or sha256_file(config["source"]) != original_teacher["identity"]["source"]
        or sha256_file(Path(config["cache"]) / "train/sequence_hash.npy")
        != original_teacher["identity"]["train_order"]
    ):
        raise ValueError("original source/teacher/order mismatch")
    previous_config = json.loads(
        Path("configs/evaluation/reg_construct_teacher_regression_v1.json").read_text()
    )
    for key in ["source", "seed", "epochs", "batch_size", "precision", "lr", "patience", "cache"]:
        if config[key] != previous_config[key]:
            raise ValueError("historical refinement recipe mismatch")
    manifest = prepare(arrays, config, deadline)
    if manifest is None:
        atomic_json(ROOT / "report.json", {"status": "NOT_ADMITTED", "test_labels_opened": False})
        return
    for split in arrays:
        arrays[split] = dict(arrays[split])
    arrays["train"].update(
        teacher_mu=np.load(TEACHER / "teacher_train.npy", mmap_mode="r"),
        mutant_codes=np.load(ROOT / "neighborhood/codes.npy", mmap_mode="r"),
        mutation_count=np.load(ROOT / "neighborhood/mutation_count.npy", mmap_mode="r"),
        mutant_teacher_mu=np.load(ROOT / "neighborhood/teacher_mu.npy", mmap_mode="r"),
    )
    old_config = json.loads(
        Path("configs/evaluation/reg_construct_own_distill_v2.json").read_text()
    )
    with (
        np.load(old_config["saved_current_validation"]) as a,
        np.load(old_config["saved_other_validation"]) as b,
    ):
        for record in [a, b]:
            if not np.array_equal(record["y"], arrays["validation"]["y"]) or not np.array_equal(
                record["locus_group"], arrays["validation"]["locus_group"]
            ):
                raise ValueError("validation teacher order mismatch")
        arrays["validation"]["teacher_mu"] = (
            a["mu"].astype(float) + b["summary"].astype(float)
        ) * 0.5
    fit_config = dict(
        config,
        reference=original_teacher["reference"],
        neighborhood_manifest_sha256=sha256_file(ROOT / "neighborhood/manifest.json"),
        original_teacher_sha256=original_teacher["teacher_train_sha256"],
    )
    fit = refine(fit_config, arrays, ROOT / "fit", deadline)
    previous = json.loads((PREVIOUS / "report.json").read_text())
    complete, promising = assess(fit, previous)
    with (
        np.load(ROOT / "fit/validation_predictions.npz") as a,
        np.load(PREVIOUS / "fit/validation_predictions.npz") as b,
    ):
        for key in ["y", "sequence_hash", "locus_group"]:
            if not np.array_equal(a[key], b[key]):
                raise ValueError("historical validation identity mismatch")
        ci = ci_delta(a["mu"] - a["y"], b["mu"] - b["y"], a["locus_group"])
    atomic_json(
        ROOT / "report.json",
        {
            "status": "PROMISING_PILOT"
            if promising and ci[1] < 0
            else "NO_GO_PILOT"
            if complete
            else "INCOMPLETE_NOT_COMPARABLE",
            "fit": fit,
            "controls": {
                "same_init_teacher_regression": previous["fit"]["best"],
                "previous_best_compact": previous["previous_weak_distillation"],
            },
            "candidate_minus_historical_teacher_regression_group_CI95": ci,
            "scope": "historical matched parent-exposure/update-count reference; clean/mutant supervision differs",
            "test_labels_opened": False,
            "test_inputs_read_only_for_exclusion": True,
            "new_experimental_labels": 0,
            "surrogate_source": "own fixed 50/50 ensemble",
            "cache_manifest_sha256": sha256_file(ROOT / "neighborhood/manifest.json"),
            "release": "NOT_READY",
            "automatic_follow_on": False,
            "output_hashes": {
                str(p): sha256_file(p) for p in (ROOT / "fit").rglob("*") if p.is_file()
            },
        },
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
        raise ValueError("preserve previous stage; explicit resume only")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("verified completed parent required")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < 1200:
        raise ValueError("original compute allocation exhausted")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/training/construct_neighborhood.py",
        "src/minimol/training/construct_neighborhood_finish.py",
        "tests/unit/test_construct_neighborhood.py",
        "docs/Reg_Neighborhood_Distillation.md",
        "configs/models/reg_ensemble_research_v1.json",
        "src/minimol/reg_ensemble_runtime.py",
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    inputs = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(
        ROOT / "budget_ledger.json",
        {
            "new_allocation_seconds": 0,
            "short_cap_seconds": 1200,
            "remaining_original_allocation_seconds": remaining,
            "budget_reset": False,
            "gpu": "0",
            "automatic_follow_on": False,
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=inputs,
        max_wall_seconds=1200,
        jobs=[
            {
                "name": "neighborhood",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": 1170,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
