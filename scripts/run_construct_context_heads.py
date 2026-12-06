#!/usr/bin/env python3
"""One bounded matched context/readout comparison with reusable immutable features."""

import argparse
import copy
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path("artifacts/reg_construct_context_heads_v1")
PARENT = Path("artifacts/reg_construct_prefix_supervised_v1")
CONFIG = Path("configs/evaluation/reg_construct_context_heads_v1.json")


def identity(config, arrays):
    manifest = json.loads(Path(config["source_manifest"]).read_text())
    return {
        "checkpoint_sha256": manifest["components"]["compact"]["sha256"],
        "manifest_sha256": sha256_file(config["source_manifest"]),
        "prefix_code_sha256": sha256_file("src/minimol/models/construct_prefix.py"),
        "base_code_sha256": sha256_file("src/minimol/models/construct_reg_v2.py"),
        "rows": {s: len(a["y"]) for s, a in arrays.items()},
        "sequence_order_sha256": {
            s: sha256_file(Path(config["cache"]) / s / "sequence_hash.npy") for s in arrays
        },
        "source_cache_manifest_sha256": sha256_file(Path(config["cache"]) / "manifest.json"),
    }


def cache_features(source, arrays, scaler, config, deadline):
    from minimol.training.construct_feature_store import load_features, seal_features
    from minimol.training.loop import move_batch
    from minimol.training.reg_array_train import make_loader

    folder = Path(config["feature_cache"])
    expected = identity(config, arrays)
    if (folder / "manifest.json").exists():
        data, manifest = load_features(folder, expected)
        atomic_json(
            ROOT / "admission.json", {"status": "PASS_REUSED_FEATURES", "rows": expected["rows"]}
        )
        return data, manifest
    if folder.exists():
        raise ValueError("preserve incomplete feature cache; do not silently overwrite")

    @torch.inference_mode()
    def parts(batch):
        batch = move_batch(batch, torch.device("cuda:0"))
        mask = None if batch["full_length_batch"] else batch["pad_mask"]
        return source.base(batch["x"], mask), source.prefix_features(batch["x"], mask)

    probe = {k: v[:512] for k, v in arrays["train"].items()}
    batches = list(make_loader(probe, scaler, batch_size=128))
    for batch in batches[:2]:
        parts(batch)
    torch.cuda.synchronize()
    started = time.monotonic()
    for batch in batches:
        parts(batch)
    torch.cuda.synchronize()
    rate = len(probe["y"]) / (time.monotonic() - started)
    required = sum(expected["rows"].values()) / rate * 1.3 + 150
    size = sum(expected["rows"].values()) * 579 * 4
    folder.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder.parent).free
    admitted = required < deadline - time.monotonic() and free > size * 1.3
    atomic_json(
        ROOT / "admission.json",
        {
            "status": "PASS" if admitted else "NOT_ADMITTED",
            "required_seconds": required,
            "remaining_seconds": deadline - time.monotonic(),
            "examples_per_second": rate,
            "feature_bytes": size,
            "disk_free_bytes": free,
            "full_epochs_per_arm": config["epochs"],
            "arms": config["arms"],
        },
    )
    if not admitted:
        return None, None
    folder.mkdir()
    for split, ar in arrays.items():
        directory = folder / split
        directory.mkdir()
        features = np.lib.format.open_memmap(
            directory / "features.npy", mode="w+", dtype=np.float32, shape=(len(ar["y"]), 576)
        )
        mu = np.lib.format.open_memmap(
            directory / "base_mu.npy", mode="w+", dtype=np.float32, shape=(len(ar["y"]), 3)
        )
        cursor = 0
        for batch in make_loader(ar, scaler, batch_size=128):
            if time.monotonic() > deadline - 150:
                raise TimeoutError("no partial-cache training; feature deadline exceeded")
            a, b = parts(batch)
            features[cursor : cursor + len(a)] = b.cpu().numpy()
            mu[cursor : cursor + len(a)] = a.cpu().numpy()
            cursor += len(a)
            if cursor % 64000 == 0:
                atomic_json(
                    ROOT / "progress.json",
                    {"phase": "features", "split": split, "completed_rows": cursor},
                )
        features.flush()
        mu.flush()
        del features, mu
    seal_features(folder, expected)
    return load_features(folder, expected)


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    from minimol.data.normalize import LabelScaler
    from minimol.models.construct_base_corrector import ConstructBaseCorrector
    from minimol.models.construct_conditioned_prefix import ConditionedConstructPrefixReg
    from minimol.reg_prefix_runtime import load_prefix
    from minimol.seeding import set_seed
    from minimol.training.checkpoint import save_checkpoint
    from minimol.training.construct_conditioned_fit import (
        CachedHead,
        evaluate,
        fit,
        measure,
        passes_guards,
    )
    from minimol.training.reg_array_train import predict
    from minimol.training.reg_author_split_data import load_author_cache
    from minimol.training.reg_selective_finish import ci_delta

    state = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + config["stage_cap_seconds"] - state["elapsed_seconds"] - 15
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = True
    _, arrays = load_author_cache(config["cache"])
    if set(arrays) != {"train", "validation"} or not all(a["mask"].all() for a in arrays.values()):
        raise ValueError("complete measured train/validation only")
    source, manifest = load_prefix(config["source_manifest"], "cuda:0")
    info = manifest["components"]["compact"]
    checkpoint = (Path(config["source_manifest"]).parent / info["path"]).resolve()
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    scaler = LabelScaler().load_state_dict(blob["metadata"]["scaler"])
    cached, cache_manifest = cache_features(source, arrays, scaler, config, deadline)
    if cached is None:
        atomic_json(ROOT / "report.json", {"status": "NOT_ADMITTED", "test_labels_opened": False})
        return
    data = {
        s: {k: torch.tensor(np.array(v, copy=True), device="cuda:0") for k, v in values.items()}
        for s, values in cached.items()
    }
    for split in data:
        data[split]["y"] = torch.tensor(
            np.asarray(arrays[split]["y"]), device="cuda:0", dtype=torch.float32
        )
    data["train"]["probe_ids"] = torch.tensor(
        np.argsort(arrays["train"]["sequence_hash"], kind="stable")[:8192], device="cuda:0"
    )
    reference = measure(data["validation"]["base_mu"], data["validation"]["y"])
    source_head = CachedHead("plain", source)
    source_metric, source_mu = evaluate(source_head, data["validation"])
    for path, values in [
        (config["source_validation"], source_mu),
        (config["base_validation"], data["validation"]["base_mu"]),
    ]:
        with np.load(path) as record:
            for key in ["y", "sequence_hash", "locus_group"]:
                if not np.array_equal(record[key], arrays["validation"][key]):
                    raise ValueError("source validation row identity mismatch")
            delta = np.abs(record["mu"] - values.cpu().numpy())
            cell_delta = np.abs(
                np.abs(record["mu"] - record["y"]).mean(0)
                - np.abs(values.cpu().numpy() - record["y"]).mean(0)
            )
            if delta.max() > 0.005 or delta.mean() > 0.0005 or cell_delta.max() > 1e-5:
                raise ValueError("cached source prediction parity failed")
    results = {}
    for kind in config["arms"]:
        if time.monotonic() > deadline - 100:
            break
        set_seed(config["seed"])
        model = (
            (
                ConstructBaseCorrector(source.base)
                if kind == "base_only"
                else ConditionedConstructPrefixReg(source)
                if kind == "conditioned"
                else copy.deepcopy(source)
            )
            .to("cuda:0")
            .eval()
        )
        head = CachedHead(kind, model)
        summary, raw, guarded = fit(
            head, data["train"], data["validation"], reference, config, deadline - 90
        )
        directory = ROOT / kind
        directory.mkdir()
        exports = {}
        for selection, snapshot in [("mae", raw), ("guarded", guarded)]:
            if snapshot is None:
                continue
            head.load_state_dict(snapshot["state"])
            model.eval()
            _, cached_mu = evaluate(head, data["validation"])
            metadata = dict(
                blob["metadata"],
                model_family="construct_context_heads_" + kind,
                parameters=model.parameter_count,
                current_stage_objective="measured_MAE_only",
                context_head_kind=kind,
                selection=selection,
                selection_epoch=snapshot["epoch"],
                stage_epochs=summary["epochs"],
                stage_complete=summary["status"] == "COMPLETED",
                test_labels_used=False,
                source_prefix_sha256=info["sha256"],
                feature_manifest_sha256=sha256_file(
                    Path(config["feature_cache"]) / "manifest.json"
                ),
            )
            target = directory / (selection + ".pt")
            save_checkpoint(target, model, None, metadata)
            exported = torch.load(target, map_location="cpu", weights_only=False)
            model.load_state_dict(exported["model_state"])
            mu, _, y, _ = predict(model, arrays["validation"], scaler, torch.device("cuda:0"), 128)
            delta = np.abs(mu.numpy() - cached_mu.cpu().numpy())
            metric = measure(mu, y)
            if (
                delta.max() > 0.005
                or delta.mean() > 0.0005
                or abs(metric["mae"] - snapshot["metric"]["mae"]) > 1e-5
            ):
                raise ValueError("full reloaded inference/cached head parity failed")
            ci = ci_delta(
                mu.numpy() - y.numpy(),
                source_mu.cpu().numpy() - y.numpy(),
                arrays["validation"]["locus_group"],
            )
            prediction_path = directory / (selection + "_validation.npz")
            np.savez_compressed(
                prediction_path,
                mu=mu.numpy(),
                y=y.numpy(),
                sequence_hash=arrays["validation"]["sequence_hash"],
                locus_group=arrays["validation"]["locus_group"],
            )
            exports[selection] = {
                "metric": metric,
                "epoch": snapshot["epoch"],
                "guards": passes_guards(metric, reference),
                "candidate_minus_source_prefix_group_CI95": ci,
                "checkpoint": str(target),
                "checkpoint_sha256": sha256_file(target),
                "predictions": str(prediction_path),
                "predictions_sha256": sha256_file(prediction_path),
                "parity": {"max": float(delta.max()), "mean": float(delta.mean())},
            }
        quality = exports.get("guarded")
        promising = (
            summary["status"] == "COMPLETED"
            and quality is not None
            and quality["guards"]
            and quality["metric"]["mae"] <= source_metric["mae"] * 0.9975
            and quality["candidate_minus_source_prefix_group_CI95"][1] < 0
        )
        results[kind] = {
            "status": "PROMISING_PILOT"
            if promising
            else "NO_GO_PILOT"
            if summary["status"] == "COMPLETED"
            else "INCOMPLETE",
            "fit": summary,
            "parameters": model.parameter_count,
            "trainable_head_parameters": sum(p.numel() for p in head.parameters()),
            "exports": exports,
            "initialization": "current fitted prefix"
            if kind != "base_only"
            else "zero correction on original base",
        }
        atomic_json(directory / "report.json", results[kind])
        atomic_json(ROOT / "progress.json", {"phase": "heads", "completed_arms": list(results)})
        del model, head
        if summary["status"] != "COMPLETED":
            break
    complete = len(results) == len(config["arms"]) and all(
        r["fit"]["status"] == "COMPLETED" for r in results.values()
    )
    # Recheck the persistent feature cache, without using or storing test labels.
    from minimol.training.construct_feature_store import load_features

    load_features(config["feature_cache"], identity(config, arrays))
    atomic_json(
        ROOT / "report.json",
        {
            "status": "COMPLETED_CONTEXT_COMPARISON" if complete else "INCOMPLETE_NOT_COMPARABLE",
            "arms": results,
            "original_base_reference": reference,
            "prior_prefix_reference": source_metric,
            "promising_arms": [k for k, v in results.items() if v["status"] == "PROMISING_PILOT"],
            "test_labels_opened": False,
            "test_inputs_read": False,
            "release": "NOT_READY",
            "automatic_follow_on": False,
            "feature_manifest_sha256": sha256_file(Path(config["feature_cache"]) / "manifest.json"),
            "selection_scope": "previously used adaptive validation; guarded and raw-MAE selections reported separately",
            "output_hashes": {
                str(p): sha256_file(p)
                for k in results
                for p in (ROOT / k).rglob("*")
                if p.is_file()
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
        raise ValueError("preserve stage; no silent restart or budget reset")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("completed verified parent required")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("original allocation exhausted")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/models/construct_base_corrector.py",
        "src/minimol/models/construct_conditioned_prefix.py",
        "src/minimol/training/construct_conditioned_fit.py",
        "src/minimol/training/construct_feature_store.py",
        "src/minimol/reg_prefix_runtime.py",
        "tests/unit/test_construct_context_heads.py",
        "docs/Reg_Conditioned_Heads_Protocol.md",
        config["source_manifest"],
        config["source_validation"],
        config["base_validation"],
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    manifest_path = Path(config["feature_cache"]) / "manifest.json"
    if manifest_path.exists():
        files.append(str(manifest_path))
    inputs = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    atomic_json(
        ROOT / "budget_ledger.json",
        {
            "new_allocation_seconds": 0,
            "short_cap_seconds": config["stage_cap_seconds"],
            "remaining_original_allocation_seconds": remaining,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "previous_shared1200_cap_unchanged": True,
            "authorization": "new user continuation requests the next bounded experiment",
            "budget_reset": False,
            "gpu": "0",
            "automatic_follow_on": False,
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=inputs,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            {
                "name": "context_heads",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": config["stage_cap_seconds"] - 15,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
