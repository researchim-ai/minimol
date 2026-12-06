#!/usr/bin/env python3
"""One function-preserving rank-capacity reallocation after measured-fit NO_GO."""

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
from minimol.models.lowrank_growth import grow_projection, train_added_rank_only
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.reg_growth_runtime import load_growth
from minimol.reg_lowrank_runtime import load_lowrank
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training import lowrank_growth_fit as engine
from minimol.training.construct_conditioned_fit import measure, passes_guards
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.lowrank_output_search import repair_indices
from minimol.training.reg_array_train import make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_selective_finish import ci_delta

ROOT = Path("artifacts/reg_lowrank_growth_v1")
PARENT = Path("artifacts/reg_lowrank_measured_v2")
CONFIG = Path("configs/evaluation/reg_lowrank_growth_v1.json")


def helper():
    spec = importlib.util.spec_from_file_location(
        "old_lowrank_helpers", "scripts/run_reg_ensemble_lowrank.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    status = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + config["stage_cap_seconds"] - status["elapsed_seconds"] - 15
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = True
    source_meta = json.loads(Path(config["source_manifest"]).read_text())
    source, metadata = load_lowrank(source_meta["checkpoint"], source_meta["sha256"])
    teacher, _ = load_ensemble(config["teacher_manifest"])
    model, growth = grow_projection(
        source, teacher.construct.project[1].weight, config["extra_rank"]
    )
    if growth["old_rank"] != config["old_rank"]:
        raise ValueError("pinned old rank changed")
    specs = torch.load(source_meta["checkpoint"], map_location="cpu", weights_only=False)["specs"]
    for spec in specs:
        if spec["name"] == "construct.project.1":
            spec["rank"] = growth["new_rank"]
    device = torch.device("cuda:0")
    model, source, teacher = model.to(device), source.to(device), teacher.to(device)
    scaler = LabelScaler().load_state_dict(metadata["scaler"])
    _, arrays = load_author_cache(config["cache"])
    order = np.argsort(arrays["train"]["sequence_hash"], kind="stable")
    ids = repair_indices(order, wide_rows=config["train_rows"], probe_rows=config["probe_rows"])
    old = helper()
    parts = {
        "train": old.subset(arrays["train"], ids["wide"]),
        "probe": old.subset(arrays["train"], ids["probe"]),
    }
    data = {}
    for name, part in parts.items():
        data[name] = engine.extract(model, part, scaler, device, deadline - 90)
        data[name]["target"] = old.outputs(
            teacher, make_loader(part, scaler, batch_size=128), device
        ).to(device)
    original = old.outputs(source, make_loader(parts["probe"], scaler, batch_size=128), device).to(
        device
    )
    delta = (original - data["probe"]["initial_mu"]).abs()
    cached_delta = (engine.outputs(model, data["probe"]) - data["probe"]["initial_mu"]).abs()
    if float(delta.max()) > 1e-4 or float(delta.mean()) > 1e-5 or float(cached_delta.max()) > 1e-4:
        raise ValueError("growth zero-output or cached-feature parity failed")
    atomic_json(
        ROOT / "initial_parity.json",
        {
            "max_delta": float(delta.max()),
            "mean_delta": float(delta.mean()),
            "cached_max_delta": float(cached_delta.max()),
            "growth": growth,
            "probe_train_rows": len(original),
        },
    )
    del source, teacher
    torch.cuda.empty_cache()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    disposable = copy.deepcopy(model)
    params = train_added_rank_only(disposable, growth["old_rank"])
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0)
    times = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(8):
        torch.cuda.synchronize()
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        loss = (
            (
                engine.from_features(disposable, data["train"], slice(0, config["batch_size"]))
                - data["train"]["target"][: config["batch_size"]]
            )
            .square()
            .mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 3:
            times.append(time.monotonic() - tick)
    required = (
        float(np.mean(times))
        * math.ceil(config["train_rows"] / config["batch_size"])
        * config["epochs"]
        * 1.3
        + 90
    )
    admission = {
        "status": "PASS" if required < deadline - time.monotonic() else "NOT_ADMITTED",
        "required_seconds": required,
        "remaining_seconds": deadline - time.monotonic(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "horizon_cut": False,
    }
    atomic_json(ROOT / "admission.json", admission)
    del disposable, optimizer, params
    torch.cuda.empty_cache()
    if admission["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            {"status": "NOT_ADMITTED", "admission": admission, "test_opened": False},
        )
        return
    result = engine.fit(model, data["train"], data["probe"], config, deadline)
    state = model.state_dict()
    for name, value in before.items():
        actual = state[name].cpu()
        if name == "construct.project.1.right.weight":
            value, actual = value[: growth["old_rank"]], actual[: growth["old_rank"]]
        elif name == "construct.project.1.left.weight":
            value, actual = value[:, : growth["old_rank"]], actual[:, : growth["old_rank"]]
        if not torch.equal(value, actual):
            raise ValueError("existing inference weights changed: " + name)
    checkpoint = ROOT / "candidate.pt"
    torch.save(
        {
            "model_state": {k: v.detach().cpu() for k, v in state.items()},
            "specs": specs,
            "metadata": dict(
                metadata,
                model_family="own_ensemble_lowrank_mean_growth_v1",
                parameters=model.parameter_count,
                growth=growth,
                repair=result,
                test_labels_used=False,
                source_sha256=source_meta["sha256"],
            ),
        },
        checkpoint,
    )
    model, _ = load_growth(checkpoint, sha256_file(checkpoint), "cuda:0")
    # Verify final cache/head assembly before the full validation evaluation.
    direct = old.outputs(model, make_loader(parts["probe"], scaler, batch_size=128), device).to(
        device
    )
    post_delta = (direct - engine.outputs(model, data["probe"])).abs()
    if float(post_delta.max()) > 1e-4:
        raise ValueError("reloaded grown model differs from fitted cache")
    mu, _, y, _ = predict(model, arrays["validation"], scaler, device, 128)
    metric = measure(mu, y)
    references = {}
    for name, path, field in [
        (
            "source",
            str(Path(source_meta["checkpoint"]).parent / "validation_predictions.npz"),
            "mu",
        ),
        ("malinois", config["malinois_validation"], "malinois"),
        ("legacy_compact", config["compact_validation"], "mu"),
    ]:
        with np.load(path) as ref:
            if not np.array_equal(ref["y"], arrays["validation"]["y"]) or not np.array_equal(
                ref["sequence_hash"], arrays["validation"]["sequence_hash"]
            ):
                raise ValueError("reference identity mismatch")
            references[name] = {
                "metric": measure(torch.from_numpy(ref[field]), y),
                "candidate_minus_reference_CI95": ci_delta(
                    mu.numpy() - y.numpy(), ref[field] - ref["y"], ref["locus_group"]
                ),
            }
    predictions = ROOT / "validation_predictions.npz"
    np.savez_compressed(
        predictions,
        mu=mu.numpy(),
        y=np.asarray(arrays["validation"]["y"]),
        sequence_hash=arrays["validation"]["sequence_hash"],
        locus_group=arrays["validation"]["locus_group"],
    )
    promising = (
        result["status"] == "COMPLETED"
        and result["best_epoch"] > 0
        and metric["mae"] <= references["source"]["metric"]["mae"] * 0.9975
        and passes_guards(metric, references["source"]["metric"])
        and references["source"]["candidate_minus_reference_CI95"][1] < 0
    )
    atomic_json(
        ROOT / "report.json",
        {
            "status": "IMPROVED_RESEARCH_CANDIDATE"
            if promising
            else "NO_GO_RESEARCH"
            if result["status"] == "COMPLETED"
            else "INCOMPLETE_NOT_COMPARABLE",
            "parameters": model.parameter_count,
            "growth": growth,
            "fit": result,
            "validation": metric,
            "references": references,
            "existing_weights_unchanged": True,
            "postfit_cached_max_delta": float(post_delta.max()),
            "source_unchanged": sha256_file(source_meta["checkpoint"]) == source_meta["sha256"],
            "test_opened": False,
            "test_inputs_read": False,
            "release": "NOT_READY",
            "output_hashes": {
                str(p): sha256_file(p)
                for p in [
                    checkpoint,
                    predictions,
                    ROOT / "initial_parity.json",
                    ROOT / "admission.json",
                ]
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
        raise ValueError("preserve growth stage; no implicit restart")
    parent, status = verify_receipts(PARENT)
    report = json.loads((PARENT / "report.json").read_text())
    arm = report["arms"]["measured_balanced"]
    if (
        status["status"] != "completed"
        or report["status"] != "COMPLETED_SINGLE_MEASURED"
        or "quality" in arm["exports"]
        or arm["exports"]["raw"]["epoch"] != 0
    ):
        raise ValueError("growth is the prespecified fallback only after measured NO_GAIN")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("original allocation insufficient")
    source = json.loads(Path(config["source_manifest"]).read_text())
    if sha256_file(source["checkpoint"]) != source["sha256"]:
        raise ValueError("pinned source changed")
    files = [
        __file__,
        str(CONFIG),
        "src/minimol/models/lowrank_growth.py",
        "src/minimol/reg_growth_runtime.py",
        "src/minimol/training/lowrank_growth_fit.py",
        "tests/unit/test_lowrank_growth.py",
        "docs/Reg_Lowrank_Growth_Protocol.md",
        config["source_manifest"],
        config["teacher_manifest"],
        source["checkpoint"],
        config["malinois_validation"],
        config["compact_validation"],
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
            "short_cap_seconds": config["stage_cap_seconds"],
            "remaining_original_allocation_seconds": remaining,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "budget_reset": False,
            "gpu": "0",
            "automatic_follow_on": False,
            "authorization": "user maximal improvements; one bounded dead-weight to rank-capacity fallback after measured NO_GAIN",
        },
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=config["stage_cap_seconds"],
        jobs=[
            {
                "name": "rank_growth",
                "argv": [".venv/bin/python", __file__, "--worker"],
                "timeout_seconds": config["stage_cap_seconds"] - 10,
                "expected_outputs": [str(ROOT / "report.json")],
            }
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
