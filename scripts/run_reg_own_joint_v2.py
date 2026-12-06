#!/usr/bin/env python3
"""Jointly train own encoders on experimental labels, never foreign targets."""

import argparse
import ast
import copy
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from minimol.data.normalize import LabelScaler
from minimol.evaluation.decision_repair import verify_receipts
from minimol.evaluation.reg_ensemble_metrics import paired_interval, regression_metrics
from minimol.models.reg_own_joint import OwnJointReg, gradient_evidence
from minimol.reg_ensemble_runtime import load_ensemble
from minimol.reg_own_joint_runtime import load_own_joint
from minimol.seeding import set_seed
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage
from minimol.training.loop import move_batch
from minimol.training.reg_array_train import forward_batch, make_loader, predict
from minimol.training.reg_author_split_data import load_author_cache
from minimol.training.reg_length_train import grouped_loader
from minimol.training.reg_mae_refine import EMAReg
from minimol.training.reg_multisource_resume import ReplayStream, restore, save_resume

ROOT = Path("artifacts/reg_own_joint_v2")
PARENT = Path("artifacts/reg_own_fusion_v1")
CONFIG = Path("configs/evaluation/reg_own_joint_v2.json")


def objective(mu, batch):
    y = batch["y_raw"]
    if mu.shape != y.shape or not bool(batch["y_mask"].bool().all()):
        raise ValueError("complete three-assay measured labels required")
    e = mu.float() - y.float()
    return e.abs().mean() + 0.25 * e.square().mean()


def optimizer_for(model, config):
    groups = {key: [] for key in ["encoder", "readout", "fusion"]}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("fusion."):
            group = "fusion"
        elif name.startswith(
            (
                "base.construct.project.",
                "base.construct.heads.",
                "base.expanded.primary.head.",
                "base.expanded.residual.",
                "base.expanded.primary.encoder.pool.",
                "base.expanded.primary.encoder.combine.",
            )
        ):
            group = "readout"
        else:
            group = "encoder"
        groups[group].append(p)
    return torch.optim.AdamW(
        [
            dict(params=p, lr=config[k + "_lr"], initial_lr=config[k + "_lr"])
            for k, p in groups.items()
        ],
        weight_decay=0.01,
    )


def gates(metric, source, config):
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


def profile(model, batch, size, config):
    trial = copy.deepcopy(model).train()
    optimizer = optimizer_for(trial, config)
    times = []
    evidence = None
    torch.cuda.reset_peak_memory_stats()
    for step in range(7):
        torch.cuda.synchronize()
        tick = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(forward_batch(trial, batch), batch)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite measured profile")
        loss.backward()
        if evidence is None:
            evidence = gradient_evidence(trial)
        nn.utils.clip_grad_norm_(trial.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 2:
            times.append(time.monotonic() - tick)
    seconds = float(np.mean(times))
    return dict(
        status="PASS",
        batch_size=size,
        mean_update_seconds=seconds,
        examples_per_second=size / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
        gradient_evidence=evidence,
    )


def fit(model, arrays, scaler, source, config, key, device, deadline):
    model.train()
    ema = EMAReg(model, decay=0.999 ** (config["batch_size"] / 128)).to(device)
    best = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = optimizer_for(ema.student, config)
    bundle = nn.ModuleDict(dict(ema=ema, best=best))
    loader = grouped_loader(
        arrays["train"], scaler, batch_size=config["batch_size"], shuffle=True, seed=config["seed"]
    )
    stream = ReplayStream(loader)
    latest = ROOT / "resume.pt"
    state = dict(
        step=0,
        epoch=0,
        presentations=0,
        history=[],
        quality=None,
        selected_epoch=None,
        gradient_evidence=None,
    )
    if latest.exists():
        state = restore(latest, bundle, optimizer, key, "own_joint", {"train": stream})
    total = len(loader) * config["epochs"]

    def save():
        state["streams"] = {"train": stream.state_dict()}
        save_resume(latest, bundle, optimizer, key, "own_joint", state)
        atomic_json(
            ROOT / "progress.json",
            dict(
                phase="joint_own_training",
                step=state["step"],
                total_steps=total,
                epoch=state["epoch"],
                presentations=state["presentations"],
                full_train_rows=len(arrays["train"]["y"]),
                last_loss=state.get("last_loss"),
            ),
        )

    while state["step"] < total:
        if time.monotonic() >= deadline - 90:
            save()
            raise TimeoutError(
                "saved exact replay before cumulative cap; incomplete is not completion"
            )
        ema.student.train()
        batch = move_batch(next(stream), device)
        for group in optimizer.param_groups:
            group["lr"] = (
                group["initial_lr"]
                * 0.5
                * (1 + math.cos(math.pi * state["step"] / max(1, total - 1)))
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(forward_batch(ema.student, batch), batch)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite own measured-label loss")
        loss.backward()
        if state["gradient_evidence"] is None:
            state["gradient_evidence"] = gradient_evidence(ema.student)
        nn.utils.clip_grad_norm_(ema.student.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.decay = 0.999 ** (len(batch["x"]) / 128)
        ema.update()
        state["step"] += 1
        state["presentations"] += len(batch["x"])
        state["last_loss"] = float(loss.detach())
        end = state["step"] % len(loader) == 0
        if end:
            state["epoch"] += 1
            mu, _, _, _ = predict(ema.average, arrays["validation"], scaler, device, 128)
            metric = regression_metrics(mu.numpy(), arrays["validation"]["y"])
            verdict = gates(metric, source, config)
            qualified = all(verdict.values())
            if qualified and (
                state["quality"] is None or metric["macro_mae"] < state["quality"]["macro_mae"]
            ):
                best.load_state_dict(ema.average.state_dict())
                state["quality"], state["selected_epoch"] = metric, state["epoch"]
            state["history"].append(
                dict(epoch=state["epoch"], validation=metric, gates=verdict, quality_pass=qualified)
            )
            print(state["history"][-1], flush=True)
        if end or state["step"] % config["save_steps"] == 0:
            save()
    save()
    if state["presentations"] != len(arrays["train"]["y"]) * config["epochs"]:
        raise ValueError("full measured training coverage mismatch")
    selected = best if state["quality"] is not None else ema.average
    return selected, {k: v for k, v in state.items() if k != "streams"} | dict(
        status="COMPLETED", total_steps=total, epochs=config["epochs"]
    )


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    torch.set_num_threads(2)
    set_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    elapsed = json.loads((ROOT / "execution/status.json").read_text())["elapsed_seconds"]
    effective_cap = json.loads((ROOT / "budget_ledger.json").read_text())["stage_cap_seconds"]
    deadline = time.monotonic() + effective_cap - elapsed - 15
    device = torch.device("cuda:0")
    cache, arrays = load_author_cache(config["cache"])
    if len(arrays["train"]["y"]) != 627661:
        raise ValueError("complete measured author train required")
    base, own = load_ensemble(config["source_manifest"], device=device)
    info = own["components"]["construct"]
    path = (Path(config["source_manifest"]).parent / info["path"]).resolve()
    if sha256_file(path) != info["sha256"]:
        raise ValueError("own source changed")
    scaler = LabelScaler().load_state_dict(
        torch.load(path, map_location="cpu", weights_only=False)["metadata"]["scaler"]
    )
    model = OwnJointReg(base, config["width"], config["hidden"]).to(device).eval()
    before = {n: p.detach().cpu().clone() for n, p in model.state_dict().items()}
    if model.parameter_count > config["parameter_cap"]:
        raise ValueError("own size cap exceeded")
    with np.load(config["source_validation"]) as ref:
        if not np.array_equal(
            ref["sequence_hash"], arrays["validation"]["sequence_hash"]
        ) or not np.array_equal(ref["y"], arrays["validation"]["y"]):
            raise ValueError("own source validation identity mismatch")
        source_mu = ref["mu"].copy()
    source = regression_metrics(source_mu, arrays["validation"]["y"])
    probe = {k: v[:128] for k, v in arrays["validation"].items()}
    mu, _, _, _ = predict(model, probe, scaler, device, 128)
    initial_delta = float(np.abs(mu.numpy() - source_mu[:128]).max())
    if initial_delta >= 1e-4:
        raise ValueError("initial own-source functional parity failed")
    key = (
        sha256_file(CONFIG) + sha256_file("scripts/run_reg_own_joint_v1.py") + cache["data_sha256"]
    )
    admission_path = ROOT / "admission.json"
    if admission_path.exists():
        admitted = json.loads(admission_path.read_text())
    else:
        ids = np.flatnonzero(arrays["train"]["lengths"] == 200)[: max(config["batch_candidates"])]
        sample = {k: v[ids] for k, v in arrays["train"].items()}
        cases = []
        atomic_json(ROOT / "progress.json", dict(phase="full_joint_profile"))
        for size in config["batch_candidates"]:
            batch = move_batch(next(iter(make_loader(sample, scaler, batch_size=size))), device)
            try:
                case = profile(model, batch, size, config)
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
                dict(status="NOT_ADMITTED", reason="no memory-safe profile", cases=cases),
            )
            return
        chosen = max(passing, key=lambda c: c["examples_per_second"])
        steps = (math.ceil(len(arrays["train"]["y"]) / chosen["batch_size"]) + 1) * config["epochs"]
        required = steps * chosen["mean_update_seconds"] * 1.35 + 150
        admitted = dict(
            status="PASS" if required < deadline - time.monotonic() else "NOT_ADMITTED",
            batch_size=chosen["batch_size"],
            cases=cases,
            required_seconds=required,
            remaining_seconds=deadline - time.monotonic(),
            horizon_cut=False,
        )
        atomic_json(admission_path, admitted)
    if admitted["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            dict(status="NOT_ADMITTED", admission=admitted, training_performed=False),
        )
        return
    config = dict(config, batch_size=admitted["batch_size"])
    atomic_json(ROOT / "training_config.json", config)
    set_seed(config["seed"])
    model, training = fit(model, arrays, scaler, source, config, key, device, deadline)
    changed = {
        prefix: sum(
            not torch.equal(v.cpu(), before[n])
            for n, v in model.state_dict().items()
            if n.startswith(prefix)
        )
        for prefix in ["base.construct.stem.", "base.expanded.primary.encoder.stem."]
    }
    if not all(changed.values()):
        raise ValueError("both own encoder stems must really update")
    for name, value in model.named_buffers():
        if not torch.equal(value.cpu(), before[name]):
            raise ValueError("frozen inference buffer changed")
    checkpoint = ROOT / "candidate.pt"
    metadata = dict(
        model_family="own_joint_cross_v1",
        width=config["width"],
        hidden=config["hidden"],
        parameters=model.parameter_count,
        published_malinois_component=False,
        foreign_teacher_in_this_run=False,
        test_labels_used=False,
        clean_from_scratch=False,
        source_own_manifest_sha256=sha256_file(config["source_manifest"]),
        source_training_lineage="own checkpoints with inherited transfer",
        training=training,
        scaler=scaler.state_dict(),
        license_status="LOCAL_USE",
        export_role="VALIDATION_GATED_RESEARCH"
        if training["quality"] is not None
        else "FAILED_FINAL_EMA",
    )
    torch.save(
        dict(
            model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
            metadata=metadata,
        ),
        checkpoint,
    )
    mu, _, _, _ = predict(model, arrays["validation"], scaler, device, 128)
    metric = regression_metrics(mu.numpy(), arrays["validation"]["y"])
    np.savez_compressed(
        ROOT / "validation_predictions.npz",
        mu=mu.numpy(),
        y=arrays["validation"]["y"],
        sequence_hash=arrays["validation"]["sequence_hash"],
        locus_group=arrays["validation"]["locus_group"],
    )
    ids = np.r_[
        np.argsort(arrays["train"]["lengths"], kind="stable")[:64],
        np.flatnonzero(arrays["train"]["lengths"] == 200)[:64],
    ]
    probe = {k: v[ids] for k, v in arrays["train"].items()}
    expected, _, _, _ = predict(model, probe, scaler, device, 128)
    loaded, _ = load_own_joint(checkpoint, sha256_file(checkpoint), device)
    actual, _, _, _ = predict(loaded, probe, scaler, device, 128)
    delta = float((actual - expected).abs().max())
    if delta >= 1e-5:
        raise ValueError("self-contained own joint reload parity failed")
    atomic_json(
        ROOT / "report.json",
        dict(
            status="IMPROVED_OWN_RESEARCH_CANDIDATE"
            if training["quality"] is not None
            else "NO_GO_RESEARCH",
            parameters=model.parameter_count,
            fit=training,
            validation=metric,
            source_validation=source,
            source_relative_mae_interval=paired_interval(
                np.abs(mu.numpy() - arrays["validation"]["y"]).mean(1),
                np.abs(source_mu - arrays["validation"]["y"]).mean(1),
                arrays["validation"]["locus_group"],
            ),
            changed_stem_tensors=changed,
            initial_source_max_delta=initial_delta,
            reload_max_delta=delta,
            foreign_model_loaded=False,
            foreign_targets_used=False,
            test_labels_parsed=False,
            test_inference=False,
            feature_cache_used=False,
            release="NOT_READY",
            automatic_follow_on=False,
            output_hashes={
                str(p): sha256_file(p)
                for p in ROOT.iterdir()
                if p.is_file() and p.name != "report.json"
            },
        ),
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
        raise ValueError("preserve existing run, explicit resume only")
    parent, status = verify_receipts(PARENT)
    report = json.loads((PARENT / "report.json").read_text())
    if status["status"] != "completed" or not all(
        sha256_file(p) == h for p, h in report["output_hashes"].items()
    ):
        raise ValueError("completed verified own-fusion diagnosis required")
    remaining = (
        json.loads((PARENT / "budget_ledger.json").read_text())[
            "remaining_original_allocation_seconds"
        ]
        - status["elapsed_seconds"]
    )
    aborted_root = Path("artifacts/reg_own_joint_v1")
    aborted = json.loads((aborted_root / "execution/status.json").read_text())
    review = json.loads((aborted_root / "aborted_review.json").read_text())
    if (
        aborted["status"] != "failed"
        or sha256_file(review["snapshot"]) != review["snapshot_sha256"]
    ):
        raise ValueError("verified aborted preliminary receipt required")
    old_plan = json.loads((aborted_root / "execution_plan.json").read_text())
    for file, digest in old_plan["input_hashes"].items():
        actual = review["snapshot"] if file == review["original_test"] else file
        if sha256_file(actual) != digest:
            raise ValueError("original preliminary input/snapshot changed: " + file)
    old_tree = ast.parse(Path("scripts/run_reg_own_joint_v1.py").read_text())
    new_tree = ast.parse(Path(__file__).read_text())

    def core(tree):
        return {
            n.name: ast.dump(n, include_attributes=False)
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name in {"objective", "optimizer_for", "gates", "profile", "fit"}
        }

    if core(old_tree) != core(new_tree) or sha256_file(CONFIG) != sha256_file(
        "configs/evaluation/reg_own_joint_v1.json"
    ):
        raise ValueError("cannot replay a changed optimization recipe")
    remaining -= aborted["elapsed_seconds"]
    effective_cap = config["stage_cap_seconds"] - aborted["elapsed_seconds"]
    if remaining < config["stage_cap_seconds"]:
        raise ValueError("insufficient original allocation")
    files = [
        __file__,
        str(CONFIG),
        "docs/Reg_Own_Joint_Protocol.md",
        "src/minimol/models/reg_own_joint.py",
        "src/minimol/reg_own_joint_runtime.py",
        "tests/unit/test_reg_own_joint.py",
        str(PARENT / "report.json"),
        str(PARENT / "execution/status.json"),
        str(PARENT / "execution_plan.json"),
    ]
    files += [
        str(aborted_root / "execution/status.json"),
        str(aborted_root / "execution_plan.json"),
        str(aborted_root / "aborted_review.json"),
        review["snapshot"],
        str(aborted_root / "resume.pt"),
        str(aborted_root / "admission.json"),
    ]
    hashes = dict(parent.input_hashes) | {p: sha256_file(p) for p in files}
    ROOT.mkdir()
    shutil.copy2(aborted_root / "resume.pt", ROOT / "resume.pt")
    shutil.copy2(aborted_root / "admission.json", ROOT / "admission.json")
    atomic_json(
        ROOT / "budget_ledger.json",
        dict(
            new_allocation_seconds=0,
            budget_reset=False,
            remaining_original_allocation_seconds=remaining,
            parent_elapsed_charged_seconds=status["elapsed_seconds"],
            stage_cap_seconds=effective_cap,
            original_cumulative_cap_seconds=config["stage_cap_seconds"],
            aborted_preliminary_elapsed_charged_seconds=aborted["elapsed_seconds"],
            gpu="0",
            authorization=config["authorization"],
        ),
    )
    plan = StagePlan(
        gpu="0",
        journal_dir=str(ROOT / "execution"),
        input_hashes=hashes,
        max_wall_seconds=effective_cap,
        jobs=[
            dict(
                name="own_joint_measured",
                argv=[".venv/bin/python", __file__, "--worker"],
                timeout_seconds=effective_cap - 10,
                expected_outputs=[str(ROOT / "report.json")],
            )
        ],
    )
    atomic_json(ROOT / "execution_plan.json", plan.model_dump())
    run_stage(ROOT / "execution_plan.json")


if __name__ == "__main__":
    main()
