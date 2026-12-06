#!/usr/bin/env python3
"""One six-epoch end-to-end peak-pooling candidate, twenty-minute cumulative cap."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from minimol.evaluation.decision_repair import verify_receipts
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import StagePlan, atomic_json, run_stage

ROOT = Path("artifacts/reg_construct_peak_pool_v1")
PARENT = Path("artifacts/reg_construct_context_heads_v1")
CONFIG = Path("configs/evaluation/reg_construct_peak_pool_v1.json")


def choose_profile(cases, rows, epochs, remaining):
    passing = [
        case
        for case in cases
        if case["status"] == "PASS"
        and case["peak_bytes"] <= 20 * 1024**3
        and case["mix_gradient_norm"] > 0
    ]
    if not passing:
        return {"status": "NOT_ADMITTED", "reason": "no finite gradient/memory profile"}
    selected = max(passing, key=lambda r: r["examples_per_second"])
    required = rows * epochs / selected["examples_per_second"] * 1.25 + 140
    return {
        "status": "PASS" if required < remaining else "NOT_ADMITTED",
        "selected_batch_size": selected["batch_size"],
        "required_seconds": required,
        "remaining_seconds": remaining,
        "horizon_cut": False,
        "epochs": epochs,
    }


def profile(config, arrays):
    from minimol.data.normalize import LabelScaler
    from minimol.seeding import set_seed
    from minimol.training.construct_peak_train import initialize, loss, optimizer_for
    from minimol.training.loop import move_batch
    from minimol.training.reg_array_train import forward_batch
    from minimol.training.reg_length_train import grouped_loader
    from minimol.training.reg_mae_refine import EMAReg

    cases = []
    device = torch.device("cuda:0")
    for batch_size in config["batch_candidates"]:
        set_seed(config["seed"])
        model = optimizer = batch = student = None
        try:
            student, blob = initialize(config, device)
            scaler = LabelScaler().load_state_dict(blob["metadata"]["scaler"])
            loader = grouped_loader(
                arrays["train"], scaler, batch_size=batch_size, shuffle=True, seed=config["seed"]
            )
            iterator = iter(loader)
            model = EMAReg(student, decay=0.999 ** (batch_size / 128)).to(device)
            optimizer = optimizer_for(model.student, config)
            torch.cuda.reset_peak_memory_stats(device)
            times = []
            for step in range(15):
                torch.cuda.synchronize()
                tick = time.monotonic()
                batch = move_batch(next(iterator), device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    objective = loss(forward_batch(model.student, batch), batch)
                if not torch.isfinite(objective):
                    raise ValueError("nonfinite profile objective")
                objective.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.student.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                model.update()
                torch.cuda.synchronize()
                if step >= 3:
                    times.append(time.monotonic() - tick)
            cases.append(
                {
                    "status": "PASS",
                    "batch_size": batch_size,
                    "examples_per_second": batch_size / (sum(times) / len(times)),
                    "peak_bytes": torch.cuda.max_memory_allocated(device),
                    "mix_gradient_norm": float(model.student.pool.mix.grad.norm()),
                }
            )
        except torch.cuda.OutOfMemoryError:
            cases.append({"status": "OOM", "batch_size": batch_size})
        finally:
            del model, optimizer, batch, student
            gc.collect()
            torch.cuda.empty_cache()
    return cases


def worker(config):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("GPU0 only")
    from minimol.data.normalize import LabelScaler
    from minimol.models.construct_reg_v2 import ConstructRegV2
    from minimol.training.construct_conditioned_fit import measure
    from minimol.training.construct_peak_train import initialize, refine
    from minimol.training.reg_array_train import predict
    from minimol.training.reg_author_split_data import load_author_cache
    from minimol.training.reg_selective_finish import ci_delta

    state = json.loads((ROOT / "execution/status.json").read_text())
    deadline = time.monotonic() + config["stage_cap_seconds"] - state["elapsed_seconds"] - 30
    torch.backends.cudnn.benchmark = True
    _, arrays = load_author_cache(config["cache"])
    if set(arrays) != {"train", "validation"} or not all(a["mask"].all() for a in arrays.values()):
        raise ValueError("complete train/validation source required")
    with np.load(config["base_validation"]) as reference:
        for key in ["y", "sequence_hash", "locus_group"]:
            if not np.array_equal(reference[key], arrays["validation"][key]):
                raise ValueError("base validation identity mismatch")
        base_reference = measure(
            torch.from_numpy(reference["mu"]), torch.from_numpy(reference["y"])
        )
    if (ROOT / "admission.json").exists():
        admission = json.loads((ROOT / "admission.json").read_text())
    else:
        # Fixed training-input-only check, before any optimization/selection.
        peak, blob = initialize(config, torch.device("cuda:0"))
        base = ConstructRegV2(
            flanks=[
                "".join("ACGT"[i] for i in blob["model_state"][k][:4].argmax(0).tolist())
                for k in ["left", "right"]
            ]
        ).to("cuda:0")
        base.load_state_dict(blob["model_state"])
        scaler = LabelScaler().load_state_dict(blob["metadata"]["scaler"])
        probe = {k: v[:1024] for k, v in arrays["train"].items()}
        a, _, _, _ = predict(peak, probe, scaler, torch.device("cuda:0"), 128)
        b, _, _, _ = predict(base, probe, scaler, torch.device("cuda:0"), 128)
        parity = {"max_abs": float((a - b).abs().max()), "mean_abs": float((a - b).abs().mean())}
        if not torch.allclose(a, b, atol=1e-6, rtol=1e-6):
            raise ValueError("zero peak-pool initialization does not preserve source")
        del peak, base, a, b
        gc.collect()
        torch.cuda.empty_cache()
        cases = profile(config, arrays)
        admission = choose_profile(
            cases, len(arrays["train"]["y"]), config["epochs"], deadline - time.monotonic()
        )
        admission.update(cases=cases, source_parity=parity)
        atomic_json(ROOT / "admission.json", admission)
    if admission["status"] != "PASS":
        atomic_json(
            ROOT / "report.json",
            {"status": "NOT_ADMITTED", "admission": admission, "test_labels_opened": False},
        )
        return
    training = dict(config, batch_size=admission["selected_batch_size"], reference=base_reference)
    atomic_json(ROOT / "training_config.json", training)
    fit = refine(training, arrays, ROOT / "fit", deadline)
    with np.load(config["prior_validation"]) as prior:
        for key in ["y", "sequence_hash", "locus_group"]:
            if not np.array_equal(prior[key], arrays["validation"][key]):
                raise ValueError("prior compact candidate order mismatch")
        prior_metric = measure(torch.from_numpy(prior["mu"]), torch.from_numpy(prior["y"]))
        for result in fit["exports"].values():
            with np.load(result["predictions"]) as pred:
                result["candidate_minus_prior_group_CI95"] = ci_delta(
                    pred["mu"] - pred["y"], prior["mu"] - prior["y"], pred["locus_group"]
                )
    guarded = fit["exports"]["guarded"]
    promising = (
        fit["status"] == "COMPLETED"
        and guarded["epoch"] > 0
        and guarded["guards"]
        and guarded["metric"]["mae"] <= prior_metric["mae"] * 0.9975
        and guarded["candidate_minus_prior_group_CI95"][1] < 0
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
            "prior_raw_compact_reference": prior_metric,
            "base_guard_reference": base_reference,
            "scientific_scope": "one architecture-plus-six-epoch recipe; no matched six-epoch unchanged-pool rerun or isolated causal attribution",
            "test_labels_opened": False,
            "test_inputs_read": False,
            "automatic_follow_on": False,
            "release": "NOT_READY",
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
        raise ValueError("preserve stage; explicit resume with unchanged budget only")
    parent, status = verify_receipts(PARENT)
    if status["status"] != "completed":
        raise ValueError("verified completed parent required")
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
        "src/minimol/models/construct_peak_pool.py",
        "src/minimol/training/construct_peak_train.py",
        "tests/unit/test_construct_peak_pool.py",
        "docs/Reg_Peak_Pooling_Protocol.md",
        config["source"],
        config["base_validation"],
        config["prior_validation"],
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
            "short_cap_seconds": config["stage_cap_seconds"],
            "remaining_original_allocation_seconds": remaining,
            "parent_elapsed_charged_seconds": status["elapsed_seconds"],
            "budget_reset": False,
            "authorization": "new user request for a stronger compact architecture",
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
                "name": "peak_pool",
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
