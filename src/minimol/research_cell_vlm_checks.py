"""Consistent NLL correction and native parity for frozen cell models;no fitting."""

import argparse
import copy

import numpy as np
from sklearn.metrics import log_loss

from minimol import research_cell_vlm as cell
from minimol import research_cell_vlm_eval as ensemble
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_specs import workspace_path
from minimol.tracking import sha256_file


def per_image_nll(labels, probabilities):
    # Use the exact same library/dtype/clipping convention as the cached aggregate metric.
    return np.array(
        [
            log_loss([int(y)], p[None, :], labels=list(range(8)))
            for y, p in zip(labels, probabilities, strict=True)
        ]
    )


def correct(assessment, protocol, out):
    assessment = workspace_path(assessment, "artifacts")
    p, root, _ = cell.protocol(protocol)
    original = read_json(assessment / "report.json")
    if original["status"] != "ASSESSED_FROZEN_MODELS":
        raise ValueError("existing frozen assessment required")
    with np.load(assessment / "predictions_before_labels.npz", allow_pickle=False) as f:
        pred = {k: f[k] for k in f.files}
    with np.load(root / "test_labels.npz", allow_pickle=False) as f:
        y = f["labels"]
    with np.load(root / "test_inputs.npz", allow_pickle=False) as f:
        x = f["images"]
    # Recompute comparisons only;all aggregate metrics remain those already reported.
    losses = {}
    for key in ["image_text_ensemble", "vision_only_ensemble", "text_only_TRAINprior"]:
        loss = per_image_nll(y, pred[key])
        expected = original["metrics"][key]["nll"]
        if abs(loss.mean() - expected) > 1e-6:
            raise ValueError("percase/aggregate NLL mismatch")
        losses[key] = loss
    import hashlib

    hashes = np.array([hashlib.sha256(a.tobytes()).hexdigest() for a in x])
    unique, inverse = np.unique(hashes, return_inverse=True)
    rng = np.random.default_rng(20261203)
    draws = rng.integers(len(unique), size=(1000, len(unique)))
    count = np.bincount(inverse)
    result = copy.deepcopy(original)
    for control in ["vision_only_ensemble", "text_only_TRAINprior"]:
        delta = losses["image_text_ensemble"] - losses[control]
        sums = np.bincount(inverse, weights=delta)
        samples = sums[draws].sum(1) / count[draws].sum(1)
        result["comparisons"][control]["nll"] = dict(
            image_text_minus_control=float(delta.mean()),
            exact_pixel_bootstrap_CI95=np.quantile(samples, [0.025, 0.975]).tolist(),
        )
    result["schema"] = "minimol_cell_vlm_assessment_v2"
    result["correction"] = dict(
        reason="Original comparisons used epsilon1e-12 while sklearn aggregate uses dtype-dependent clipping;corrected per-image log_loss with identical library/dtype convention.",
        original_report_sha256=sha256_file(assessment / "report.json"),
        predictions_sha256=sha256_file(assessment / "predictions_before_labels.npz"),
        code_sha256=sha256_file(__file__),
        no_weights_or_models_changed=True,
        no_training_or_selection=True,
        previously_opened_test_labels_re_read_for_metric_correction=True,
        old_report_preserved=True,
        protocol_sha256=sha256_file(protocol),
    )
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "report.json", result)
    return result


def parity(protocol, out, *, device="cpu"):
    cell.setup(device)
    _, root, _ = cell.protocol(protocol)
    with np.load(root / "validation.npz", allow_pickle=False) as f:
        x = f["images"]
    rows = []
    for kind in ["image_text", "vision_only"]:
        for seed in cell.SEEDS:
            run = f"artifacts/cell_vlm_v1/{kind}_seed{seed}"
            model, _ = cell.runtime(run)
            cpu = cell.infer(model, x)
            other = cell.infer(model.to(device), x, device)
            with np.load(run + "/validation_predictions.npz", allow_pickle=False) as f:
                saved = f["probabilities"]
            error = float(abs(cpu - other).max())
            saved_error = float(abs(cpu - saved).max())
            if error > 1e-5 or saved_error > 1e-5:
                raise ValueError("native CPU/device validation mismatch")
            rows.append(
                dict(
                    kind=kind,
                    seed=seed,
                    cpu_device_max_abs=error,
                    saved_validation_max_abs=saved_error,
                )
            )
    with np.load(root / "test_inputs.npz", allow_pickle=False) as f:
        images = f["images"][:64]
    records = [dict(image=a.tolist(), text=cell.PROMPTS[i % 8]) for i, a in enumerate(images)]
    native = ensemble.predict("artifacts/cell_vlm_v1/image_text_ensemble", records)
    actual = np.array([list(r["probabilities"].values()) for r in native])
    with np.load(
        "artifacts/cell_vlm_v1/assessment/predictions_before_labels.npz", allow_pickle=False
    ) as f:
        saved = f["image_text_ensemble"][:64]
    error = float(abs(actual - saved).max())
    flips = int((actual.argmax(1) != saved.argmax(1)).sum())
    if error > 1e-5 or flips:
        raise ValueError("native image/text replay mismatch")
    r = dict(
        schema="minimol_cell_vlm_native_checks_v1",
        status="PASS",
        validation=rows,
        native_records=64,
        native_max_abs=error,
        native_choice_disagreements=flips,
        test_labels_read=False,
        device=device,
        tolerance=1e-5,
        code_sha256=sha256_file(__file__),
    )
    write_json(cache_destination(out, "artifacts"), r)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("correct")
    q.add_argument("assessment")
    q.add_argument("--protocol", required=True)
    q.add_argument("--out", required=True)
    q = sub.add_parser("parity")
    q.add_argument("protocol")
    q.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    r = (
        correct(a.assessment, a.protocol, a.out)
        if a.command == "correct"
        else parity(a.protocol, a.out, device=a.device)
    )
    print(r.get("status"))


if __name__ == "__main__":
    main()
