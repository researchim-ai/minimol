"""Independent development replay and cached holdout recomputation for the mRNA pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from minimol import mrna_runtime as native
from minimol import research_mrna_context as study


@threadpool_limits.wrap(limits=2)
def development(config, out):
    c = study.protocol(config)
    root = study.ROOT / c["data"]
    r, f, maps, mask, numeric = study.data(root)
    if r["protocol_sha256"] != native.lab_runtime.sha(config):
        raise ValueError("dataset protocol differs")
    for key in ["gene", "group"]:
        if f.groupby(key).role.nunique().max() != 1:
            raise ValueError("gene/group leakage")
    for key in native.REGIONS:
        part = f[f[key] != ""]
        if part.groupby(key).role.nunique().max() != 1:
            raise ValueError("region identity leakage")
    train = f.role.to_numpy() == "train"
    val = f.role.to_numpy() == "validation"
    y = study.labels(root, f, "train")
    vy = study.labels(root, f, "validation")
    controls = study.ROOT / c["controls"]
    cr = study.checked_run(controls)
    state = json.loads((controls / "normalization.json").read_text())
    if not np.array_equal(state["numeric_mean"], numeric[train].mean(0)) or not np.array_equal(
        state["numeric_scale"], np.maximum(numeric[train].std(0), 1e-6)
    ):
        raise ValueError("normalizer is not TRAIN-only")
    if state["target_mean"] != float(y.mean()) or state["target_scale"] != float(
        max(y.std(), 1e-6)
    ):
        raise ValueError("target normalization differs from TRAIN")
    with np.load(controls / "controls.npz", allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    vx = native.flat(maps[val], mask[val], numeric[val])
    control_scores = {
        k: study.mae(vy, native.lab_runtime.numeric_predict(arrays, vx, k, False))
        for k in ["constant", "linear", "extra_trees"]
    }
    if (
        control_scores != cr["validation_mae"]
        or min(control_scores, key=control_scores.get) != cr["selected"]
    ):
        raise ValueError("validation comparator selection differs")
    sample = np.r_[np.flatnonzero(train)[:8], np.flatnonzero(val)[:8]]
    records = f.iloc[sample][native.REGIONS].to_dict("records")
    encoded = native.encode(records)
    if any(
        not np.array_equal(x[sample], z)
        for x, z in zip([maps, mask, numeric], encoded, strict=True)
    ):
        raise ValueError("cached features differ from native full-region encoder")
    result = {}
    predictions = []
    torch.set_num_threads(2)
    for seed in c["seeds"]:
        runroot = study.ROOT / c["runs"][str(seed)]
        report = study.checked_run(runroot)
        history = json.loads((runroot / "history.json").read_text())
        selected = min(history, key=lambda h: h["validation_mae"])
        if selected["epoch"] != report["best_epoch"] or len(history) != report["complete_epochs"]:
            raise ValueError("checkpoint selection not minimum complete-epoch validation")
        net = native.Network()
        net.load_state_dict(
            torch.load(runroot / "weights.pt", map_location="cpu", weights_only=True)
        )
        pred = native.neural_predict(net, maps[val], mask[val], numeric[val], state)
        with np.load(runroot / "validation_predictions.npz", allow_pickle=False) as z:
            error = float(np.max(np.abs(pred - z["prediction"])))
        if error > 1e-8 or study.mae(vy, pred) != report["validation_mae"]:
            raise ValueError("native weight replay mismatch")
        if not np.array_equal(
            json.loads((runroot / "normalization.json").read_text())["numeric_mean"],
            state["numeric_mean"],
        ):
            raise ValueError("member normalization differs")
        predictions.append(pred)
        result[str(seed)] = dict(
            validation_mae=report["validation_mae"],
            replay_error=error,
            complete_epochs=report["complete_epochs"],
            best_epoch=report["best_epoch"],
        )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="PASS_FROZEN_THREE_SEEDS_CONTROLS_SPLITS_AND_NATIVE_REPLAY",
        seeds=result,
        ensemble_validation_mae=study.mae(vy, np.mean(predictions, axis=0)),
        control_validation_mae=control_scores,
        selected_control=cr["selected"],
        test_targets_decoded=False,
        protocol_sha256=native.lab_runtime.sha(config),
    )
    study.write(out / "report.json", report)
    return report


def cached(config, predictions, assessment, out):
    study.protocol(config)
    predictions = Path(predictions)
    assessment = Path(assessment)
    r = json.loads((assessment / "report.json").read_text())
    p = json.loads((predictions / "report.json").read_text())
    if (
        native.lab_runtime.sha(assessment / "labels.npz") != r["labels_sha256"]
        or native.lab_runtime.sha(predictions / "predictions.npz") != r["predictions_sha256"]
    ):
        raise ValueError("cached evidence hashes differ")
    with np.load(assessment / "labels.npz", allow_pickle=False) as z:
        y = z["target"].copy()
        rows = z["source_row"].copy()
    with np.load(predictions / "predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(rows, z["source_row"]):
            raise ValueError("cached label alignment differs")
        groups = z["group"].copy()
        values = {k: z[k].copy() for k in z.files if k not in {"source_row", "group"}}
    actual = study.score(y, values, groups, p["selected_control"])
    if any(actual[k] != r[k] for k in actual):
        raise ValueError("cached metrics/intervals mismatch")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="PASS_CACHED_ALL_METRICS_AND_GROUP_INTERVALS",
        original_source_targets_reread=False,
        quality_gate_pass=actual["quality_gate_pass"],
    )
    study.write(out / "report.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    a = sub.add_parser("development")
    a.add_argument("config")
    a.add_argument("--out", required=True)
    a = sub.add_parser("cached")
    a.add_argument("config")
    a.add_argument("--predictions", required=True)
    a.add_argument("--assessment", required=True)
    a.add_argument("--out", required=True)
    a = p.parse_args(argv)
    result = (
        development(a.config, a.out)
        if a.operation == "development"
        else cached(a.config, a.predictions, a.assessment, a.out)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
