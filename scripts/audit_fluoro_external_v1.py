"""Replay external metrics and measure label-free feature shift; never modify model predictions."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import selected_table
from minimol.fluoro_external import locked

ROOT = Path("artifacts/fluoro_external_v1/run")


def main():
    root, lock = locked(ROOT)
    report = json.loads((root / "assessment.json").read_text())
    prediction = json.loads((root / "prediction.json").read_text())
    if report["prediction_sha256"] != sha(root / "predictions.npz") or prediction[
        "lock_sha256"
    ] != sha(root / "lock.json"):
        raise ValueError("external assessment binding changed")
    c = lock["config"]
    paths = [r["path"] for r in json.loads(Path(c["source_receipts"]).read_text())["files"]]
    frame = selected_table(paths, [c["assay"]["DMS_id"]], ["DMS_id", "mutant", "DMS_score"])
    labels = {r.mutant: float(r.DMS_score) for r in frame.itertuples()}
    rows = json.loads((root / "rows.json").read_text())
    y = np.array([labels[r["mutant"]] for r in rows])
    counts = np.array([r["mutation_count"] for r in rows])
    with np.load(root / "predictions.npz", allow_pickle=False) as values:
        for method in values.files:
            score = float(spearmanr(y, values[method]).statistic)
            if abs(score - report["scores"][method]["spearman"]) > 1e-12:
                raise ValueError("independent Spearman replay differs")
            for group, expected in report["scores"][method]["within_count"].items():
                mask = counts == int(group)
                if expected["rows"] != int(mask.sum()):
                    raise ValueError("count stratum differs")
                if expected["spearman"] is not None:
                    actual = float(spearmanr(y[mask], values[method][mask]).statistic)
                    if abs(actual - expected["spearman"]) > 1e-12:
                        raise ValueError("within-count replay differs")
    train = np.load("artifacts/fluoro_transfer_v1/data/train_features.npy", mmap_mode="r")
    x = np.load(root / "features.npy", mmap_mode="r")
    low, high = train.min(0), train.max(0)
    with np.load(c["normalization"]) as normal:
        mean, scale = normal["mean"], normal["scale"]
    groups = {
        "substitution_counts": (0, 400),
        "reference_composition": (400, 420),
        "variant_composition": (420, 440),
        "position_histogram": (440, 456),
        "local_context": (456, 596),
        "global_mutation_scalars": (596, 601),
    }
    shift = {}
    for name, (a, b) in groups.items():
        outside = (x[:, a:b] < low[a:b]) | (x[:, a:b] > high[a:b])
        z = np.abs((x[:, a:b] - mean[a:b]) / scale[a:b])
        shift[name] = dict(
            feature_values_outside_train_range_fraction=float(outside.mean()),
            rows_with_any_outside_train_range_fraction=float(outside.any(1).mean()),
            max_abs_train_standardized_value=float(z.max()),
            train_constant_dimensions=int(np.sum(low[a:b] == high[a:b])),
        )
    write(
        root.parent / "verification.json",
        dict(
            status="PASS_INDEPENDENT_EXTERNAL_METRIC_REPLAY_AND_INPUT_SHIFT_AUDIT",
            assessment_sha256=sha(root / "assessment.json"),
            prediction_sha256=sha(root / "predictions.npz"),
            runner_sha256=sha(__file__),
            rows=len(rows),
            excluded_prior_rows=len(lock["excluded_prior_mutants"]),
            source_study_different=True,
            independent_lab=False,
            heldout_family=False,
            feature_shift=shift,
            shift_scope="Descriptive label-free covariate differences, not causal proof or evaluation of a modified model",
            model_modified=False,
            new_training=False,
            cohort_consumed=True,
        ),
    )


if __name__ == "__main__":
    main()
