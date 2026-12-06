"""Bounded stronger TRAIN/VAL GB1 controls; frozen consumed-cohort comparison."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from minimol import gb1_inference as native
from minimol import research_gb1 as gb1
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def development(config_path):
    c = read_json(config_path)
    if c.get("schema") != "minimol_gb1_controls_config_v1" or c["assay_id"] != gb1.ASSAY:
        raise ValueError("exact GB1 controls protocol required")
    for path, digest in c["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen control/runtime code changed")
    if sha256_file(WORKSPACE / c["rights_review"]) != c["rights_review_sha256"]:
        raise ValueError("scoped rights review changed")
    evidence = WORKSPACE / c["rights_evidence"]
    if sha256_file(evidence / "report.json") != c["rights_evidence_report_sha256"]:
        raise ValueError("source evidence changed")
    for row in read_json(evidence / "report.json"):
        if row["status"] != "FETCHED" or sha256_file(evidence / (row["name"] + ".txt")) != row["sha256"]:
            raise ValueError("source evidence missing/changed")
    root = WORKSPACE / c["data"]
    if sha256_file(root / "report.json") != c["data_report_sha256"]:
        raise ValueError("data contract changed")
    report = read_json(root / "report.json")
    if report["assay_id"] != gb1.ASSAY or report["imputed_supplement2_used"]:
        raise ValueError("only reviewed profiled GB1 assay required")
    parts = {}
    for role in ["train", "validation"]:
        path = root / f"{role}.parquet"
        if sha256_file(path) != report["files"][path.name]:
            raise ValueError("development table changed")
        parts[role] = pd.read_parquet(path)
    if set(parts["train"].group_id) & set(parts["validation"].group_id):
        raise ValueError("blocked context leakage")
    return c, report, parts


def fit(config_path, out):
    c, _, parts = development(config_path)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    train, val = parts["train"], parts["validation"]
    y = train.value.to_numpy(float)
    if y.min() < 0:
        raise ValueError("declared log1p link requires nonnegative TRAIN scores")
    predictions, scores = {}, {}
    for name in ["hgb_squared", "hgb_absolute", "pairwise_log1p"]:
        if name.startswith("hgb"):
            model = HistGradientBoostingRegressor(loss="squared_error" if name == "hgb_squared" else "absolute_error",
                max_iter=160, learning_rate=.1, max_leaf_nodes=31, min_samples_leaf=64,
                l2_regularization=1., max_bins=32, categorical_features=[True] * 4,
                early_stopping=False, random_state=11)
            model.fit(gb1.codes(train.amino_acids), y)
            values = model.predict(gb1.codes(val.amino_acids))
        else:
            model = Ridge(alpha=10., solver="lsqr", tol=1e-6, max_iter=2000)
            model.fit(gb1.features(train.amino_acids, pairs=True), np.log1p(y))
            values = np.maximum(0., np.expm1(model.predict(gb1.features(val.amino_acids, pairs=True))))
        joblib.dump(model, out / f"{name}.joblib")
        predictions[name] = values
        scores[name] = gb1.metrics(val.value.to_numpy(float), values)
    for name, value in [("train_mean", y.mean()), ("train_median", np.median(y))]:
        predictions[name] = np.full(len(val), value)
        scores[name] = gb1.metrics(val.value.to_numpy(float), predictions[name])
    legacy = WORKSPACE / c["legacy_controls"]
    if sha256_file(legacy / "report.json") != c["legacy_controls_report_sha256"]:
        raise ValueError("legacy controls report changed")
    legacy_report = read_json(legacy / "report.json")
    if legacy_report["data_report_sha256"] != c["data_report_sha256"] or legacy_report["code_sha256"] != sha256_file(gb1.__file__):
        raise ValueError("legacy controls must use the exact same data/runtime")
    for kind in ["additive", "pairwise"]:
        path = legacy / f"{kind}.joblib"
        if sha256_file(path) != legacy_report["files"][path.name]:
            raise ValueError("legacy control changed")
        model = joblib.load(path)
        name = f"legacy_{kind}"
        values = model.predict(gb1.features(val.amino_acids, pairs=kind == "pairwise"))
        joblib.dump(model, out / f"{name}.joblib")
        predictions[name] = values
        scores[name] = gb1.metrics(val.value.to_numpy(float), values)
    np.savez(out / "validation_predictions.npz", record_id=val.record_id.to_numpy(str), **predictions)
    best_rank = max([n for n in scores if scores[n]["spearman"] is not None], key=lambda n: scores[n]["spearman"])
    result = dict(schema="minimol_gb1_strong_controls_v1", validation=scores, selected_rank_control=best_rank,
                  selected_mae_control=min(scores, key=lambda n: scores[n]["mae"]),
                  train_mean=float(y.mean()), train_median=float(np.median(y)),
                  data_counts={r: len(f) for r, f in parts.items()}, test_inputs_read=False, test_labels_read=False,
                  trained_neural_models=False, weights_changed=False,
                  source_terms="scoped review;LOCAL_USE not a grant", automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def intervals(y, candidate, reference, groups, repeats=1000):
    unique = np.unique(groups)
    ids = [np.flatnonzero(groups == g) for g in unique]
    rng, rho, mae = np.random.default_rng(20261204), [], []
    for _ in range(repeats):
        rows = np.concatenate([ids[i] for i in rng.integers(len(ids), size=len(ids))])
        a = spearmanr(y[rows], candidate[rows]).statistic
        b = spearmanr(y[rows], reference[rows]).statistic
        if np.isfinite(a) and np.isfinite(b):
            rho.append(float(a - b))
        mae.append(float((abs(candidate[rows] - y[rows]) - abs(reference[rows] - y[rows])).mean()))
    return dict(spearman_difference=float(spearmanr(y, candidate).statistic - spearmanr(y, reference).statistic),
                spearman_ci95=np.quantile(rho, [.025, .975]).tolist(),
                mae_difference=float((abs(candidate-y)-abs(reference-y)).mean()),
                mae_ci95=np.quantile(mae, [.025, .975]).tolist(), groups=len(ids), repeats=repeats)


def assess(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_gb1_strong_assessment_v1" or sha256_file(__file__) != c["code_sha256"]:
        raise ValueError("frozen stronger-controls assessment required")
    root = WORKSPACE / c["controls"]
    if sha256_file(root / "report.json") != c["controls_report_sha256"]:
        raise ValueError("controls report changed")
    controls, protocol = read_json(root / "report.json"), read_json(root / "protocol.json")
    for name, digest in controls["files"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("current locally-trained controls changed")
    _, data_report, _ = development(root / "protocol.json")
    data = WORKSPACE / protocol["data"]
    path = data / "test_inputs.parquet"
    if sha256_file(path) != data_report["files"][path.name]:
        raise ValueError("archived test inputs changed")
    inputs = pd.read_parquet(path)
    predictions = {}
    for name in ["hgb_squared", "hgb_absolute", "pairwise_log1p", "legacy_additive", "legacy_pairwise"]:
        # Only models trained by this fixed current invocation; never arbitrary external pickle.
        model = joblib.load(root / f"{name}.joblib")
        if name.startswith("hgb"):
            values = model.predict(gb1.codes(inputs.amino_acids))
        elif name == "pairwise_log1p":
            values = np.maximum(0., np.expm1(model.predict(gb1.features(inputs.amino_acids, pairs=True))))
        else:
            values = model.predict(gb1.features(inputs.amino_acids, pairs=name == "legacy_pairwise"))
        predictions[name] = values
    for name in ["train_mean", "train_median"]:
        predictions[name] = np.full(len(inputs), controls[name])
    for name in ["single", "ensemble"]:
        item = c["bundles"][name]
        bundle = WORKSPACE / item["path"]
        if sha256_file(bundle / "report.json") != item["sha256"]:
            raise ValueError("bundle changed")
        values = []
        for offset in range(0, len(inputs), 4096):
            records = [dict(amino_acids=s, assay_id=gb1.ASSAY) for s in inputs.amino_acids.iloc[offset:offset+4096]]
            values.extend(r["prediction"] for r in native.predict(bundle, records))
        predictions[name] = np.array(values)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    np.savez(out / "predictions_before_labels.npz", record_id=inputs.record_id.to_numpy(str), **predictions)
    write_json(out / "prediction_receipt.json", dict(test_labels_decoded_here=False, test_previously_consumed=True,
               predictions_sha256=sha256_file(out / "predictions_before_labels.npz"), no_neural_fitting=True))
    path = data / "test_labels.parquet"
    if sha256_file(path) != data_report["files"][path.name]:
        raise ValueError("archived test labels changed")
    labels = pd.read_parquet(path)
    if not np.array_equal(inputs.record_id, labels.record_id):
        raise ValueError("test order mismatch")
    y = labels.value.to_numpy(float)
    rank_control = controls["selected_rank_control"]
    primary = intervals(y, predictions["single"], predictions[rank_control], inputs.group_id.to_numpy(str))
    result = dict(schema="minimol_gb1_strong_comparison_v1", metrics={n: gb1.metrics(y, p) for n, p in predictions.items()},
                  primary_spearman=primary, rank_control=rank_control, mae_control=controls["selected_mae_control"],
                  status="ARCHIVED_RANK_GAIN" if primary["spearman_ci95"][0] > 0 else "NO_CONFIRMED_ARCHIVED_RANK_GAIN",
                  primary="fixed seed11 single Spearman minus VAL-selected rank control;MAE secondary",
                  test_rows=len(y), test_previously_consumed=True, heldout_protein=False, official_cv=False,
                  trained_neural_models=False, independent_superiority_claim=False, automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit", "assess"])
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    print(json.dumps((fit if args.command == "fit" else assess)(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
