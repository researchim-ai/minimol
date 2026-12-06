"""Frozen Spearman-primary ADMET ranking assessment with prediction-before-label ordering."""

import argparse
import json

import numpy as np
import pandas as pd

from minimol import admet_rank_inference as native
from minimol import research_admet_rank as reg
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_admet_canonical import identity
from minimol.research_admet_rank import metrics
from minimol.tracking import sha256_file


def paired_intervals(y, predictions, groups, repeats=2000):
    indices = [np.flatnonzero(np.asarray(groups) == name) for name in sorted(set(groups))]
    names = ["ridge", "extra_trees", "tanimoto5"]
    rng = np.random.default_rng(20261204)
    sampled = {name: [] for name in names}
    for _ in range(repeats):
        rows = np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])
        candidate = metrics(y[rows], predictions["ensemble"][rows])["spearman"]
        if candidate is None:
            continue
        for name in names:
            control = metrics(y[rows], predictions[name][rows])["spearman"]
            if control is not None:
                sampled[name].append(candidate - control)
    candidate = metrics(y, predictions["ensemble"])["spearman"]
    result = {}
    for name in names:
        control = metrics(y, predictions[name])["spearman"]
        values = sampled[name]
        result[name] = dict(spearman_difference=None if candidate is None or control is None else candidate - control,
                            ci95=None if not values else np.quantile(values, [.025, .975]).tolist(),
                            requested_replicates=repeats, valid_replicates=len(values))
    return result


def assess(path, out):
    config = read_json(path)
    if set(config) != {"schema", "models", "controls", "bundles"} or config["schema"] != "minimol_admet_rank_assessment_config_v1":
        raise ValueError("strict frozen Spearman ADMET assessment config required")
    loaded = []
    for member in config["models"]:
        root = reg.artifact(member["run"])
        if sha256_file(root / "report.json") != member["report_sha256"]:
            raise ValueError("model pin changed")
        loaded.append(reg.load(root))
    if [m[1]["seed"] for m in loaded] != reg.SEEDS:
        raise ValueError("all predeclared seeds required")
    control_root = reg.artifact(config["controls"]["run"])
    if sha256_file(control_root / "report.json") != config["controls"]["report_sha256"]:
        raise ValueError("control pin changed")
    _, controls, _ = reg.load(control_root)
    if any(m[1]["protocol"] != controls["protocol"] for m in loaded):
        raise ValueError("matched protocol required")
    if set(config["bundles"]) != {"single", "ensemble", "ridge", "extra_trees"}:
        raise ValueError("all predeclared bundles required")
    for member in config["bundles"].values():
        if sha256_file(reg.artifact(member["run"]) / "report.json") != member["report_sha256"]:
            raise ValueError("bundle pin changed")
    protocol = controls["protocol"]
    data = reg.artifact(protocol["data"])
    if sha256_file(data / "report.json") != protocol["data_report_sha256"]:
        raise ValueError("data report changed")
    source = read_json(data / "report.json")
    if sha256_file(data / "test_inputs.csv") != source["files"]["test_inputs.csv"]:
        raise ValueError("test inputs changed")
    inputs = pd.read_csv(data / "test_inputs.csv", keep_default_na=False)
    records = [dict(smiles=value) for value in inputs.Drug]
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "lock.json", dict(config=config, code_sha256=sha256_file(__file__), primary="spearman",
                                       test_scored_in_this_pilot=False, bootstrap_replicates=2000,
                                       scope="archived test already public/historically accessible;not a new independent cohort"))
    predictions = {f"seed{report['seed']}": np.array([r["rank_score"] for r in reg.predict(root, records)])
                   for root, report, _ in loaded}
    predictions["ensemble"] = np.mean(list(predictions.values()), axis=0)
    x, valid = reg.features(inputs.Drug.tolist())
    predictions["ensemble"][~valid] = controls["state"]["train_rank_median"]
    for name, value in reg.control_predict(control_root / "controls.npz", x, controls["state"]).items():
        value[~valid] = controls["state"]["train_rank_median"]
        predictions[name] = value
    native_errors = {}
    for name, member in config["bundles"].items():
        values = np.array([r["rank_score"] for r in native.predict(member["run"], records)])
        expected = predictions["seed11" if name == "single" else name]
        native_errors[name] = float(np.max(np.abs(values - expected)))
    if max(native_errors.values()) > 1e-6:
        raise ValueError("native bundle prediction parity failed")
    np.savez(out / "predictions_before_labels.npz", source_row=inputs.source_row.to_numpy(),
             valid_structure=valid, **predictions)
    pin = sha256_file(out / "predictions_before_labels.npz")
    if sha256_file(data / "test_reference.csv") != source["source_pins"]["test.csv"]:
        raise ValueError("archived test changed")
    reference = pd.read_csv(data / "test_reference.csv", keep_default_na=False)
    if (len(reference) != len(inputs) or not np.array_equal(inputs.source_row, np.arange(len(inputs))) or
            not reference[["Drug_ID", "Drug"]].equals(inputs[["Drug_ID", "Drug"]])):
        raise ValueError("full archived test row alignment required")
    y = reference.Y.to_numpy(np.float64)
    groups = []
    for index, value in enumerate(inputs.Drug):
        key, scaffold = identity(value)
        groups.append("scaffold:" + scaffold if scaffold else "identity:" + (key or f"invalid:{index}"))
    comparisons = paired_intervals(y, predictions, groups)
    result = dict(schema="minimol_admet_rank_assessment_v1", config=config, primary_metric="spearman",
                  endpoint=controls["endpoint"], test_rows=len(y), test_unique_clusters=len(set(groups)), full_test_rows_preserved=True,
                  predictions_saved_before_test_label_decode=True, prediction_sha256=pin,
                  scores={name: metrics(y, p) for name, p in predictions.items()},
                  ensemble_minus_control=comparisons,
                  confirmed_spearman_win_over_all_controls=all(r["ci95"] is not None and r["ci95"][0] > 0 for r in comparisons.values()),
                  score_is_physical_value_or_probability=False,
                  native_bundle_max_errors=native_errors, invalid_structure_fallbacks=int((~valid).sum()),
                  fallback_source_rows=inputs.loc[~valid, "source_row"].tolist(),
                  fallback_value=controls["state"]["train_rank_median"],
                  parameters=dict(single=66369, ensemble=199107, ridge=2057),
                  code_sha256=sha256_file(__file__),
                  scope="Archive test;own scaffold-inner TRAIN/validation;not fresh independent or official TDC multi-run protocol",
                  rights="LOCAL_USE; no publication permission")
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(assess(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
