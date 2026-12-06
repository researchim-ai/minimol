"""One fixed BBB assessment: persist every prediction before decoding test Y."""

import argparse
import json

import numpy as np
import pandas as pd

from minimol import research_bbb as bbb
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.research_admet_canonical import identity
from minimol.tracking import sha256_file


def paired_intervals(y, predictions, groups, repeats=2000):
    group_names = sorted(set(groups))
    indices = [np.flatnonzero(np.asarray(groups) == name) for name in group_names]
    rng = np.random.default_rng(20261204)
    result = {name: [] for name in ("logistic", "tanimoto5", "prior")}
    for _ in range(repeats):
        chosen = np.concatenate([indices[i] for i in rng.integers(len(indices), size=len(indices))])
        if len(np.unique(y[chosen])) != 2:
            continue
        candidate = bbb.metrics(y[chosen], predictions["ensemble"][chosen])["auroc"]
        for name in result:
            result[name].append(candidate - bbb.metrics(y[chosen], predictions[name][chosen])["auroc"])
    if not result["prior"]:
        raise ValueError("no valid two-class bootstrap replicates")
    return {name: dict(auroc_difference=float(bbb.metrics(y, predictions["ensemble"])["auroc"] -
                                             bbb.metrics(y, predictions[name])["auroc"]),
                       ci95=np.quantile(values, [.025, .975]).tolist(),
                       valid_replicates=len(values)) for name, values in result.items()}


def assess(config_path, out):
    config = read_json(config_path)
    if set(config) != {"schema", "ensemble", "ensemble_report_sha256", "controls", "controls_report_sha256"}:
        raise ValueError("strict BBB assessment config required")
    if config["schema"] != "minimol_bbb_assessment_config_v1":
        raise ValueError("BBB assessment config required")
    ensemble_root = bbb.artifact(config["ensemble"])
    control_root = bbb.artifact(config["controls"])
    for root, pin in [(ensemble_root, config["ensemble_report_sha256"]),
                      (control_root, config["controls_report_sha256"])]:
        if sha256_file(root / "report.json") != pin:
            raise ValueError("predeclared model pin changed")
    ensemble = read_json(ensemble_root / "report.json")
    _, controls, _ = bbb.load(control_root)
    if ensemble.get("schema") != "minimol_bbb_ensemble_v1" or controls["protocol"] != ensemble["protocol"]:
        raise ValueError("matched fixed models required")
    protocol = ensemble["protocol"]
    data = bbb.artifact(protocol["data"])
    if sha256_file(data / "report.json") != protocol["data_report_sha256"]:
        raise ValueError("data report pin changed")
    source = read_json(data / "report.json")
    if sha256_file(data / "test_inputs.csv") != source["files"]["test_inputs.csv"]:
        raise ValueError("test inputs changed")
    inputs = pd.read_csv(data / "test_inputs.csv", keep_default_na=False)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "lock.json", dict(config=config, code_sha256=sha256_file(__file__),
                                       primary="auroc", ensemble="fixed equal probability mean",
                                       thresholds="fixed 0.5 secondary only", test_scored_before_lock=False,
                                       bootstrap="2000 paired nonempty Murcko scaffold clusters;acyclic canonical identity"))
    records = [dict(smiles=value) for value in inputs.Drug]
    predictions = {}
    for member in ensemble["members"]:
        report = read_json(bbb.artifact(member["run"]) / "report.json")
        predictions[f"seed{report['seed']}"] = np.array([r["probability"] for r in bbb.predict(member["run"], records)])
    predictions["ensemble"] = np.array([r["probability"] for r in bbb.predict(ensemble_root, records)])
    x, valid = bbb.features(inputs.Drug.tolist())
    control_scores = bbb.control_predict(control_root / "controls.npz", x, controls["train_prior"])
    for name, probability in control_scores.items():
        probability[~valid] = controls["train_prior"]
        predictions[name] = probability
    # This file is durable before *any* original test label decoding in this evaluator.
    np.savez(out / "predictions_before_labels.npz", source_row=inputs.source_row.to_numpy(),
             valid_structure=valid, **predictions)
    prediction_pin = sha256_file(out / "predictions_before_labels.npz")
    if sha256_file(data / "test_reference.csv") != source["source_pins"]["test.csv"]:
        raise ValueError("original test changed")
    reference = pd.read_csv(data / "test_reference.csv", keep_default_na=False)
    if len(reference) != len(inputs) or not np.array_equal(inputs.source_row, np.arange(len(inputs))):
        raise ValueError("full test row order required")
    if not reference[["Drug_ID", "Drug"]].equals(inputs[["Drug_ID", "Drug"]]):
        raise ValueError("test record alignment changed")
    y = reference.Y.to_numpy(np.float64)
    groups = []
    for index, value in enumerate(inputs.Drug):
        key, scaffold = identity(value)
        groups.append("scaffold:" + scaffold if scaffold else "identity:" + (key or f"invalid:{index}"))
    intervals = paired_intervals(y, predictions, groups)
    report = dict(schema="minimol_bbb_assessment_v1", config=config, primary_metric="auroc",
                  test_rows=len(y), test_unique_clusters=len(set(groups)),
                  full_test_rows_preserved=True, invalid_structure_fallbacks=int((~valid).sum()),
                  scores={name: bbb.metrics(y, probability) for name, probability in predictions.items()},
                  ensemble_minus_control=intervals,
                  confirmed_auroc_win_over_all_controls=all(r["ci95"][0] > 0 for r in intervals.values()),
                  prediction_sha256=prediction_pin,
                  predictions_saved_before_test_label_decode=True,
                  parameters=dict(single=66113, ensemble=ensemble["parameters"], logistic=2049),
                  scope="Archived original test, own conservative training/inner split; not a new independent cohort or official multi-seed TDC submission",
                  rights="LOCAL_USE; no clinical validity or public release permission",
                  code_sha256=sha256_file(__file__))
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(assess(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
