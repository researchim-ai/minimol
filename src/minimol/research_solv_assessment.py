"""Frozen full-row Solv assessment on an explicitly consumed archived test."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from rdkit import rdBase

from minimol import solv_inference as native
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_continuous_checks import metrics
from minimol.research_b3db_data import structure
from minimol.research_lipo import features
from minimol.research_solv import control_predict, normalize, prediction, representation
from minimol.research_solv_data import load
from minimol.tracking import sha256_file


def paired_mae_interval(y, candidate, reference, families, repeats=2000):
    groups = [np.flatnonzero(families == f) for f in np.unique(families)]
    delta = np.abs(candidate - y) - np.abs(reference - y)
    rng, samples = np.random.default_rng(20261204), []
    for _ in range(repeats):
        rows = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        samples.append(float(delta[rows].mean()))
    return dict(mae_difference=float(delta.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                repeats=repeats, seed=20261204, resampling_unit="shared scaffold/connectivity family")


def assess(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_solv_assessment_config_v1" or config["primary"] != "seed11_single_MAE_minus_VAL_selected_control":
        raise ValueError("frozen single-model MAE primary required")
    if sha256_file(__file__) != config["code_sha256"]:
        raise ValueError("assessment code changed")
    screen = WORKSPACE / config["screen"]
    if sha256_file(screen / "report.json") != config["screen_report_sha256"]:
        raise ValueError("screen changed")
    report, protocol = read_json(screen / "report.json"), read_json(screen / "protocol.json")
    if sha256_file(screen / "protocol.json") != report["files"]["protocol.json"]:
        raise ValueError("protocol changed")
    for path, digest in protocol["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen runtime changed")
    if sha256_file(WORKSPACE / protocol["data"] / "report.json") != protocol["data_report_sha256"]:
        raise ValueError("data contract changed")
    data_report, _ = load(protocol["data"])
    source = WORKSPACE / data_report["source"]
    if sha256_file(source / "report.json") != data_report["source_report_sha256"]:
        raise ValueError("archive source report changed")
    path = source / "test_inputs.csv"
    if sha256_file(path) != data_report["original_test_pins"][path.name]:
        raise ValueError("test inputs changed")
    frame = pd.read_csv(path, keep_default_na=False)
    records = [dict(smiles=s) for s in frame.Drug]
    bundles = {}
    for name in ["single", "ensemble"]:
        item = config["bundles"][name]
        root = WORKSPACE / item["path"]
        if sha256_file(root / "report.json") != item["sha256"]:
            raise ValueError("bundle changed")
        bundles[name] = native.load(root)
        if bundles[name][0]["screen_report_sha256"] != config["screen_report_sha256"]:
            raise ValueError("bundle linked to another screen")
    if bundles["single"][0]["parameters"] * 3 != bundles["ensemble"][0]["parameters"]:
        raise ValueError("single and ensemble must match architecture")
    if bundles["single"][2] != bundles["ensemble"][2]:
        raise ValueError("normalization mismatch")
    state = bundles["single"][2]
    valid, canonical, families = [], [], []
    for i, record in enumerate(records):
        with rdBase.BlockLogs():
            info = structure(record["smiles"])
        good = info is not None and info[3] <= 256
        valid.append(good)
        if good:
            canonical.append(info[0])
            families.append("scaffold:" + info[1] if info[1] else "connectivity:" + info[2])
        else:
            families.append(f"invalid:{i}")
    valid, families = np.array(valid), np.array(families)
    x, graphs = representation(canonical, graphs=bundles["single"][0]["family"] == "stereo_dmpnn")
    x = normalize(x, state)
    predictions = {}
    for seed, model in zip([11, 29, 47], bundles["ensemble"][1], strict=True):
        values = np.full(len(frame), state["train_median"], np.float64)
        values[valid] = prediction(model, x, graphs, "cpu", state)
        predictions[f"seed{seed}"] = values
    predictions["single"] = predictions["seed11"].copy()
    predictions["ensemble"] = np.mean([predictions[f"seed{s}"] for s in [11, 29, 47]], axis=0)
    controls_path = screen / "controls.npz"
    if sha256_file(controls_path) != report["files"][controls_path.name]:
        raise ValueError("controls changed")
    bit = normalize(features(canonical)[0], state)
    with np.load(controls_path, allow_pickle=False) as arrays:
        for name in report["controls"]:
            values = np.full(len(frame), state["train_median"], np.float64)
            values[valid] = control_predict(arrays, x if name.endswith("count") else bit, name, state)
            predictions[name] = values
    predictions["train_median"] = np.full(len(frame), state["train_median"], np.float64)
    # Check inference path parity before labels are decoded.
    for name in ["single", "ensemble"]:
        values = np.array([r["value"] for r in native.predict(WORKSPACE / config["bundles"][name]["path"], records)])
        if not np.allclose(values, predictions[name], atol=1e-10, rtol=0):
            raise ValueError("bundle/numerical parity failed")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", config)
    np.savez(out / "frozen_predictions.npz", source_row=frame.source_row.to_numpy(), valid=valid, **predictions)
    write_json(out / "prediction_receipt.json", dict(test_labels_decoded_this_assessment=False,
               predictions_sha256=sha256_file(out / "frozen_predictions.npz"), no_fitting_after_prediction=True,
               archived_test_previously_consumed=True))
    path = source / "test_reference.csv"
    if sha256_file(path) != data_report["original_test_pins"][path.name]:
        raise ValueError("test reference changed")
    reference = pd.read_csv(path, keep_default_na=False)
    if len(reference) != len(frame) or not np.array_equal(reference.Drug.to_numpy(), frame.Drug.to_numpy()):
        raise ValueError("archive row order mismatch")
    y = reference.Y.to_numpy(float)
    primary_control = report["primary_control"]
    primary = paired_mae_interval(y, predictions["single"], predictions[primary_control], families)
    result = dict(schema="minimol_solv_assessment_v1", primary_control=primary_control, primary=primary,
                  metrics={name: metrics(y, values) for name, values in predictions.items()},
                  status="ARCHIVED_COHORT_PRIMARY_GAIN" if primary["ci95"][1] < 0 else "NO_CONFIRMED_ARCHIVED_COHORT_GAIN",
                  full_test_rows=len(y), fallback_rows=np.flatnonzero(~valid).tolist(),
                  parameters_single=bundles["single"][0]["parameters"],
                  parameters_ensemble=bundles["ensemble"][0]["parameters"],
                  archived_test_previously_consumed=True, independent_superiority_claim=False,
                  selection="two-seed VAL architecture;seed11 fixed single primary;fixed3seed mean secondary",
                  units="log10(mol/L)", official_training_protocol=False, automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    print(json.dumps(assess(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
