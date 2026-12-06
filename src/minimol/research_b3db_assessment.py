"""One frozen B3DB chemistry-holdout assessment; predictions precede label decoding."""

import argparse
import json

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import load
from minimol.research_b3db_screen import Model, metrics, predict, representation
from minimol.tracking import sha256_file


def clustered_auc_delta(y, candidate, reference, families, repeats=1000, seed=20261204):
    unique = np.unique(families)
    groups = [np.flatnonzero(families == family) for family in unique]
    rng, values = np.random.default_rng(seed), []
    for _ in range(repeats):
        ids = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[ids])) == 2:
            values.append(roc_auc_score(y[ids], candidate[ids]) - roc_auc_score(y[ids], reference[ids]))
    if len(values) < repeats * .9:
        raise ValueError("insufficient two-class cluster bootstrap samples")
    return dict(delta=float(roc_auc_score(y, candidate) - roc_auc_score(y, reference)),
                ci95=[float(v) for v in np.quantile(values, [.025, .975])],
                resampling_unit="shared chemical family", valid_replicates=len(values), seed=seed)


def assess(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_b3db_assessment_config_v1":
        raise ValueError("frozen assessment required")
    if config["primary"] != "seed11_single_minus_extra_trees_auroc" or config["bootstrap_repeats"] != 1000:
        raise ValueError("predeclared single-model primary required")
    if sha256_file(__file__) != config["code_sha256"]:
        raise ValueError("assessment code changed")
    root, confirmation = WORKSPACE / config["screen"], WORKSPACE / config["confirmation"]
    for path, digest in [(root / "report.json", config["screen_report_sha256"]),
                         (confirmation / "report.json", config["confirmation_report_sha256"])]:
        if sha256_file(path) != digest:
            raise ValueError("frozen model reports changed")
    screen, third, protocol = read_json(root / "report.json"), read_json(confirmation / "report.json"), read_json(root / "protocol.json")
    if third["status"] != "CONFIRMATION_COMPLETE" or third["seed"] != 47:
        raise ValueError("fixed third seed confirmation required")
    if sha256_file(root / "protocol.json") != screen["files"]["protocol.json"]:
        raise ValueError("screen protocol changed")
    for path, digest in protocol["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("frozen numerical code changed")
    if sha256_file(confirmation / "protocol.json") != third["files"]["protocol.json"]:
        raise ValueError("confirmation protocol changed")
    third_protocol = read_json(confirmation / "protocol.json")
    if third_protocol["screen_report_sha256"] != config["screen_report_sha256"]:
        raise ValueError("confirmation linked to another screen")
    if sha256_file(WORKSPACE / "src/minimol/research_b3db_confirmation.py") != third_protocol["code_sha256"]:
        raise ValueError("confirmation code changed")
    data = WORKSPACE / protocol["data"]
    if sha256_file(data / "report.json") != protocol["data_report_sha256"]:
        raise ValueError("data protocol changed")
    data_report, parts = load(protocol["data"], ("train", "validation"))
    # Only the heldout structures are opened here. Targets are opened after predictions are persisted.
    path = data / "holdout_inputs.npz"
    if sha256_file(path) != data_report["files"][path.name]:
        raise ValueError("heldout inputs changed")
    with np.load(path, allow_pickle=False) as arrays:
        held = {k: arrays[k] for k in arrays.files}
    if sha256_file(root / "train_normalization.npz") != screen["files"]["train_normalization.npz"]:
        raise ValueError("normalization changed")
    with np.load(root / "train_normalization.npz", allow_pickle=False) as arrays:
        state = {k: arrays[k] for k in arrays.files}
    x, graphs = {}, {}
    selected = screen["selected"]
    for role, part in dict(parts, holdout=held).items():
        x[role], graphs[role] = representation(part["smiles"], selected["family"] == "stereo_dmpnn")
        x[role][:, 2048:] = np.clip((x[role][:, 2048:] - state["descriptor_mean"]) / state["descriptor_scale"], -10, 10)
    predictions = {}
    labelled = np.isfinite(parts["train"]["y"][:, 0])
    for name, control in [
        ("logistic", LogisticRegression(C=1, max_iter=2000, random_state=11)),
        ("extra_trees", ExtraTreesClassifier(n_estimators=128, min_samples_leaf=2,
                                             max_features=.5, n_jobs=2, random_state=11))]:
        control.fit(x["train"][labelled], parts["train"]["y"][labelled, 0])
        path = root / f"control_{name}_validation.npz"
        if sha256_file(path) != screen["files"][path.name]:
            raise ValueError("control validation predictions changed")
        with np.load(path, allow_pickle=False) as reference:
            if not np.allclose(reference["prediction"][:, 0], control.predict_proba(x["validation"])[:, 1], atol=1e-10, rtol=0):
                raise ValueError("deterministic control recovery parity failed")
        predictions[name] = np.column_stack([control.predict_proba(x["holdout"])[:, 1],
                                             np.full(len(held["smiles"]), float(state["regression_mean"]))])
    members = []
    for seed in [11, 29, 47]:
        if seed == 47:
            path, pins = confirmation / "weights.pt", third["files"]
        else:
            row = next(r for r in screen["results"] if r["family"] == selected["family"]
                       and r["size"] == selected["size"] and r["seed"] == seed)
            if row["status"] != "SCREEN_COMPLETE":
                raise ValueError("incomplete screen member")
            path, pins = root / (row["name"] + ".pt"), screen["files"]
        if sha256_file(path) != pins[path.name]:
            raise ValueError("frozen weight changed")
        model = Model(selected["family"], selected["size"]).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        probability = predict(model, x["holdout"], graphs["holdout"], "cpu",
                              float(state["regression_mean"]), float(state["regression_scale"]))
        predictions[f"seed{seed}"] = probability
        members.append(dict(seed=seed, weights_sha256=sha256_file(path), parameters=sum(p.numel() for p in model.parameters())))
    predictions["ensemble_11_29_47"] = np.mean([predictions[f"seed{s}"] for s in [11, 29, 47]], axis=0)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", config)
    np.savez(out / "frozen_predictions.npz", entity_id=held["entity_id"], **predictions)
    write_json(out / "prediction_receipt.json", dict(holdout_labels_decoded=False,
               predictions_sha256=sha256_file(out / "frozen_predictions.npz"), members=members,
               no_fitting_after_this_receipt=True))
    # First heldout outcome decoding in any fitting/evaluation path of this experiment.
    _, decoded = load(protocol["data"], ("holdout",))
    part = decoded["holdout"]
    if not np.array_equal(part["entity_id"], held["entity_id"]):
        raise ValueError("heldout alignment changed")
    mask = np.isfinite(part["y"][:, 0])
    primary = clustered_auc_delta(part["y"][mask, 0], predictions["seed11"][mask, 0],
                                  predictions["extra_trees"][mask, 0], part["family_id"][mask])
    result = dict(schema="minimol_b3db_assessment_v1", primary=primary,
                  metrics={name: metrics(part["y"], value) for name, value in predictions.items()},
                  status="PRIMARY_GAIN_CONFIRMED_ON_THIS_CHEMISTRY_HOLDOUT" if primary["ci95"][0] > 0 else "NO_CONFIRMED_PRIMARY_GAIN",
                  classification_n=int(mask.sum()), logbb_n=int(np.isfinite(part["y"][:, 1]).sum()),
                  parameters_single=members[0]["parameters"], parameters_ensemble=sum(m["parameters"] for m in members),
                  source_study_disjoint=False, holdout_now_consumed=True, external_scored=False,
                  logbb_claim="auxiliary head;controls use TRAIN mean;no strong regression superiority comparison",
                  selection="seed11 single primary;fixed three-seed ensemble secondary;no test selection",
                  scope="shared family chemistry holdout,not official author split/independent study/SOTA",
                  automatic_publication=False, files={p.name: sha256_file(p) for p in out.iterdir()})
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
