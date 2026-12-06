"""Family-crossfit Platt calibration on B3DB validation; no automatic deployment."""

import argparse
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import brier_score_loss

from minimol import b3db_inference as native
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import key, load
from minimol.tracking import sha256_file


def transform(p, state):
    return expit(state["slope"] * logit(np.clip(np.asarray(p, float), 1e-6, 1-1e-6)) + state["intercept"])


def fit_platt(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    if p.shape != y.shape or len(y) < 20 or set(np.unique(y)) != {0., 1.}:
        raise ValueError("aligned two-class calibration data required")
    x = logit(np.clip(p, 1e-6, 1-1e-6))

    def objective(ab):
        a, b = ab
        raw = a*x + b
        residual = expit(raw) - y
        value = np.mean(np.logaddexp(0., raw)-y*raw) + .00005*((a-1)**2+b*b)
        gradient = np.array([np.mean(residual*x)+.0001*(a-1), np.mean(residual)+.0001*b])
        return value, gradient

    fitted = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B", bounds=[(0., None), (None, None)])
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise ValueError("calibration optimizer failed")
    return dict(slope=float(fitted.x[0]), intercept=float(fitted.x[1]))


def fit(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_bbb_calibration_config_v1" or sha256_file(__file__) != c["code_sha256"]:
        raise ValueError("frozen validation-only calibration protocol required")
    if sha256_file(WORKSPACE / c["data"] / "report.json") != c["data_report_sha256"]:
        raise ValueError("data contract changed")
    _, parts = load(c["data"], ("validation",))
    frame = parts["validation"]
    path = WORKSPACE / c["validation_predictions"]
    if sha256_file(path) != c["validation_predictions_sha256"]:
        raise ValueError("base prediction changed")
    with np.load(path, allow_pickle=False) as arrays:
        if not np.array_equal(arrays["entity_id"], frame["entity_id"]):
            raise ValueError("calibration order mismatch")
        probability = arrays["prediction"][:, 0].astype(float)
    mask = np.isfinite(frame["y"][:, 0])
    p, y = probability[mask], frame["y"][mask, 0]
    groups = frame["family_id"][mask]
    folds = np.array([int(key("bbb-calibration-v1:"+g)[:8], 16) % 5 for g in groups])
    crossfit, states = np.empty(len(y)), []
    for fold in range(5):
        train, val = folds != fold, folds == fold
        if not val.any():
            raise ValueError("empty calibration fold")
        state = fit_platt(p[train], y[train])
        crossfit[val] = transform(p[val], state)
        states.append(state)
    state = fit_platt(p, y)
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    write_json(out / "protocol.json", c)
    write_json(out / "calibration.json", state)
    np.savez(out / "crossfit_validation.npz", probability=crossfit, entity_id=frame["entity_id"][mask], folds=folds)
    base = float(brier_score_loss(y, p))
    score = float(brier_score_loss(y, crossfit))
    result = dict(schema="minimol_bbb_calibration_v1", state=state, fold_states=states,
                  classification_rows=len(y), calibration_parameters=2, base_validation_brier=base,
                  crossfit_validation_brier=score, delta_brier=score-base,
                  status="CROSSFIT_VALIDATION_GAIN" if score < base else "NO_CROSSFIT_VALIDATION_GAIN",
                  source_validation_already_used_for_model_selection=True, independent_evidence=False,
                  deployment_changed=False, holdout_labels_read=False, external_labels_read=False,
                  scope="family crossfit mitigates calibration fit bias;not independent model-selection validation",
                  automatic_publication=False, files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def predict(base_bundle, calibration, records):
    root = WORKSPACE / calibration
    r = read_json(root / "report.json")
    if r.get("schema") != "minimol_bbb_calibration_v1":
        raise ValueError("calibration artifact required")
    if sha256_file(root / "protocol.json") != r["files"]["protocol.json"] or sha256_file(root / "calibration.json") != r["files"]["calibration.json"]:
        raise ValueError("calibration changed")
    c = read_json(root / "protocol.json")
    if c["code_sha256"] != sha256_file(__file__) or sha256_file(WORKSPACE / base_bundle / "report.json") != c["base_bundle_sha256"]:
        raise ValueError("base model/calibration runtime changed")
    result = native.predict(WORKSPACE / base_bundle, records)
    state = read_json(root / "calibration.json")
    for row in result:
        if row["probability"] is not None:
            row["probability"] = float(transform([row["probability"]], state)[0])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(fit(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
