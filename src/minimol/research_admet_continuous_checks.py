"""Versioned correlation-metadata repair; preserve original numerical fits and code."""

import argparse
import json
import shutil

import numpy as np
from scipy.stats import spearmanr

from minimol import research_admet_continuous as reg
from minimol.hub.core import cache_destination, write_json
from minimol.tracking import sha256_file


def metrics(y, prediction):
    y, prediction = np.asarray(y, np.float64), np.asarray(prediction, np.float64)
    if y.ndim != 1 or len(y) < 2 or y.shape != prediction.shape or not np.isfinite([y, prediction]).all():
        raise ValueError("aligned finite regression predictions required")
    correlation = None
    if np.ptp(y) > 0 and np.ptp(prediction) > 0:
        value = float(spearmanr(y, prediction).statistic)
        correlation = value if np.isfinite(value) else None
    return dict(mae=float(np.abs(y - prediction).mean()),
                rmse=float(np.sqrt(np.square(y - prediction).mean())), spearman=correlation)


def recover(source, protocol, out, *, owned=False):
    source = reg.artifact(source)
    config, parts = reg.development(protocol)
    (_, y, _), (vx, vy, _) = parts
    state = reg.state_from_train(parts[0][0], y)
    for name in ["controls.npz", "validation_prediction.npz"]:
        if not (source / name).is_file():
            raise ValueError("completed numeric controls and validation arrays required")
    predictions = reg.control_predict(source / "controls.npz", vx, state)
    with np.load(source / "validation_prediction.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(predictions) or any(not np.array_equal(saved[k], v) for k, v in predictions.items()):
            raise ValueError("recovery must exactly reproduce saved pre-failure predictions")
    with np.load(source / "controls.npz", allow_pickle=False) as data:
        nodes = len(data["forest_left"])
    out = reg.artifact(out) if owned else cache_destination(out, "artifacts")
    if (out / "report.json").exists():
        raise ValueError("preserve existing recovery report")
    out.mkdir(parents=True, exist_ok=owned)
    for name in ["controls.npz", "validation_prediction.npz"]:
        shutil.copyfile(source / name, out / name)
    result = dict(schema="minimol_admet_continuous_controls_v1", protocol=config, state=state,
                  endpoint=config["endpoint"], ridge_coefficients=2057, extra_trees=128,
                  forest_nodes=nodes, test_read=False,
                  validation={name: metrics(vy, p) for name, p in predictions.items()},
                  files={n: sha256_file(out / n) for n in ["controls.npz", "validation_prediction.npz"]},
                  numerical_weights_changed=False, model_refitted=False,
                  correction="Undefined constant Spearman represented as null;MAE/RMSE/predictions unchanged",
                  correction_code_sha256=sha256_file(__file__), source=str(source),
                  source_files={n: sha256_file(source / n) for n in ["controls.npz", "validation_prediction.npz"]},
                  rights="LOCAL_USE", **reg.code_pins())
    write_json(out / "report.json", result)
    return result


def controls(protocol, out):
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    source = out / "original_fit"
    try:
        reg.controls(protocol, source)
    except ValueError as error:
        if "Out of range float values are not JSON compliant" not in str(error):
            raise
    return recover(source, protocol, out, owned=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("controls")
    fit.add_argument("protocol")
    fit.add_argument("--out", required=True)
    repair = commands.add_parser("recover")
    repair.add_argument("run")
    repair.add_argument("--protocol", required=True)
    repair.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = controls(args.protocol, args.out) if args.command == "controls" else recover(args.run, args.protocol, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
