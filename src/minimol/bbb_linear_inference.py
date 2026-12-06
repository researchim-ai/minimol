"""Portable fixed logistic BBB control, with coefficients only and no reference labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from minimol import research_bbb as bbb
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def export(config, out):
    config = read_json(config)
    if set(config) != {"schema", "run", "report_sha256"} or config["schema"] != "minimol_bbb_linear_export_v1":
        raise ValueError("pinned logistic control export required")
    root = bbb.artifact(config["run"])
    if sha256_file(root / "report.json") != config["report_sha256"]:
        raise ValueError("control report changed")
    _, source, _ = bbb.load(root)
    if source["schema"] != "minimol_bbb_controls_v1":
        raise ValueError("trained logistic control required")
    with np.load(root / "controls.npz", allow_pickle=False) as data:
        coefficient, intercept = data["coefficient"], data["intercept"]
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    np.savez(out / "linear.npz", coefficient=coefficient, intercept=intercept)
    result = dict(schema="minimol_bbb_linear_bundle_v1", parameters=2049,
                  kind="logistic_control_not_neural_architecture", train_prior=source["train_prior"],
                  weights_sha256=sha256_file(out / "linear.npz"),
                  code_sha256=sha256_file(__file__), feature_code_sha256=sha256_file(bbb.__file__),
                  source_report_sha256=config["report_sha256"], endpoint="bbb_martins",
                  rights="LOCAL_USE; no publication permission", invalid_smiles="fixed_train_prior",
                  reference_molecules_or_labels_included=False)
    write_json(out / "report.json", result)
    return result


def predict(bundle, records):
    root = Path(bundle).resolve()
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_bbb_linear_bundle_v1":
        raise ValueError("BBB linear bundle required")
    if (report["code_sha256"] != sha256_file(__file__) or
            report["feature_code_sha256"] != sha256_file(bbb.__file__) or
            (root / "linear.npz").is_symlink() or
            sha256_file(root / "linear.npz") != report["weights_sha256"]):
        raise ValueError("frozen logistic runtime or weights changed")
    if not records or len(records) > 4096 or any(set(row) != {"smiles"} for row in records):
        raise ValueError("1..4096 records with only smiles required")
    x, valid = bbb.features([r["smiles"] for r in records])
    with np.load(root / "linear.npz", allow_pickle=False) as data:
        if set(data.files) != {"coefficient", "intercept"}:
            raise ValueError("only coefficients permitted in logistic bundle")
        coefficient, intercept = data["coefficient"], data["intercept"]
    if (coefficient.shape != (1, 2048) or intercept.shape != (1,) or
            not np.isfinite(coefficient).all() or not np.isfinite(intercept).all()):
        raise ValueError("finite logistic coefficient shapes required")
    probability = expit((x @ coefficient.T + intercept).ravel())
    probability[~valid] = report["train_prior"]
    return [dict(probability=float(p), valid_structure=bool(v),
                 fallback=None if v else "fixed_train_prior", endpoint="bbb_martins")
            for p, v in zip(probability, valid, strict=True)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
