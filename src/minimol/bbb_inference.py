"""Relocatable BBB weights: no source datasets or development arrays at serving."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from minimol import research_bbb as bbb
from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def export(config, out):
    config = read_json(config)
    if set(config) != {"schema", "run", "report_sha256"} or config["schema"] != "minimol_bbb_export_config_v1":
        raise ValueError("pinned BBB export config required")
    root = bbb.artifact(config["run"])
    if sha256_file(root / "report.json") != config["report_sha256"]:
        raise ValueError("source report changed")
    source = read_json(root / "report.json")
    if source["schema"] == "minimol_bbb_model_v1":
        sources = [dict(run=str(root), report_sha256=config["report_sha256"])]
    elif source["schema"] == "minimol_bbb_ensemble_v1":
        sources = source["members"]
    else:
        raise ValueError("BBB single or frozen ensemble required")
    verified = []
    for member in sources:
        folder = bbb.artifact(member["run"])
        if sha256_file(folder / "report.json") != member["report_sha256"]:
            raise ValueError("source member report changed")
        _, report, _ = bbb.load(folder)
        verified.append((folder, report))
    if [report["seed"] for _, report in verified] not in [[11], bbb.SEEDS]:
        raise ValueError("export fixed seed11 single or all three seeds")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    members = []
    for folder, report in verified:
        name = f"seed{report['seed']}.pt"
        shutil.copyfile(folder / "weights.pt", out / name)
        members.append(dict(file=name, sha256=sha256_file(out / name), seed=report["seed"],
                            parameters=report["parameters"]))
    result = dict(schema="minimol_bbb_bundle_v1", members=members,
                  parameters=sum(m["parameters"] for m in members),
                  train_prior=source["train_prior"], aggregation="equal_probability_mean",
                  endpoint="bbb_martins", fingerprint="Morgan2048_radius2_includeChirality",
                  invalid_smiles="fixed_train_prior", code_sha256=sha256_file(__file__),
                  network_code_sha256=sha256_file(bbb.__file__),
                  source_report_sha256=config["report_sha256"],
                  rights="LOCAL_USE inherited; export grants no publication permission",
                  claims="Archived BBB task only; not calibrated clinical permeability or broad ADMET")
    write_json(out / "report.json", result)
    return result


def load(bundle):
    root = Path(bundle).resolve()
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_bbb_bundle_v1" or report.get("aggregation") != "equal_probability_mean":
        raise ValueError("BBB inference bundle required")
    if (report["code_sha256"] != sha256_file(__file__) or
            report["network_code_sha256"] != sha256_file(bbb.__file__)):
        raise ValueError("frozen bundle runtime changed")
    seeds = [m["seed"] for m in report["members"]]
    if seeds not in [[11], bbb.SEEDS] or not 0 <= report["train_prior"] <= 1:
        raise ValueError("fixed seed11 single or full three-seed ensemble required")
    models = []
    for member in report["members"]:
        file = root / member["file"]
        if Path(member["file"]).name != member["file"] or file.is_symlink():
            raise ValueError("local bundle weight filename required")
        if sha256_file(file) != member["sha256"]:
            raise ValueError("bundle weight changed")
        model = bbb.BBB().eval()
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        models.append(model)
    return report, models


def predict(bundle, records):
    report, models = load(bundle)
    if not records or len(records) > 4096 or any(set(row) != {"smiles"} for row in records):
        raise ValueError("1..4096 records with only smiles required")
    x, valid = bbb.features([r["smiles"] for r in records])
    with torch.no_grad():
        values = [model(torch.from_numpy(x)).sigmoid().numpy().astype(np.float64) for model in models]
    probability = np.mean(values, axis=0)
    probability[~valid] = report["train_prior"]
    return [dict(probability=float(p), valid_structure=bool(v),
                 fallback=None if v else "fixed_train_prior", endpoint="bbb_martins")
            for p, v in zip(probability, valid, strict=True)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("export")
    build.add_argument("config")
    build.add_argument("--out", required=True)
    check = commands.add_parser("verify")
    check.add_argument("bundle")
    args = parser.parse_args(argv)
    if args.command == "export":
        result = export(args.config, args.out)
    else:
        report, _ = load(args.bundle)
        result = dict(status="PASS", parameters=report["parameters"], members=len(report["members"]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
