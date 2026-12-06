"""Inference-only single and fixed-ensemble compact AqSolDB regression bundles."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from rdkit import rdBase

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import structure
from minimol.research_solv import Solv, normalize, prediction, representation
from minimol.tracking import sha256_file


def export(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_solv_export_config_v1" or config["mode"] not in {"single", "ensemble"}:
        raise ValueError("pinned Solv export config required")
    roots, reports = {}, {}
    for role in ["screen", "confirmation"]:
        root = (WORKSPACE / config[role]).resolve()
        if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
            raise ValueError("local trained artifacts required")
        if sha256_file(root / "report.json") != config[role + "_report_sha256"]:
            raise ValueError("source report changed")
        roots[role], reports[role] = root, read_json(root / "report.json")
    screen, confirmation = reports["screen"], reports["confirmation"]
    if screen["schema"] != "minimol_solv_screen_v1" or confirmation["schema"] != "minimol_solv_confirmation_v1":
        raise ValueError("screen and confirmation required")
    if screen["status"] != "DEVELOPMENT_COMPLETE" or confirmation["status"] != "DEVELOPMENT_COMPLETE":
        raise ValueError("complete screen and third seed required")
    if confirmation["screen"]["report_sha256"] != config["screen_report_sha256"]:
        raise ValueError("confirmation does not match screen")
    protocol = read_json(roots["screen"] / "protocol.json")
    for role in roots:
        path = roots[role] / "protocol.json"
        if sha256_file(path) != reports[role]["files"][path.name] or read_json(path) != protocol:
            raise ValueError("protocol changed or mismatched")
    for path, digest in protocol["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("numerical runtime changed")
    selected = screen["selected"]
    members = []
    seeds = [11] if config["mode"] == "single" else [11, 29, 47]
    for seed in seeds:
        role = "confirmation" if seed == 47 else "screen"
        row = next(r for r in reports[role]["results"] if r["family"] == selected["family"]
                   and r["size"] == selected["size"] and r["seed"] == seed)
        path = roots[role] / (row["name"] + ".pt")
        if row["status"] != "FIT_COMPLETE" or sha256_file(path) != reports[role]["files"][path.name]:
            raise ValueError("eligible pinned weights required")
        members.append((path, row))
    normalization = roots["screen"] / "normalization.json"
    if sha256_file(normalization) != screen["files"][normalization.name]:
        raise ValueError("TRAIN normalization changed")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    payload = []
    for path, row in members:
        name = f"seed{row['seed']}.pt"
        shutil.copyfile(path, out / name)
        payload.append(dict(file=name, seed=row["seed"], parameters=row["parameters"]))
    shutil.copyfile(normalization, out / "normalization.json")
    extra_pins = {name: sha256_file(WORKSPACE / name) for name in
                  ["src/minimol/research_b3db_data.py", "src/minimol/research_admet_canonical.py"]}
    result = dict(schema="minimol_solv_bundle_v1", family=selected["family"], size=selected["size"],
                  members=payload, parameters=sum(p["parameters"] for p in payload),
                  code_pins=protocol["code_pins"] | extra_pins, inference_code_sha256=sha256_file(__file__),
                  endpoint="solubility_aqsoldb", units="log10(mol/L)", max_atoms=256,
                  aggregation="equal_value_mean", invalid_policy="fixed TRAIN median;flagged;no row dropped",
                  state_file="normalization.json", status="LOCAL_RESEARCH_CANDIDATE_NOT_RELEASE",
                  screen_report_sha256=config["screen_report_sha256"],
                  confirmation_report_sha256=config["confirmation_report_sha256"],
                  source_rights="Author AqSolDB CC0;TDC CC-BY4.0;cite both and preprocessing;release review separate",
                  scope="mixed-source AqSolDB aqueous logS;not fixed pH/temperature or general experimental guarantee",
                  runtime="installed pinned Minimol,PyTorch,RDKit,NumPy,pandas,scikit-learn,SciPy;not vendored",
                  archived_test_already_consumed=True, automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", result)
    return result


def load(bundle):
    root = Path(bundle).resolve()
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_solv_bundle_v1" or report["aggregation"] != "equal_value_mean":
        raise ValueError("Solv bundle required")
    if report["inference_code_sha256"] != sha256_file(__file__):
        raise ValueError("inference code changed")
    for path, digest in report["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("numerical runtime changed")
    if [m["seed"] for m in report["members"]] not in [[11], [11, 29, 47]]:
        raise ValueError("fixed seed11 single or full three-seed ensemble required")
    expected = {f"seed{m['seed']}.pt" for m in report["members"]} | {"normalization.json"}
    if set(report["files"]) != expected:
        raise ValueError("inference-only payload required")
    for name, digest in report["files"].items():
        if (root / name).is_symlink() or sha256_file(root / name) != digest:
            raise ValueError("inference payload changed")
    state = read_json(root / "normalization.json")
    if (len(state["descriptor_mean"]) != 8 or len(state["descriptor_scale"]) != 8 or
            not np.isfinite(list(state["descriptor_mean"]) + list(state["descriptor_scale"]) +
                           [state["target_mean"], state["target_scale"], state["train_median"]]).all() or
            min(state["descriptor_scale"]) <= 0 or state["target_scale"] <= 0):
        raise ValueError("finite positive TRAIN normalization required")
    models = []
    for member in report["members"]:
        if member["file"] != f"seed{member['seed']}.pt":
            raise ValueError("local fixed weight filenames required")
        model = Solv(report["family"], report["size"]).eval()
        model.load_state_dict(torch.load(root / member["file"], map_location="cpu", weights_only=True))
        if sum(p.numel() for p in model.parameters()) != member["parameters"]:
            raise ValueError("parameter count changed")
        models.append(model)
    if sum(m["parameters"] for m in report["members"]) != report["parameters"]:
        raise ValueError("total parameter count changed")
    return report, models, state


def predict(bundle, records):
    if not records or len(records) > 4096 or any(set(r) != {"smiles"} for r in records):
        raise ValueError("1..4096 records with only smiles required")
    report, models, state = load(bundle)
    valid, smiles, result = [], [], []
    for i, record in enumerate(records):
        s = record["smiles"]
        with rdBase.BlockLogs():
            info = structure(s) if isinstance(s, str) and 1 <= len(s) <= 8192 else None
        reason = "invalid_structure" if info is None else "over_atom_bound" if info[3] > report["max_atoms"] else None
        result.append(dict(value=state["train_median"], units=report["units"], valid_structure=reason is None,
                           fallback="fixed_train_median" if reason else None, reason=reason))
        if reason is None:
            valid.append(i)
            smiles.append(info[0])
    if valid:
        x, graphs = representation(smiles, graphs=report["family"] == "stereo_dmpnn")
        x = normalize(x, state)
        values = np.mean([prediction(m, x, graphs, "cpu", state) for m in models], axis=0)
        for i, value in zip(valid, values, strict=True):
            result[i]["value"] = float(value)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("export")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    for name in ["verify", "predict"]:
        p = commands.add_parser(name)
        p.add_argument("bundle")
        if name == "predict":
            p.add_argument("--input", required=True)
            p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.command == "export":
        result = export(args.config, args.out)
    elif args.command == "predict":
        result = dict(schema="minimol_solv_predictions_v1", records=predict(args.bundle, read_json(args.input)))
        write_json(cache_destination(args.out, "artifacts"), result)
    else:
        report, _, _ = load(args.bundle)
        result = dict(status="VERIFIED", parameters=report["parameters"], records=predict(
            args.bundle, [dict(smiles="CCO"), dict(smiles="invalid")]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
