"""Dataset-free, relocatable B3DB screen-candidate inference bundles."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from rdkit import rdBase

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import structure
from minimol.research_b3db_screen import Model, representation
from minimol.research_b3db_screen import predict as numerical_predict
from minimol.tracking import sha256_file


def export(config_path, out):
    config = read_json(config_path)
    if set(config) != {"schema", "run", "report_sha256"} or config["schema"] != "minimol_b3db_export_v1":
        raise ValueError("pinned B3DB export config required")
    root = (WORKSPACE / config["run"]).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("local screen artifact required")
    if sha256_file(root / "report.json") != config["report_sha256"]:
        raise ValueError("screen report changed")
    screen, protocol = read_json(root / "report.json"), read_json(root / "protocol.json")
    if screen.get("schema") != "minimol_b3db_screen_v1" or screen["selected"] is None:
        raise ValueError("completed eligible screen selection required")
    for path, digest in protocol["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("screen runtime changed")
    selected = screen["selected"]
    member = next(r for r in screen["results"] if r["family"] == selected["family"]
                  and r["size"] == selected["size"] and r["seed"] == 11)
    if member["status"] != "SCREEN_COMPLETE":
        raise ValueError("seed11 candidate must be eligible;no best-seed selection")
    out = cache_destination(out, "artifacts")
    names = [member["name"] + ".pt", "train_normalization.npz"]
    for name in names + ["protocol.json"]:
        if sha256_file(root / name) != screen["files"][name]:
            raise ValueError("screen files changed")
    out.mkdir(parents=True)
    for original, name in zip(names, ["weights.pt", "normalization.npz"], strict=True):
        shutil.copyfile(root / original, out / name)
    report = dict(schema="minimol_b3db_bundle_v1", family=member["family"], size=member["size"],
                  seed=11, parameters=member["parameters"], selection="two-seed mean VAL AUROC;fixed seed11 single",
                  status="RESEARCH_SCREEN_CANDIDATE_NOT_CONFIRMED_RELEASE", holdout_scored_by_export=False,
                  quality_evidence="screen only in this manifest;any later assessment is a separate pinned report",
                  endpoint="B3DB BBB+ probability and logBB;not clinical permeability",
                  source_data_license="author B3DB CC0-1.0;see source-specific review",
                  source_report_sha256=config["report_sha256"], code_pins=protocol["code_pins"],
                  inference_code_sha256=sha256_file(__file__), max_atoms=256,
                  invalid_policy="return null predictions and reason;no row dropping",
                  runtime="installed minimol pinned code,PyTorch,RDKit,NumPy,scikit-learn;pinned runtime not vendored",
                  source_study_disjoint=False, superiority_claim=False, automatic_publication=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()})
    write_json(out / "report.json", report)
    return report


def load(bundle):
    root = Path(bundle).resolve()
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_b3db_bundle_v1":
        raise ValueError("B3DB bundle required")
    if report["inference_code_sha256"] != sha256_file(__file__):
        raise ValueError("inference code changed")
    for path, digest in report["code_pins"].items():
        if sha256_file(WORKSPACE / path) != digest:
            raise ValueError("numerical runtime changed")
    if set(report["files"]) != {"weights.pt", "normalization.npz"}:
        raise ValueError("inference-only payload required")
    for name, digest in report["files"].items():
        if (root / name).is_symlink() or sha256_file(root / name) != digest:
            raise ValueError("bundle payload changed")
    model = Model(report["family"], report["size"]).eval()
    model.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
    if sum(p.numel() for p in model.parameters()) != report["parameters"]:
        raise ValueError("parameter count changed")
    with np.load(root / "normalization.npz", allow_pickle=False) as arrays:
        state = {k: arrays[k] for k in arrays.files}
    if any(not np.isfinite(v).all() for v in state.values()) or (state["descriptor_scale"] <= 0).any():
        raise ValueError("invalid normalization")
    return report, model, state


def predict(bundle, records):
    if not records or len(records) > 4096 or any(set(r) != {"smiles"} for r in records):
        raise ValueError("1..4096 records with only smiles required")
    report, model, state = load(bundle)
    output, valid, smiles = [], [], []
    for i, record in enumerate(records):
        value = record["smiles"]
        with rdBase.BlockLogs():
            info = structure(value) if isinstance(value, str) and 1 <= len(value) <= 8192 else None
        reason = "invalid_structure" if info is None else "over_atom_bound" if info[3] > report["max_atoms"] else None
        output.append(dict(probability=None, logbb=None, valid_structure=reason is None, reason=reason))
        if reason is None:
            valid.append(i)
            smiles.append(info[0])
    if valid:
        x, graphs = representation(smiles, graphs=report["family"] == "stereo_dmpnn")
        x[:, 2048:] = np.clip((x[:, 2048:] - state["descriptor_mean"]) / state["descriptor_scale"], -10, 10)
        prediction = numerical_predict(model, x, graphs, "cpu", float(state["regression_mean"]),
                                       float(state["regression_scale"]))
        for i, values in zip(valid, prediction, strict=True):
            output[i].update(probability=float(values[0]), logbb=float(values[1]))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("export")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p = commands.add_parser("verify")
    p.add_argument("bundle")
    p = commands.add_parser("predict")
    p.add_argument("bundle")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.command == "export":
        result = export(args.config, args.out)
    elif args.command == "predict":
        result = dict(schema="minimol_b3db_predictions_v1", records=predict(args.bundle, read_json(args.input)))
        write_json(cache_destination(args.out, "artifacts"), result)
    else:
        report, _, _ = load(args.bundle)
        result = dict(status="VERIFIED", parameters=report["parameters"], predictions=predict(
            args.bundle, [dict(smiles="CCO"), dict(smiles="invalid")]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
