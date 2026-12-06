"""Versioned AqSolDB development contract: remove connectivity overlap, preserve archive."""

import argparse
import json

import pandas as pd
from rdkit import Chem, rdBase

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_rights import check
from minimol.tracking import sha256_file


def connectivity(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None and mol.GetNumAtoms() else None


def prepare(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_solv_data_config_v1" or config["endpoint"] != "solubility_aqsoldb":
        raise ValueError("AqSolDB data contract required")
    rights = check(dict(config=str(config_path)))
    root = WORKSPACE / config["source"]
    if sha256_file(root / "report.json") != config["source_report_sha256"]:
        raise ValueError("source data report changed")
    report = read_json(root / "report.json")
    parts = {}
    for role in ["train", "validation"]:
        path = root / f"{role}.csv"
        if sha256_file(path) != report["files"][path.name]:
            raise ValueError("source development changed")
        frame = pd.read_csv(path, keep_default_na=False)
        frame["connectivity"] = [connectivity(s) for s in frame.canonical]
        parts[role] = frame
    # Structure-only archived test audit; no outcomes opened here.
    path = root / "test_inputs.csv"
    if sha256_file(path) != report["files"][path.name]:
        raise ValueError("archive inputs changed")
    test = pd.read_csv(path, usecols=["Drug"], keep_default_na=False)
    test_keys = {connectivity(s) for s in test.Drug} - {None}
    excluded = []
    validation_keys = set(parts["validation"].connectivity)
    for role, frame in parts.items():
        overlap = frame.connectivity.isin(test_keys)
        if role == "train":
            overlap |= frame.connectivity.isin(validation_keys)
        for i in frame.index[overlap]:
            excluded.append(dict(role=role, source_index=int(i), reason="test_connectivity" if
                                 frame.loc[i, "connectivity"] in test_keys else "validation_connectivity"))
        parts[role] = frame.loc[~overlap].copy()
    for column in ["canonical", "connectivity", "group"]:
        if set(parts["train"][column]) & set(parts["validation"][column]):
            raise ValueError("development chemistry overlap after cleanup")
    if any(len(frame) < 500 or frame.connectivity.isna().any() for frame in parts.values()):
        raise ValueError("insufficient valid development data")
    max_atoms = max(Chem.MolFromSmiles(s).GetNumAtoms() for f in parts.values() for s in f.canonical)
    if max_atoms > 256:
        raise ValueError("explicit new graph-size policy needed")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    for role, frame in parts.items():
        frame.to_csv(out / f"{role}.csv", index=False)
    result = dict(schema="minimol_solv_data_v1", endpoint="solubility_aqsoldb", source=config["source"],
                  source_report_sha256=config["source_report_sha256"], config=config,
                  counts={role: len(f) for role, f in parts.items()}, exclusions=excluded, maximum_atoms=max_atoms,
                  remaining_development_connectivity_overlap=0,
                  remaining_development_test_connectivity_overlap=0,
                  units="log10(mol/L)", unit_source="https://doi.org/10.1038/s41597-019-0151-1",
                  archived_test_rows=report["source_test_rows"], archived_test_already_consumed=True,
                  test_inputs_read=True, test_labels_read=False, rights_preflight=rights,
                  code_sha256=sha256_file(__file__), files={p.name: sha256_file(p) for p in out.iterdir()},
                  original_test_pins={k: report["files"][k] for k in ["test_inputs.csv", "test_reference.csv"]},
                  automatic_publication=False)
    write_json(out / "report.json", result)
    return result


def load(run):
    root = (WORKSPACE / run).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("local data contract required")
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_solv_data_v1":
        raise ValueError("Solv data contract required")
    result = {}
    for role in ["train", "validation"]:
        path = root / f"{role}.csv"
        if sha256_file(path) != report["files"][path.name]:
            raise ValueError("development data changed")
        result[role] = pd.read_csv(path, keep_default_na=False)
    return report, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with rdBase.BlockLogs():
        print(json.dumps(prepare(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
