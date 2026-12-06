"""Structure-only BigSolDB/AqSolDB overlap; endpoints are explicitly different."""

import argparse
import json

import pandas as pd
from rdkit import rdBase

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import structure
from minimol.tracking import sha256_file


def audit(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_bigsol_overlap_config_v1":
        raise ValueError("pinned structural overlap config required")
    data, reference = WORKSPACE / c["data"], WORKSPACE / c["aqsoldb"]
    for path, digest in [(data / "report.json", c["data_report_sha256"]),
                         (reference / "report.json", c["aqsoldb_report_sha256"])]:
        if sha256_file(path) != digest:
            raise ValueError("data binding changed")
    report, original = read_json(data / "report.json"), read_json(reference / "report.json")
    keys = set()
    for name in ["train.csv", "validation.csv", "test_inputs.csv"]:
        path = reference / name
        if sha256_file(path) != original["files"][name]:
            raise ValueError("AqSolDB structural reference changed")
        for s in pd.read_csv(path, usecols=["Drug"], keep_default_na=False).Drug:
            info = structure(s)
            if info:
                keys.add(info[0])
    structures = [structure(s) for s in keys]
    connections = {s[2] for s in structures}
    scaffolds = {s[1] for s in structures if s[1]}
    stats = {}
    for role in ["train", "validation", "holdout"]:
        path = data / f"{role}_inputs.parquet"
        if sha256_file(path) != report["files"][path.name]:
            raise ValueError("context structures changed")
        frame = pd.read_parquet(path, columns=["solute_smiles", "solvent_smiles", "temperature_K", "publication_id"])
        solutes = [structure(s) for s in sorted(set(frame.solute_smiles))]
        stats[role] = dict(unique_solutes=len(solutes), exact_overlap=sum(s[0] in keys for s in solutes),
                          connectivity_overlap=sum(s[2] in connections for s in solutes),
                          nonempty_scaffold_overlap=sum(bool(s[1]) and s[1] in scaffolds for s in solutes),
                          aqueous_near298K_rows=int(((frame.solvent_smiles == 'O') & ((frame.temperature_K-298.15).abs() <= .05)).sum()))
    result = dict(schema="minimol_bigsol_overlap_v1", stats=stats, aqsoldb_unique_structures=len(keys),
                  labels_decoded=False, model_metrics_scored=False, source_study_disjoint_established=False,
                  not_valid_for_direct_aqsoldb_score_comparison=True,
                  reason="context target is reported mole fraction;AqSolDB uses mol/L,conditions/phase differ",
                  automatic_publication=False, config=c, code_sha256=sha256_file(__file__))
    write_json(cache_destination(out, "artifacts"), result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with rdBase.BlockLogs():
        print(json.dumps(audit(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
