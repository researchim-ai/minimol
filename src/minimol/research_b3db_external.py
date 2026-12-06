"""Outcome-free structural eligibility audit of reserved author B3DB external175."""

import argparse
import json
import re

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import build_families, key, structure
from minimol.research_b3db_source import verify
from minimol.tracking import sha256_file


def audit(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_b3db_external_audit_config_v1" or c["similarity_threshold"] != .8:
        raise ValueError("frozen outcome-free external audit required")
    data = WORKSPACE / c["data"]
    if sha256_file(data / "report.json") != c["data_report_sha256"]:
        raise ValueError("shared family contract changed")
    report = read_json(data / "report.json")
    raw, _ = verify(WORKSPACE / report["config"]["raw"])
    rows = []
    for role, name in [("classification", "B3DB_classification.tsv"), ("regression", "B3DB_regression.tsv"),
                       ("external", "B3DB_classification_external.tsv")]:
        frame = pd.read_csv(raw / "B3DB" / name, sep="\t", usecols=["SMILES", "CID", "reference"], keep_default_na=False)
        for i, row in enumerate(frame.to_dict("records")):
            info = structure(row["SMILES"])
            if info is not None and info[3] <= 256:
                rows.append(dict(row, source=role, source_row=i, structure=info))
    families = build_families(rows)
    references, context_references = set(), set()
    for role in ["train", "validation", "holdout"]:
        path = data / f"{role}_inputs.npz"
        if sha256_file(path) != report["files"][path.name]:
            raise ValueError("consumed input structures changed")
        with np.load(path, allow_pickle=False) as arrays:
            references.update(arrays["smiles"].tolist())
    old_dir = WORKSPACE / "data/raw/tdc_admet/admet_group/bbb_martins"
    for name in ["train_val.csv", "test.csv"]:
        path = old_dir / name
        if sha256_file(path) != report["previous_bbb_pins"][name]:
            raise ValueError("old benchmark structural binding changed")
        for s in pd.read_csv(path, usecols=["Drug"], keep_default_na=False).Drug:
            info = structure(s)
            if info:
                references.add(info[0])
    info = [structure(s) for s in sorted(references)]
    exact = {r[0] for r in info}
    scaffolds = {r[1] for r in info if r[1]}
    connectivity = {r[2] for r in info}
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fps = [generator.GetFingerprint(Chem.MolFromSmiles(r[0])) for r in info]
    external_families = {families.root(r["structure"][0]) for r in rows if r["source"] == "external"}
    eligible_by_family = {f: True for f in external_families}
    similarity = {}
    seen = set()
    for row in rows:
        s, scaffold, conn, _ = row["structure"]
        family = families.root(s)
        if family not in external_families:
            context_references.update(re.findall(r"R\d+", row["reference"]))
            continue
        if s in seen:
            continue
        seen.add(s)
        fresh = s not in exact and conn not in connectivity and (not scaffold or scaffold not in scaffolds)
        maximum = max(DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(Chem.MolFromSmiles(s)), fps)) if fresh else 1.
        similarity[s] = maximum
        eligible_by_family[family] &= fresh and maximum < .8
    candidates = []
    shared = set()
    for row in rows:
        if row["source"] != "external":
            continue
        s = row["structure"][0]
        family = families.root(s)
        shared.update(set(re.findall(r"R\d+", row["reference"])) & context_references)
        candidates.append(dict(source_row=row["source_row"], entity_id=key(s), family_id=key(family),
                               eligible_structure_only=bool(eligible_by_family[family]), maximum_reference_similarity=similarity[s]))
    out = cache_destination(out, "artifacts")
    result = dict(schema="minimol_b3db_external_audit_v1", external_rows=len(candidates),
                  structurally_eligible_rows=sum(r["eligible_structure_only"] for r in candidates),
                  structurally_eligible_families=sum(eligible_by_family.values()), candidates=candidates,
                  reference_structures=len(references), shared_source_references=sorted(shared),
                  external_labels_read=False, other_labels_read=False, class_balance_known=False,
                  eligibility="entire external family exact/connectivity/scaffold unseen and Morgan<0.8 vs oldBBB and consumed B3DB TRAIN/VAL/holdout",
                  status="STRUCTURAL_AUDIT_ONLY_NOT_FROZEN_INDEPENDENT_STUDY", source_study_disjoint=False,
                  automatic_training=False, automatic_publication=False, code_sha256=sha256_file(__file__), config=c)
    write_json(out, result)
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
