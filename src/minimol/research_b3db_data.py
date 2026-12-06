"""Shared B3DB classification/logBB families with structurally fresh heldout roles."""

import argparse
import hashlib
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator

from minimol import research_b3db_source as source
from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_admet_canonical import identity
from minimol.tracking import sha256_file


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Families:
    def __init__(self):
        self.parent = {}

    def root(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.root(self.parent[x])
        return self.parent[x]

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def structure(smiles):
    canonical, scaffold = identity(smiles)
    if canonical is None:
        return None
    mol = Chem.MolFromSmiles(canonical)
    return canonical, scaffold, Chem.MolToSmiles(mol, isomericSmiles=False), mol.GetNumAtoms()


def cid_tokens(value):
    return {f"cid:{int(float(v))}" for v in re.findall(r"\d+(?:\.0)?", str(value)) if float(v) > 0}


def build_families(rows):
    families, owners = Families(), {}
    for row in rows:
        canonical, scaffold, connectivity, _ = row["structure"]
        families.root(canonical)
        aliases = {"connectivity:" + connectivity} | cid_tokens(row.get("CID", ""))
        if scaffold:
            aliases.add("scaffold:" + scaffold)
        for alias in aliases:
            if alias in owners:
                families.join(canonical, owners[alias])
            owners[alias] = canonical
    return families


def role_for(family, external, fresh, seed):
    if external:
        return "external_reserved"
    bucket = int(key(f"b3db-shared-v1:{seed}:{family}")[:16], 16) % 100
    if bucket < 20 and fresh:
        return "holdout"
    if 20 <= bucket < 35:
        return "validation"
    return "train"


def prepare(config_path, out):
    config = read_json(config_path)
    if config.get("schema") != "minimol_b3db_data_config_v1" or config["seed"] != 11:
        raise ValueError("frozen B3DB shared split config required")
    if config["old_neighbor_threshold"] != .8 or config["max_atoms"] != 256:
        raise ValueError("predeclared novelty/representation bounds required")
    raw, descriptor = source.verify(WORKSPACE / config["raw"])
    if sha256_file(raw / "source.json") != config["source_sha256"]:
        raise ValueError("author source changed")
    out = cache_destination(out, "artifacts")
    filenames = dict(classification="B3DB/B3DB_classification.tsv",
                     regression="B3DB/B3DB_regression.tsv",
                     external="B3DB/B3DB_classification_external.tsv")
    rows, excluded, source_pins = [], [], {}
    for name, file in filenames.items():
        path = raw / file
        source_pins[name] = sha256_file(path)
        frame = pd.read_csv(path, sep="\t", usecols=["SMILES", "CID", "reference", "group"], keep_default_na=False)
        for index, row in enumerate(frame.to_dict("records")):
            info = structure(row["SMILES"])
            if info is None or info[3] > config["max_atoms"]:
                excluded.append(dict(source=name, source_row=index, reason="invalid" if info is None else "over_atom_bound"))
            else:
                rows.append(dict(row, source=name, source_row=index, structure=info))
    families = build_families(rows)
    members, external = defaultdict(set), set()
    for row in rows:
        canonical = row["structure"][0]
        family = families.root(canonical)
        members[family].add(canonical)
        if row["source"] == "external":
            external.add(family)
    old_dir = WORKSPACE / "data/raw/tdc_admet/admet_group/bbb_martins"
    old_keys, old_scaffolds, old_connectivity, old_pins = set(), set(), set(), {}
    for filename in ["train_val.csv", "test.csv"]:
        old_pins[filename] = sha256_file(old_dir / filename)
        for smiles in pd.read_csv(old_dir / filename, usecols=["Drug"], keep_default_na=False).Drug:
            canonical, scaffold = identity(smiles)
            if canonical:
                old_keys.add(canonical)
                old_connectivity.add(Chem.MolToSmiles(Chem.MolFromSmiles(canonical), isomericSmiles=False))
            if scaffold:
                old_scaffolds.add(scaffold)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    old_fp = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in sorted(old_keys)]
    records, novelty = {}, {}
    for row in rows:
        canonical, scaffold, connectivity, atoms = row["structure"]
        if canonical in records:
            continue
        family = families.root(canonical)
        similar = 1.
        structurally_new = (canonical not in old_keys and connectivity not in old_connectivity and
                            (not scaffold or scaffold not in old_scaffolds))
        if structurally_new:
            similar = max(DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(Chem.MolFromSmiles(canonical)), old_fp))
        novelty[canonical] = structurally_new and similar < config["old_neighbor_threshold"]
        records[canonical] = dict(entity_id=key(canonical), smiles=canonical, connectivity=connectivity,
                                  family_id=key(family), scaffold=scaffold or "", atoms=atoms,
                                  maximum_old_similarity=similar, references=set(), confidence_groups=set())
    # All family roles are assigned using structures/identifiers, before outcome decoding.
    roles = {family: role_for(family, family in external, all(novelty[c] for c in compounds), config["seed"])
             for family, compounds in members.items()}
    for canonical, record in records.items():
        record["role"] = roles[families.root(canonical)]
    labels = defaultdict(lambda: [None, None])
    for task, column in [("classification", "BBB+/BBB-"), ("regression", "logBB")]:
        frame = pd.read_csv(raw / filenames[task], sep="\t", usecols=[column], keep_default_na=False)
        for row in rows:
            if row["source"] != task:
                continue
            canonical = row["structure"][0]
            value = frame.iloc[row["source_row"]][column]
            value = {"BBB+": 1., "BBB-": 0.}.get(value) if task == "classification" else float(value)
            if value is None or not np.isfinite(value):
                raise ValueError("unsupported source label;new explicit data policy required")
            index = 0 if task == "classification" else 1
            previous = labels[canonical][index]
            if previous is not None and previous != value:
                raise ValueError("discordant same-identity labels need explicit review")
            labels[canonical][index] = value
    for row in rows:
        record = records[row["structure"][0]]
        record["references"].update(re.findall(r"R\d+", row["reference"]))
        record["confidence_groups"].add(row["group"])
    out.mkdir(parents=True)
    stats, refs_by_role = {}, {}
    public = []
    for role in ["train", "validation", "holdout", "external_reserved"]:
        chosen = [records[c] for c in sorted(records) if records[c]["role"] == role and c in labels]
        target = np.full((len(chosen), 2), np.nan, np.float64)
        smiles, ids, group_ids = [], [], []
        for i, record in enumerate(chosen):
            canonical = record["smiles"]
            target[i] = [np.nan if v is None else v for v in labels[canonical]]
            smiles.append(canonical)
            ids.append(record["entity_id"])
            group_ids.append(record["family_id"])
        np.savez(out / f"{role}_inputs.npz", smiles=np.array(smiles), entity_id=np.array(ids), family_id=np.array(group_ids))
        np.savez(out / f"{role}_labels.npz", y=target, entity_id=np.array(ids))
        classification = target[np.isfinite(target[:, 0]), 0]
        refs_by_role[role] = set().union(*(r["references"] for r in chosen)) if chosen else set()
        stats[role] = dict(entities=len(chosen), families=len(set(group_ids)),
                           classification=len(classification), positives=int(classification.sum()),
                           negatives=int(len(classification) - classification.sum()),
                           regression=int(np.isfinite(target[:, 1]).sum()))
        for record in chosen:
            public.append(dict(record, references=sorted(record["references"]), confidence_groups=sorted(record["confidence_groups"])))
    write_json(out / "entities.json", public)
    if any(stats[role]["classification"] < minimum for role, minimum in [("train", 500), ("validation", 100), ("holdout", 100)]):
        status = "QC_INSUFFICIENT_COHORT_NO_FITTING"
    elif any(min(stats[role]["positives"], stats[role]["negatives"]) < 20 for role in ["train", "validation", "holdout"]):
        status = "QC_INSUFFICIENT_CLASSES_NO_FITTING"
    else:
        status = "READY_SHARED_FAMILY_CHEMISTRY_HOLDOUT_NOT_STUDY_INDEPENDENT"
    report = dict(schema="minimol_b3db_shared_data_v1", config=config, status=status, splits=stats,
                  source_revision=descriptor["config"]["revision"], source_file_pins=source_pins,
                  previous_bbb_pins=old_pins, families=len(members), maximum_family_entities=max(map(len, members.values())),
                  excluded_rows=excluded, external_labels_decoded=False, role_assignment_before_outcome_decode=True,
                  confidence_group_used_as_split=False, source_study_disjoint=False,
                  reference_overlap_train_holdout=sorted(refs_by_role["train"] & refs_by_role["holdout"]),
                  holdout_eligibility="Every family member exact/connectivity/scaffold unseen in previousBBB and Morgan2048 Tanimoto<0.8;external families reserved",
                  builder_inspected_labels_for_qc=True, outcome_metrics_scored=False,
                  files={p.name: sha256_file(p) for p in out.iterdir()}, code_sha256=sha256_file(__file__),
                  no_held_rights_weights_or_labels_used_for_training=True, automatic_publication=False)
    write_json(out / "report.json", report)
    return report


def load(run, roles=("train", "validation")):
    root = (WORKSPACE / run).resolve()
    if not root.is_relative_to((WORKSPACE / "artifacts").resolve()):
        raise ValueError("artifact dataset required")
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_b3db_shared_data_v1" or not report["status"].startswith("READY_"):
        raise ValueError("ready shared B3DB dataset required")
    result = {}
    for role in roles:
        if role not in {"train", "validation", "holdout", "external_reserved"}:
            raise ValueError("known role required")
        values = []
        for suffix in ["inputs", "labels"]:
            name = f"{role}_{suffix}.npz"
            if sha256_file(root / name) != report["files"][name]:
                raise ValueError("dataset part changed")
            with np.load(root / name, allow_pickle=False) as arrays:
                values.append({k: arrays[k] for k in arrays.files})
        if not np.array_equal(values[0]["entity_id"], values[1]["entity_id"]):
            raise ValueError("label alignment changed")
        result[role] = values[0] | values[1]
    return report, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    with rdBase.BlockLogs():
        result = prepare(args.config, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
