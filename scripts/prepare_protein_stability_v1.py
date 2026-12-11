"""Freeze reference groups before reading TRAIN/VAL labels; never request TEST targets."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.fluoro_data import reconstruct, selected_table
from minimol.fluoro_model import feature
from minimol.fluoro_projection import physical
from minimol.protein_stability import split_assays

CONFIG = Path("configs/research/protein_stability_v1.json")


def run():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError(f"frozen source/code changed: {path}")
    source = json.loads(Path(c["source_manifest"]).read_text())["sources"][0]
    paths = []
    for asset in source["assets"]:
        if sha(asset["path"]) != asset["sha256"]:
            raise ValueError("cached source changed")
        paths.append(asset["path"])
    metadata = list(csv.DictReader(open(c["reference"], encoding="utf-8")))
    assays = {r["DMS_id"]: r for r in metadata if "Tsuboyama_2023" in r["DMS_id"]}
    if len(assays) != c["expected_assays"]:
        raise ValueError("unexpected metadata cohort")
    for row in assays.values():
        if row["raw_DMS_phenotype_name"] != "ddG_ML_float" or row["raw_DMS_directionality"] != "1":
            raise ValueError("different phenotype/direction")
    split = split_assays(assays, c["edit_similarity_threshold"])
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    write(
        root / "split_lock.json",
        dict(
            **split,
            assays=assays,
            protocol_sha256=sha(CONFIG),
            test_labels_requested=False,
            family_disjoint_claim=False,
        ),
    )
    # All roles' INPUT columns are audited before any targets are explicitly requested.
    frame = selected_table(paths, assays, ["DMS_id", "mutant", "target_seq", "mutated_sequence"])
    if set(frame.DMS_id) != set(assays):
        raise ValueError("missing assays")
    exact = {}
    seen = set()
    rows = {r: [] for r in ["train", "validation", "test"]}
    features = {r: [] for r in ["train", "validation"]}
    for r in frame.itertuples():
        key = (r.DMS_id, r.mutant)
        role = split["roles"][r.DMS_id]
        if key in seen:
            raise ValueError("duplicate assay/mutation")
        seen.add(key)
        ref = assays[r.DMS_id]["target_seq"]
        seq, positions = reconstruct(ref, r.mutant)
        if ref != r.target_seq or seq != r.mutated_sequence:
            raise ValueError("input reconstruction mismatch")
        prior = exact.setdefault(seq, role)
        if prior != role:
            raise ValueError("exact full variant sequence crosses roles")
        rows[role].append(
            dict(
                assay=r.DMS_id,
                mutant=r.mutant,
                sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
                mutation_count=len(positions),
            )
        )
        if role != "test":
            features[role].append(feature(ref, seq))
    for assay, count in frame.DMS_id.value_counts().items():
        if count != int(assays[assay]["DMS_total_number_mutants"]):
            raise ValueError("publisher count mismatch")
    for role, records in rows.items():
        write(root / f"{role}_rows.json", records)
    # Split and row membership persist before this explicit numeric query.
    allowed = [key for key, role in split["roles"].items() if role != "test"]
    labels = selected_table(paths, allowed, ["DMS_id", "mutant", "DMS_score"])
    target = {(r.DMS_id, r.mutant): float(r.DMS_score) for r in labels.itertuples()}
    if len(target) != len(labels) or not np.isfinite(list(target.values())).all():
        raise ValueError("unique finite targets required")
    for role in ["train", "validation"]:
        x = physical(np.stack(features[role]))
        y = np.array([target[(r["assay"], r["mutant"])] for r in rows[role]], dtype=np.float32)
        np.save(root / f"{role}_features.npy", x)
        np.save(root / f"{role}_targets.npy", y)
        np.save(root / f"{role}_assays.npy", np.array([r["assay"] for r in rows[role]]))
    report = dict(
        schema="minimol_stability_prepared_v1",
        rows={r: len(v) for r, v in rows.items()},
        assays={r: sum(v == r for v in split["roles"].values()) for r in rows},
        components=len(split["components"]),
        test_targets_requested=False,
        arrow_byte_level_label_isolation=False,
        exact_variant_roles_disjoint=True,
        protocol_sha256=sha(CONFIG),
        split_sha256=sha(root / "split_lock.json"),
    )
    report["files"] = {p.name: sha(p) for p in root.iterdir() if p.is_file()}
    write(root / "prepared.json", report)
    print(json.dumps({k: report[k] for k in ["rows", "assays", "components"]}), flush=True)


if __name__ == "__main__":
    run()
