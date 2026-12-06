"""Task-specific normalization and auditable splits without rewriting source tables."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from minimol.hub.core import (
    WORKSPACE,
    cache_destination,
    digest,
    environment,
    load_lock,
    preprocessing_pin,
    read_json,
    write_json,
)
from minimol.tracking import sha256_file


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def molecule(smiles):
    from minimol.data.standardize import standardize_smiles

    value = standardize_smiles(smiles)
    if not value["valid"] or value["mixture"] or value["metallocomplex"] or value["unsupported_element"] or value["too_large"]:
        raise ValueError("unsupported molecular structure")
    canonical = value["smiles_canonical"]
    group = value["scaffold"] or canonical
    return canonical, "mol:"+hash_text(canonical), "scaffold:"+hash_text(group)


def scaffold_split(group, seed):
    bucket = int(hash_text(f"{seed}:{group}")[:12], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def normalize(source, payload, seed=11):
    """Returns observations and rejection counts, preserving raw target semantics."""
    rejects = Counter()
    records = []
    snapshot = None
    if source.adapter == "chembl":
        snapshot = json.loads(Path(payload).read_text())
        if snapshot["release"] != source.version or snapshot["source_id"] != source.id:
            raise ValueError("binding snapshot source/version mismatch")
        raw = snapshot["activities"]
    else:
        # Raw ingestion may inspect final identities/outcomes to preserve splits.
        # Training below opens only train/validation records, never test labels.
        raw = pq.read_table(payload).to_pylist()
    for row in raw:
        try:
            if source.adapter == "satmut":
                ref, alt = row["reference_sequence"].upper(), row["alternative_sequence"].upper()
                pos = int(row["position_zero_based"])
                if (not ref or set(ref+alt)-set("ACGTN") or len(ref) != len(alt)
                        or not 0 <= pos < len(ref) or ref[pos] != row["ref"]
                        or ref[:pos]+row["alt"]+ref[pos+1:] != alt or row["ref"] == row["alt"]):
                    raise ValueError("reference/alternative mismatch")
                if row["label_kind"] != "experimental_linear_model_log2_variant_coefficient":
                    raise ValueError("unexpected variant label semantics")
                rc = alt.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]
                r = dict(record_id=str(row["variant_id"]), entity_id="dna:"+hash_text(min(alt, rc)),
                         sequence=alt, reference_sequence=ref, smiles=None, target_id=None,
                         group_id="family:"+str(row["family"]), split=row["split"],
                         assay_id=f"{row['cell']}|{row['condition']}", endpoint="variant_effect",
                         value=float(row["delta"]), units="fitted_log2_variant_coefficient",
                         mutation_position=pos, mutation_ref=row["ref"], mutation_alt=row["alt"],
                         label_kind="experimental_fit")
            elif source.adapter == "tdc":
                if row["relation"] != "=":
                    rejects["censored_measurement"] += 1
                    continue
                if row["data_revision"] != source.version or row["endpoint"] != source.endpoint:
                    raise ValueError("table revision/endpoint mismatch")
                smiles, identity, group = molecule(row["smiles_canonical"])
                r = dict(record_id=str(row["sample_id"]), entity_id=identity, smiles=smiles,
                         sequence=None, reference_sequence=None, target_id=None, group_id=group,
                         split=row["split"], assay_id=row["assay_id"], endpoint=row["endpoint"],
                         value=float(row["measurement"]), units=row["units"], label_kind="experimental_measurement")
            elif source.adapter == "chembl":
                if (row["assay_chembl_id"] != source.assay_id or row["target_chembl_id"] != source.target_id
                        or row["standard_type"] != source.endpoint or row["standard_units"] != "nM"
                        or row["standard_relation"] != "=" or row.get("assay_type") != "B"):
                    raise ValueError("assay/endpoint/relation mismatch")
                if row.get("data_validity_comment") or row.get("potential_duplicate"):
                    rejects["source_quality_flag"] += 1
                    continue
                value = float(row["standard_value"])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("positive finite concentration required")
                smiles, identity, group = molecule(row["canonical_smiles"])
                r = dict(record_id=str(row["activity_id"]), entity_id=identity, smiles=smiles,
                         sequence=None, reference_sequence=None, target_id=source.target_id,
                         group_id=group, split=scaffold_split(group, seed), assay_id=source.assay_id,
                         endpoint=source.endpoint, value=value, units="nM", label_kind="experimental_measurement")
            else:
                raise ValueError("no data adapter")
            if r["split"] not in {"train", "validation", "test"}:
                rejects["source_quarantine_or_unknown_split"] += 1
                continue
            if not math.isfinite(r["value"]) or (source.kind == "binary" and r["value"] not in {0., 1.}):
                raise ValueError("invalid target")
            r.update(source_id=source.id, source_version=source.version, relation="=", target_sequence=None)
            records.append(r)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            rejects[str(error)] += 1
    if not records:
        raise ValueError("no admissible measured records; no synthetic fallback")
    return pd.DataFrame(records), dict(rejects), snapshot


def audit_and_repair(frame):
    """Keep published evaluation rows intact; remove conflicting training rows."""
    frame = frame.copy()
    original = frame["split"].value_counts().to_dict()
    train = frame["split"].eq("train")
    held = ~train
    identity_overlap = set(frame.loc[train, "entity_id"]) & set(frame.loc[held, "entity_id"])
    group_overlap = set(frame.loc[train, "group_id"]) & set(frame.loc[held, "group_id"])
    remove = train & (frame["entity_id"].isin(identity_overlap) | frame["group_id"].isin(group_overlap))
    quarantine = frame.loc[remove].assign(quarantine_reason="train_overlap_with_fixed_eval")
    frame = frame.loc[~remove].copy()
    keys = ["entity_id", "assay_id", "endpoint", "units", "relation"]
    # Conflicting replicate values are not averaged into an invented label.
    t = frame.loc[frame["split"].eq("train")]
    counts = t.groupby(keys, dropna=False)["value"].nunique()
    bad = set(counts[counts > 1].index)
    conflicts = frame.apply(lambda r: r["split"] == "train" and tuple(r[k] for k in keys) in bad, axis=1)
    quarantine = pd.concat([quarantine, frame.loc[conflicts].assign(quarantine_reason="conflicting_train_measurements")])
    frame = frame.loc[~conflicts].copy()
    before = len(frame)
    # Only redundant train records are collapsed; official eval rows stay intact.
    t = frame[frame["split"].eq("train")].drop_duplicates(keys+["value"])
    frame = pd.concat([t, frame[~frame["split"].eq("train")]], ignore_index=True)
    val, test = frame[frame["split"].eq("validation")], frame[frame["split"].eq("test")]
    report = dict(original_split_counts={str(k): int(v) for k,v in original.items()},
                  repaired_split_counts={str(k): int(v) for k,v in frame["split"].value_counts().items()},
                  train_identity_overlaps_removed=len(identity_overlap), train_group_overlaps_removed=len(group_overlap),
                  train_conflicting_identity_assay_groups=len(bad), redundant_train_rows_removed=before-len(frame),
                  quarantined_rows=len(quarantine), evaluation_rows_modified=False,
                  validation_test_identity_overlap=len(set(val.entity_id) & set(test.entity_id)),
                  validation_test_group_overlap=len(set(val.group_id) & set(test.group_id)),
                  scope="exact/RC identity and scaffold or biological-family audit; no universal homology/near-duplicate guarantee")
    return frame, quarantine, report


def assemble(lock_path, out, *, include_test=False, seed=11):
    recipe = read_json(lock_path)
    if recipe.get("schema") == "minimol_recipe_v1" and (recipe["seed"] != seed or recipe["include_test"] != include_test):
        raise ValueError("build flags differ from pinned recipe; create a new recipe")
    if recipe.get("schema") == "minimol_recipe_v1" and recipe.get("preprocessing") != preprocessing_pin():
        raise ValueError("preprocessing code differs from pinned recipe; review a new recipe version")
    source, payload, lock = load_lock(lock_path)
    out = cache_destination(out, "data/processed")
    frame, rejects, snapshot = normalize(source, payload, seed)
    frame, quarantine, audit = audit_and_repair(frame)
    if len(frame[frame.split.eq("train")]) < 2 or len(frame[frame.split.eq("validation")]) < 2:
        raise ValueError("insufficient training/validation after group audit")
    # No scaling, imputation, feature selection or label fitting during assembly.
    kept = frame if include_test else frame[~frame.split.eq("test")]
    out.mkdir(parents=True)
    files = {}
    for split, rows in kept.groupby("split", sort=True):
        path = out / f"{split}.parquet"
        rows.to_parquet(path, index=False)
        files[path.name] = sha256_file(path)
    if not quarantine.empty:
        quarantine.to_parquet(out / "quarantine.parquet", index=False)
        files["quarantine.parquet"] = sha256_file(out / "quarantine.parquet")
    write_json(out / "source.lock.json", lock)
    files["source.lock.json"] = sha256_file(out / "source.lock.json")
    write_json(out / "audit.json", audit | dict(rejected_rows=rejects))
    files["audit.json"] = sha256_file(out / "audit.json")
    manifest = dict(
        schema="minimol_assembly_v1", source=source.model_dump(), source_lock_identity=lock["identity"],
        source_payload_sha256=lock["sha256"], files=files, seed=seed,
        split_policy="source splits, train-only conflict quarantine" if source.adapter != "chembl" else "generated scaffold hash80/10/10; not official benchmark",
        test_materialized=include_test, test_used_for_training=False,
        ingestion_inspected_source_outcomes=True, baseline_scope="train/validation only unless explicit evaluation",
        label_kinds=sorted(frame.label_kind.unique().tolist()),
        endpoints=sorted(frame.endpoint.unique().tolist()), units=sorted(frame.units.unique().tolist()),
        split_counts={str(k): int(v) for k,v in kept["split"].value_counts().items()},
        official_test_status="source preserved, separate explicit materialization; no official leaderboard claim",
        binding_scope="single known target/assay, no novel-protein generalization" if source.adapter == "chembl" else None,
        source_truncated=bool(snapshot and snapshot.get("truncated")),
        builder_code_sha256=sha256_file(__file__),
        standardizer_sha256=sha256_file(WORKSPACE/"src/minimol/data/standardize.py"),
        environment=environment(),
        rights="local use under source terms; assembly does not grant redistribution or model-weight rights",
    )
    manifest["identity"] = digest(manifest)
    write_json(out / "manifest.json", manifest)
    return manifest


def load_assembly(path):
    root = Path(path).resolve()
    manifest = json.loads((root/"manifest.json").read_text())
    expected = manifest.pop("identity")
    if manifest.get("schema") != "minimol_assembly_v1" or digest(manifest) != expected:
        raise ValueError("assembly identity mismatch")
    manifest["identity"] = expected
    for name, h in manifest["files"].items():
        file = (root/name).resolve()
        if not file.is_relative_to(root) or sha256_file(file) != h:
            raise ValueError("assembly file changed or path escaped")
    return root, manifest
