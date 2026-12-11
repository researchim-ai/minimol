"""Prepare fresh cluster-blocked measured stability rows; no numeric TEST projection."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from minimol.agent_rna import sha
from minimol.carbon_lab import write
from minimol.megascale_data import grouped_roles, metadata, numeric_target

CONFIG = Path("configs/research/megascale_expansion_v1.json")
INPUT_COLUMNS = ["name", "aa_seq", "mut_type", "WT_name", "WT_cluster"]


def prepare():
    c = json.loads(CONFIG.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen MegaScale source/protocol changed")
    root = Path(c["out"])
    root.mkdir(parents=True, exist_ok=False)
    frame = pq.read_table(c["source"], columns=INPUT_COLUMNS)
    if frame.num_rows != c["expected_raw_rows"]:
        raise ValueError("publisher row count changed")
    references, rows, audit = metadata(frame.to_pylist(), min_variants=c["minimum_input_variants"])
    old = json.loads(Path(c["prior_split"]).read_text())
    prior = {key: v["target_seq"] for key, v in old["assays"].items()}
    if len(prior) != c["expected_prior_references"]:
        raise ValueError("prior reference cohort changed")
    split = grouped_roles(references, prior, c["edit_similarity_threshold"])
    for row in rows:
        row["role"] = split["roles"][row["reference_id"]]
    # Exact variant identities connect components too: under<=2mutations the edit
    # screen should already connect such short-domain references; assert, don't assume.
    exact = {}
    for row in rows:
        previous = exact.setdefault(row["sequence_sha256"], row["role"])
        if previous != row["role"]:
            raise ValueError("exact full variant crosses new roles")
    write(
        root / "split_lock.json",
        dict(
            **split,
            references=references,
            audit=audit,
            protocol_sha256=sha(CONFIG),
            numeric_targets_requested=False,
            prior_reference_count=len(prior),
            prior_contexts_quarantined=True,
            arrow_byte_label_isolation=False,
        ),
    )
    schema = pa.schema(
        [
            ("row_index", pa.int64()),
            ("source_name", pa.string()),
            ("reference_id", pa.string()),
            ("mutant", pa.string()),
            ("variant", pa.string()),
            ("mutation_count", pa.int64()),
            ("sequence_sha256", pa.string()),
            ("input_copies", pa.int64()),
            ("role", pa.string()),
        ]
    )
    for role in ["train", "validation", "test", "excluded_prior_context"]:
        selected = [r for r in rows if r["role"] == role]
        pq.write_table(
            pa.Table.from_pylist(selected, schema=schema), root / f"{role}_inputs.parquet"
        )
    # Persist all roles' membership before querying any numeric target column.
    admitted = [key for key, role in split["roles"].items() if role in {"train", "validation"}]
    numeric = pq.read_table(
        c["source"],
        columns=["WT_name", "mut_type", "aa_seq", "ddG_ML"],
        filters=[("WT_name", "in", admitted)],
    ).to_pylist()
    target = {}
    for row in numeric:
        target.setdefault(
            (row["WT_name"], row["mut_type"], row["aa_seq"]), numeric_target(row["ddG_ML"])
        )
    valid_counts = {}
    invalid_counts = {}
    prepared_schema = pa.schema(list(schema) + [("ddg_score", pa.float64())])
    for role in ["train", "validation"]:
        selected = []
        invalid = 0
        for row in rows:
            if row["role"] != role:
                continue
            value = target[(row["reference_id"], row["mutant"], row["variant"])]
            if value is None:
                invalid += 1
            else:
                selected.append(dict(**row, ddg_score=value))
        pq.write_table(
            pa.Table.from_pylist(selected, schema=prepared_schema), root / f"{role}.parquet"
        )
        valid_counts[role] = len(selected)
        invalid_counts[role] = invalid
    counts = {
        role: sum(row["role"] == role for row in rows) for role in set(split["roles"].values())
    }
    report = dict(
        schema="minimol_megascale_prepared_v1",
        raw_rows=frame.num_rows,
        consistent_references=len(references),
        fresh_components=len(split["fresh_components"]),
        input_rows=counts,
        finite_target_rows=valid_counts,
        invalid_target_rows=invalid_counts,
        reference_counts={
            role: sum(r == role for r in split["roles"].values())
            for role in set(split["roles"].values())
        },
        test_targets_requested=False,
        test_targets_saved=False,
        prior_reference_count=len(prior),
        prior_contexts_excluded=True,
        exact_variant_roles_disjoint=True,
        training_fits=0,
        target="Raw upstream ddG_ML, no sign/unit normalization; not silently interchangeable with absolute dG",
        protocol_sha256=sha(CONFIG),
        source_sha256=sha(c["source"]),
    )
    write(root / "prepared.json", report)
    write(
        root / "manifest.json", dict(files={p.name: sha(p) for p in root.iterdir() if p.is_file()})
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    prepare()
