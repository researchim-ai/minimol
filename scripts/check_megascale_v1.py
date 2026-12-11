"""Independent new-cohort reconstruction/overlap/target audit; TEST input columns only."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from minimol.agent_rna import sha
from minimol.carbon_lab import write


def run():
    config = Path("configs/research/megascale_expansion_v1.json")
    c = json.loads(config.read_text())
    for path, digest in c["pins"].items():
        if sha(path) != digest:
            raise ValueError("frozen expansion inputs/source changed")
    root = Path(c["out"])
    manifest = json.loads((root / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if Path(name).name != name or (root / name).is_symlink() or sha(root / name) != digest:
            raise ValueError("prepared expansion payload changed")
    report = json.loads((root / "prepared.json").read_text())
    lock = json.loads((root / "split_lock.json").read_text())
    if report["protocol_sha256"] != sha(config) or lock["protocol_sha256"] != sha(config):
        raise ValueError("frozen expansion protocol changed")
    old = json.loads(Path(c["prior_split"]).read_text())["assays"]
    refs = lock["references"]
    roles = lock["roles"]
    from minimol.megascale_data import distance_backend

    similarity, backend = distance_backend()
    publisher_clusters = {}
    for name, value in refs.items():
        publisher_clusters.setdefault(value["cluster"], set()).add(roles[name])
    if any(len(v) != 1 for v in publisher_clusters.values()):
        raise ValueError("publisher cluster crosses roles")
    cross_pairs = 0
    old_pairs = 0
    ids = sorted(refs)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if roles[a] != roles[b]:
                cross_pairs += 1
                if similarity(refs[a]["reference"], refs[b]["reference"]) >= 0.5:
                    raise ValueError("similar references cross roles")
        if roles[a] != "excluded_prior_context":
            for value in old.values():
                old_pairs += 1
                if similarity(refs[a]["reference"], value["target_seq"]) >= 0.5:
                    raise ValueError("fresh reference overlaps used context")
    all_seen = {}
    tables = {}
    counts = {}
    for role in ["train", "validation", "test", "excluded_prior_context"]:
        file = root / f"{role}_inputs.parquet"
        table = pq.read_table(file)
        if any(name in table.column_names for name in ["ddG_ML", "dG_ML", "ddg_score", "deltaG"]):
            raise ValueError("numeric target in input-only output")
        rows = table.to_pylist()
        tables[role] = rows
        counts[role] = len(rows)
        duplicate_keys = set()
        for row in rows:
            name = row["reference_id"]
            if roles[name] != role:
                raise ValueError("row outside frozen reference role")
            sequence = list(refs[name]["reference"])
            positions = set()
            for token in row["mutant"].split(":"):
                match = re.fullmatch(r"([A-Z])([1-9][0-9]*)([A-Z])", token)
                if not match:
                    raise ValueError("invalid canonical substitution")
                a, pos, b = match.groups()
                pos = int(pos) - 1
                if sequence[pos] != a or pos in positions:
                    raise ValueError("reference mutation mismatch")
                positions.add(pos)
                sequence[pos] = b
            variant = "".join(sequence)
            if (
                variant != row["variant"]
                or hashlib.sha256(variant.encode()).hexdigest() != row["sequence_sha256"]
                or len(positions) != row["mutation_count"]
            ):
                raise ValueError("independent exact variant reconstruction mismatch")
            key = (name, variant)
            if key in duplicate_keys:
                raise ValueError("duplicate prepared variant")
            duplicate_keys.add(key)
            previous = all_seen.setdefault(variant, role)
            if previous != role:
                raise ValueError("exact variant crosses roles")
    if counts != report["input_rows"]:
        raise ValueError("prepared role counts differ")
    # Independent finite numeric replay limited to fresh TRAIN/validation names.
    admitted = [k for k, v in roles.items() if v in {"train", "validation"}]
    numeric = pq.read_table(
        c["source"],
        columns=["WT_name", "mut_type", "aa_seq", "ddG_ML"],
        filters=[("WT_name", "in", admitted)],
    ).to_pylist()
    raw = {}
    for row in numeric:
        key = (row["WT_name"], row["mut_type"], row["aa_seq"])
        if key not in raw:
            try:
                value = float(row["ddG_ML"])
                raw[key] = value if np.isfinite(value) else None
            except (TypeError, ValueError):
                raw[key] = None
    numeric_rows = 0
    for role in ["train", "validation"]:
        rows = pq.read_table(root / f"{role}.parquet").to_pylist()
        expected = {
            r["row_index"]
            for r in tables[role]
            if raw[(r["reference_id"], r["mutant"], r["variant"])] is not None
        }
        if {r["row_index"] for r in rows} != expected or len(rows) != len(expected):
            raise ValueError("finite target cohort differs")
        for row in rows:
            if row["ddg_score"] != raw[(row["reference_id"], row["mutant"], row["variant"])]:
                raise ValueError("raw ddG value differs")
        numeric_rows += len(rows)
    if (root / "test.parquet").exists():
        raise ValueError("TEST numeric output must remain absent")
    out = root.parent / "verification.json"
    write(
        out,
        dict(
            status="PASS",
            input_rows_checked=sum(counts.values()),
            numeric_rows_checked=numeric_rows,
            fresh_references=sum(v != "excluded_prior_context" for v in roles.values()),
            prior_reference_pairs_checked=old_pairs,
            cross_role_reference_pairs_checked=cross_pairs,
            distance_backend=backend,
            test_numeric_projection_requested=False,
            test_targets_saved=False,
            training_fits=0,
            checker_sha256=sha(__file__),
            prepared_manifest_sha256=sha(root / "manifest.json"),
        ),
    )
    print(
        json.dumps(
            dict(
                status="PASS",
                input_rows=sum(counts.values()),
                numeric_rows=numeric_rows,
                fresh_references=sum(v != "excluded_prior_context" for v in roles.values()),
            )
        )
    )


if __name__ == "__main__":
    run()
