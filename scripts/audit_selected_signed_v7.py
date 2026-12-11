"""Check every newly selected nonunit signed label against original reference CDS intervals."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prepare_gene_expansion_v4 import selected_rows

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def run():
    root = Path("artifacts/gene_basidio_v7")
    reference = Path("data/raw/basidio_signed_code_ref_v1")
    audit = json.loads((root / "signed_codes_reference_audit.json").read_text())
    if audit["status"] != "PASS_ORIGINAL_REFERENCE_NONZERO_CDS_MAPPING":
        raise ValueError("original reference audit required")
    intervals = defaultdict(list)
    with gzip.open(reference / "genomic.gff.gz", "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            c = line.rstrip().split("\t")
            if len(c) == 9 and c[2] == "CDS":
                intervals[(c[0].split(".")[0], 0 if c[6] == "+" else 1)].append(
                    (int(c[3]) - 1, int(c[4]))
                )
    indexed = {}
    for key, spans in intervals.items():
        spans.sort()
        indexed[key] = (
            np.array([a for a, _ in spans]),
            np.maximum.accumulate([b for _, b in spans]),
        )
    selection = json.loads((root / "data2/input_selection.json").read_text())
    checked, unique, mismatches = 0, set(), 0
    for source in selection["selected"]:
        file = pq.ParquetFile(source["path"])
        needs_scan = False
        for i in range(file.metadata.num_row_groups):
            group = file.metadata.row_group(i)
            for j in range(group.num_columns):
                c = group.column(j)
                if (
                    c.path_in_schema.startswith(("label+", "label-"))
                    and c.statistics
                    and c.statistics.has_min_max
                ):
                    needs_scan |= c.statistics.min < -1 or c.statistics.max > 1
        if not needs_scan:
            continue
        for _, row in selected_rows(source["path"], source["indices"]):
            raw = np.asarray([row["label+"], row["label-"]])
            for strand, positions in enumerate(np.abs(raw) > 1):
                values = np.flatnonzero(positions) + row["start"]
                if not len(values):
                    continue
                prefix = row["record_id"].split(".")[0]
                starts, ends = indexed[(prefix, strand)]
                indices = np.searchsorted(starts, values, side="right") - 1
                valid = (indices >= 0) & (ends[np.maximum(indices, 0)] > values)
                mismatches += int((~valid).sum())
                checked += len(values)
                unique |= {(prefix, strand, int(v)) for v in values}
    report = json.loads((root / "data2/report.json").read_text())
    expected = sum(
        int(v) for k, v in report["new_selected_raw_label_counts"].items() if abs(int(k)) > 1
    )
    if checked != expected or mismatches:
        raise ValueError("not every selected nonunit label verified against original CDS")
    write(
        root / "selected_signed_codes_audit.json",
        dict(
            status="PASS_ALL_NEW_SELECTED_NONUNIT_LABELS_INSIDE_REFERENCE_CDS",
            checked_occurrences=checked,
            unique_strand_positions=len(unique),
            mismatched_positions=mismatches,
            prepared_data_report_sha256=sha(root / "data2/report.json"),
            original_reference_audit_sha256=sha(root / "signed_codes_reference_audit.json"),
            runner_sha256=sha(__file__),
            scope="All selected±2positions checked; not a full reference audit for every expanded TRAIN label",
        ),
    )


if __name__ == "__main__":
    run()
