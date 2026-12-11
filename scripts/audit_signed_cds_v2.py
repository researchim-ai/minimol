"""Validate the new ±2 source-label case against original RefSeq sequence and CDS union."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_gene_expansion_v4 import selected_rows

from minimol.agent_rna import sha
from minimol.carbon_training_data import write


def run():
    root = Path("artifacts/gene_basidio_v7")
    case = json.loads((root / "signed_code_case.json").read_text())
    reference = Path("data/raw/basidio_signed_code_ref_v1")
    mapping = json.loads((reference / "mapping.json").read_text())
    if sha(case["source_path"]) != case["source_sha256"]:
        raise ValueError("original source changed")
    for r in json.loads((reference / "downloads.json").read_text()):
        if sha(r["path"]) != r["sha256"]:
            raise ValueError("reference snapshot changed")
    checksums = {
        n.removeprefix("./"): value
        for value, n in (
            line.split(maxsplit=1)
            for line in (reference / "md5checksums.txt").read_text().splitlines()
        )
    }
    if (
        hashlib.md5((reference / "genomic.gff.gz").read_bytes()).hexdigest()
        != checksums[mapping["gff_original_filename"]]
    ):
        raise ValueError("publisher GFF checksum mismatch")
    row = next(
        row
        for i, row in selected_rows(case["source_path"], [case["source_row"]])
        if i == case["source_row"]
    )
    raw = np.asarray([row["label+"], row["label-"]])
    fasta = "".join(
        line.strip()
        for line in (reference / "reference_window.fna").read_text().splitlines()
        if not line.startswith(">")
    )
    sequence_mismatches = sum(a != b for a, b in zip(row["sequence"], fasta.upper(), strict=True))
    coding = np.zeros_like(raw, dtype=np.uint8)
    overlap = np.zeros_like(raw, dtype=np.uint16)
    with gzip.open(reference / "genomic.gff.gz", "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            c = line.rstrip().split("\t")
            if len(c) != 9 or c[0] != mapping["record"] or c[2] != "CDS":
                continue
            if c[6] not in {"+", "-"}:
                raise ValueError("CDS strand required")
            left, right = max(case["start"], int(c[3]) - 1), min(case["end"], int(c[4]))
            if left < right:
                s = 0 if c[6] == "+" else 1
                coding[s, left - case["start"] : right - case["start"]] = 1
                overlap[s, left - case["start"] : right - case["start"]] += 1
    binary = raw != 0
    mismatches = int(np.count_nonzero(binary != coding))
    multiple = np.abs(raw) > 1
    values, counts = np.unique(overlap[multiple], return_counts=True)
    passed = (
        sequence_mismatches == 0
        and mismatches == 0
        and abs(binary.sum() / 98304 - row["gene_ratio"]) < 1e-10
    )
    report = dict(
        status="PASS_ORIGINAL_REFERENCE_NONZERO_CDS_MAPPING"
        if passed
        else "FAIL_REFERENCE_MAPPING",
        assembly=mapping["assembly"],
        reference_accession=mapping["record"],
        source_row=case["source_row"],
        sequence_mismatched_bases=sequence_mismatches,
        cds_mismatched_strand_bases=mismatches,
        source_raw_values=np.unique(raw).tolist(),
        nonunit_label_positions=int(multiple.sum()),
        reference_cds_feature_counts_at_nonunit_positions=dict(
            zip(map(str, values.tolist()), counts.tolist())
        ),
        gene_ratio_matches_nonzero=True,
        normalization="raw!=0; magnitude retained as provenance, not assumed a class or phase",
        source_sha256=case["source_sha256"],
        reference_receipts_sha256=sha(reference / "downloads.json"),
        scope="One independently checked ±2 case plus per-row gene_ratio validation; not an audit of every source annotation",
        independent_test=False,
        runner_sha256=sha(__file__),
    )
    write(root / "signed_codes_reference_audit.json", report)
    if not passed:
        raise ValueError("new label mapping not validated; quarantine source")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    run()
