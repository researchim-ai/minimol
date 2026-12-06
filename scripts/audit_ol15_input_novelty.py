#!/usr/bin/env python3
"""Bounded fetch of OL15 inputs only; compare with every raw Gosai split without labels."""

import csv
import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from minimol.data.oligo_input_audit import audit_inputs, parse_fasta, sequence_hashes
from minimol.data.range_zip import RangeZipReader
from minimol.tracking import sha256_file
from minimol.training.decision_workflow import atomic_json

RAW = Path("data/raw/ol15_input_audit_v1")
OUT = Path("artifacts/reg_ol15_input_novelty_v1")
URL = "https://zenodo.org/records/10698014/files/DATA-MPRA_Datasets.zip?download=1"
MEMBERS = {
    "attributes.tsv": "MPRA_Datasets/Training/OL15.attributes.mod",
    "reference.fasta.gz": "MPRA_Datasets/Fastas/OL15_reference.fasta.gz",
}


def main():
    if RAW.exists() or OUT.exists():
        raise ValueError("preserve prior source audit; no silent overwrite")
    reader = RangeZipReader(URL, 7937158630, max_transfer=8 * 1024**2)
    payloads = {}
    with zipfile.ZipFile(reader) as archive:
        for local, name in MEMBERS.items():
            info = archive.getinfo(name)
            if info.file_size > 16 * 1024**2 or info.compress_size > 4 * 1024**2:
                raise ValueError("unexpectedly large input metadata; refuse bulk fetch")
            with archive.open(info) as source:
                payloads[local] = source.read(16 * 1024**2 + 1)
            if len(payloads[local]) != info.file_size:
                raise ValueError("incomplete archive member")
    with gzip.GzipFile(fileobj=io.BytesIO(payloads["reference.fasta.gz"])) as stream:
        fasta = stream.read(64 * 1024**2 + 1)
    if len(fasta) > 64 * 1024**2:
        raise ValueError("FASTA expansion cap exceeded")
    rows = list(
        csv.DictReader(io.StringIO(payloads["attributes.tsv"].decode("utf-8")), delimiter="\t")
    )
    if not rows or "ID" not in rows[0] or "project" not in rows[0]:
        raise ValueError("unexpected attributes schema")
    sequences = parse_fasta(fasta.decode("utf-8"))
    RAW.mkdir(parents=True)
    for name, payload in payloads.items():
        (RAW / name).write_bytes(payload)
    atomic_json(
        RAW / "provenance.json",
        {
            "source": URL,
            "members": MEMBERS,
            "license": "CC-BY-NC-4.0",
            "attribution": "Gosai, Castro et al., Zenodo10698014",
            "network_bytes": reader.transferred,
            "member_crc_verified": True,
            "whole_archive_checksum_verified": False,
            "hashes": {name: sha256_file(RAW / name) for name in payloads},
            "measurement_tables_downloaded": False,
        },
    )
    known, known_ids = {}, set()
    source_hashes = {}
    for split in ["train", "validation", "test"]:
        known[split] = set()
        for path in sorted(Path("data/raw/malinois/data").glob(split + "-*.parquet")):
            # Only public identifiers/DNA are read; no activity or uncertainty.
            frame = pq.read_table(path, columns=["id", "sequence"], use_threads=False).to_pydict()
            for name, dna in zip(frame["id"], frame["sequence"], strict=True):
                known_ids.add(name)
                known[split].add(sequence_hashes(dna)[0])
            source_hashes[str(path)] = sha256_file(path)
    approved_path = Path("data/processed/malinois_full_author_v1/train/sequence_hash.npy")
    approved = set(np.load(approved_path, allow_pickle=False).tolist())
    report = audit_inputs(rows, sequences, known, approved, known_ids)
    OUT.mkdir(parents=True)
    novel = report.pop("novel_candidates")
    (OUT / "novel_candidate_ids.jsonl").write_text("".join(json.dumps(row) + "\n" for row in novel))
    report.update(
        status="INPUT_ONLY_EXACT_RC_AUDIT",
        source=URL,
        license="CC-BY-NC-4.0",
        network_bytes=reader.transferred,
        source_hashes=source_hashes,
        approved_train_sha256=sha256_file(approved_path),
        metadata_provenance_sha256=sha256_file(RAW / "provenance.json"),
        test_input_sequences_read_for_audit=True,
        test_activity_labels_read=False,
        measurement_tables_downloaded=False,
        training_data_changed=False,
        pending=[
            "parent/design/near-overlap audit",
            "control/assay/layout eligibility",
            "real measured-label QC",
            "separate expanded-data protocol; original reproduction excludes extra IDs",
        ],
    )
    atomic_json(OUT / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
