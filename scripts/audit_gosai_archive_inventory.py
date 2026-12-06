#!/usr/bin/env python3
"""Read public ZIP metadata and two small protocol READMEs, never activity tables."""

import argparse
import hashlib
import zipfile
from pathlib import Path, PurePosixPath

from minimol.data.range_zip import RangeZipReader
from minimol.training.decision_workflow import atomic_json

URL = "https://zenodo.org/records/10698014/files/DATA-MPRA_Datasets.zip?download=1"
SIZE = 7937158630
READMES = ["MPRA_Datasets/Training/Readme", "MPRA_Datasets/Validation/Readme"]


def inspect(reader):
    members, readmes = [], {}
    with zipfile.ZipFile(reader) as archive:
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in item.filename:
                raise ValueError("unsafe archive member name")
            members.append(
                {
                    "name": item.filename,
                    "bytes": item.file_size,
                    "compressed_bytes": item.compress_size,
                    "crc32": f"{item.CRC:08x}",
                }
            )
        for name in READMES:
            item = archive.getinfo(name)
            if item.file_size > 65536 or item.compress_size > 65536:
                raise ValueError("unexpectedly large README; do not fetch measurements")
            with archive.open(item) as source:
                payload = source.read(65537)
            if len(payload) != item.file_size:
                raise ValueError("README byte length mismatch")
            readmes[name] = {
                "text": payload.decode("utf-8"),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "crc32_verified": True,
            }
    return members, readmes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="artifacts/reg_gosai_archive_inventory_v1")
    args = parser.parse_args()
    root = Path(args.out)
    if root.exists():
        raise ValueError("preserve previous source audit")
    reader = RangeZipReader(URL, SIZE)
    members, readmes = inspect(reader)
    root.mkdir(parents=True)
    atomic_json(root / "members.json", {"source": URL, "members": members})
    atomic_json(root / "readmes.json", {"source": URL, "readmes": readmes})
    atomic_json(
        root / "report.json",
        {
            "status": "METADATA_AND_PROTOCOL_ONLY",
            "source": URL,
            "record": "https://zenodo.org/records/10698014",
            "source_archive_bytes": SIZE,
            "declared_md5": "43eb46c3a63cb826470217f99523f9f9",
            "whole_archive_checksum_verified": False,
            "bytes_transferred": reader.transferred,
            "transfer_cap_bytes": reader.max_transfer,
            "requests": reader.requests,
            "license": "CC-BY-NC-4.0",
            "attribution": "Gosai, Castro et al., Machine-guided design of cell-type-targeting cis-regulatory elements, Zenodo10698014",
            "member_count": len(members),
            "archive_members_read": READMES,
            "measurement_tables_downloaded": False,
            "training_ready": False,
            "training_data_changed": False,
            "remaining_gates": [
                "assay/vector and measured-label reconstruction",
                "design/parent/exact/near-RC novelty",
                "new source split/protocol approval before importing any author-validation measurements into training",
            ],
            "note": "Author archive folder Validation remains withheld; inventory is not permission to train on its measurement tables",
        },
    )
    print(
        f"Inspected {len(members)}members; downloaded {reader.transferred}bytes of {SIZE}. No activity table fetched."
    )


if __name__ == "__main__":
    main()
