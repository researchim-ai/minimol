#!/usr/bin/env python3
"""Bounded pinned download;retain only one reviewed measured GB1 assay."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

from minimol.hub.core import cache_destination, write_json
from minimol.tracking import sha256_file

REVISION = "1ea2aa10a328cc085b64328e790c54755fe32b10"
FILE = "DMS_substitutions/train-00004-of-00005.parquet"
URL = f"https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1/resolve/{REVISION}/{FILE}"
SIZE = 22805360
SHA = "aba5c14a7a9b2abdf90ced45ea5aa9140e5726237ef47825294d08e7b7bc2cef"
ASSAY = "SPG1_STRSG_Wu_2016"
REFERENCE_URL = "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/144fe22b07dfaeec2b366f2346203a9838a55b4c/reference_files/DMS_substitutions.csv"
REFERENCE_SHA = "a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308"


def fetch(out):
    out = cache_destination(out, "data/raw")
    with urllib.request.urlopen(REFERENCE_URL, timeout=30) as source:
        reference_bytes = source.read(208735)
    if (
        len(reference_bytes) != 208734
        or hashlib.sha256(reference_bytes).hexdigest() != REFERENCE_SHA
    ):
        raise ValueError("official reference size/SHA drift")
    references = [
        row
        for row in csv.DictReader(io.StringIO(reference_bytes.decode()))
        if row["DMS_id"] == ASSAY
    ]
    if len(references) != 1 or int(references[0]["DMS_total_number_mutants"]) != 149360:
        raise ValueError("official measured-mutant count mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gb1_source_", dir=out.parent) as temp:
        raw = Path(temp) / "source.parquet"
        size = 0
        digest = hashlib.sha256()
        with urllib.request.urlopen(URL, timeout=30) as source, raw.open("xb") as dest:
            while block := source.read(1024 * 1024):
                size += len(block)
                if size > SIZE:
                    raise ValueError("source exceeds pinned byte budget")
                digest.update(block)
                dest.write(block)
        if size != SIZE or digest.hexdigest() != SHA:
            raise ValueError("source size/SHA drift")
        table = pq.read_table(raw, filters=[("DMS_id", "=", ASSAY)])
        if table.num_rows != 149360 or set(table.column("DMS_id").to_pylist()) != {ASSAY}:
            raise ValueError("measured assay/count mismatch; review before fitting")
        out.mkdir()
        pq.write_table(table, out / "assay.parquet")
        write_json(out / "reference.json", references[0])
    report = dict(
        schema="minimol_gb1_source_v1",
        assay_id=ASSAY,
        revision=REVISION,
        source_url=URL,
        source_bytes=SIZE,
        source_sha256=SHA,
        reference_url=REFERENCE_URL,
        reference_sha256=REFERENCE_SHA,
        reference_record_sha256=sha256_file(out / "reference.json"),
        wild_type_in_mutant_table=False,
        rows=table.num_rows,
        retained_file="assay.parquet",
        retained_sha256=sha256_file(out / "assay.parquet"),
        code_sha256=sha256_file(__file__),
        mixed_assay_shard_retained=False,
        clinical_data=False,
        imputed_supplement2_used=False,
        rights="LOCAL_USE",
        review="LICENSES/ProteinGym_GB1_Review.md",
        publication=False,
    )
    write_json(out / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    print(json.dumps(fetch(args.out), indent=2))


if __name__ == "__main__":
    main()
