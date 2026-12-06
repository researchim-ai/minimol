"""Bounded Zenodo metadata audit for future solubility research; no data-file downloads."""

import argparse
import json

import requests

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file

RECORDS = [15094979, 22648301, 5970538]


def audit(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_solubility_source_candidates_v1" or c["records"] != RECORDS:
        raise ValueError("explicit bounded candidate metadata list required")
    out = cache_destination(out, "artifacts")
    out.mkdir(parents=True)
    results = []
    for record in RECORDS:
        url = f"https://zenodo.org/api/records/{record}"
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        size, chunks = 0, []
        for chunk in response.iter_content(65536):
            size += len(chunk)
            if size > 1_000_000:
                raise ValueError("metadata byte bound exceeded")
            chunks.append(chunk)
        payload = b''.join(chunks)
        path = out / f"{record}.json"
        path.write_bytes(payload)
        value = json.loads(payload)
        if int(value["id"]) != record:
            raise ValueError("Zenodo record mismatch")
        meta = value["metadata"]
        license = meta.get("license", {})
        files = [dict(key=f["key"], size=f["size"], declared_checksum=f["checksum"])
                 for f in value.get("files", [])]
        results.append(dict(record=record, url=f"https://zenodo.org/records/{record}", title=meta["title"],
            publication_date=meta["publication_date"], future_relative_to_environment=meta["publication_date"] > c["audit_cutoff_date"],
            license=license, files=files, metadata_sha256=sha256_file(path),
            data_files_downloaded=False, data_file_checksums_verified=False,
            status="METADATA_ONLY_ENDPOINT_AND_OVERLAP_REVIEW_REQUIRED",
            training_allowed_by_this_audit=False,
            contract="condition-dependent solvent/temperature/phase/units must match;not automatically AqSolDB labels"))
    result = dict(schema="minimol_candidate_source_audit_v1", sources=results,
        status="METADATA_ACQUIRED_NO_LABELS_OR_FITS", data_files_downloaded=False,
        independent_validation_established=False, source_terms_not_blanket_clearance=True,
        automatic_training=False, automatic_publication=False, code_sha256=sha256_file(__file__), config=c)
    write_json(out / "report.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
