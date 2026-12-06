"""Pinned BigSolDB2.2 measured table and protocol metadata; no derived gamma labels."""

import argparse
import hashlib
import json

import requests

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.tracking import sha256_file

FILES = ["BigSolDBv2.2.csv", "BigSolDBv2.2_methods.csv", "BigSolDBv2.2_solid_forms.csv"]


def fetch(config_path, out):
    c = read_json(config_path)
    if c.get("schema") != "minimol_bigsol_source_config_v1" or c["record"] != 22648301 or c["files"] != FILES:
        raise ValueError("exact measured BigSolDB2.2 file allowlist required")
    metadata = WORKSPACE / c["metadata"]
    if sha256_file(metadata) != c["metadata_sha256"]:
        raise ValueError("reviewed Zenodo metadata changed")
    value = read_json(metadata)
    if value["id"] != 22648301 or value["metadata"]["license"]["id"] != "cc-by-4.0":
        raise ValueError("exact open CC-BY4 publisher record required")
    by_name = {r["key"]: r for r in value["files"]}
    if sum(by_name[n]["size"] for n in FILES) > 26_000_000:
        raise ValueError("source byte bound exceeded")
    out = cache_destination(out, "data/raw")
    out.mkdir(parents=True)
    completed = []
    for name in FILES:
        row = by_name[name]
        url = f"https://zenodo.org/api/records/22648301/files/{name}/content"
        if row["links"]["self"] != url or not row["checksum"].startswith("md5:"):
            raise ValueError("pinned publisher URL/checksum required")
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        size, digest = 0, hashlib.md5()
        path = out / (name + ".part")
        with path.open("xb") as handle:
            for block in response.iter_content(65536):
                size += len(block)
                if size > row["size"]:
                    raise ValueError("publisher size bound exceeded")
                digest.update(block)
                handle.write(block)
        if size != row["size"] or "md5:" + digest.hexdigest() != row["checksum"]:
            raise ValueError("publisher size/checksum mismatch")
        path.rename(out / name)
        completed.append(dict(file=name, size=size, md5=digest.hexdigest(), sha256=sha256_file(out / name), url=url))
    result = dict(schema="minimol_bigsol_source_v1", record=22648301, license="CC-BY-4.0",
                  metadata_sha256=c["metadata_sha256"], config=c, files=completed,
                  data_role="measured solubility table and publication/solid-form metadata",
                  derived_gamma_acquired=False, densities_acquired=False, author_code_or_weights_acquired=False,
                  target="reported mole fraction;not AqSolDB mol/L", automatic_training=False,
                  automatic_publication=False, code_sha256=sha256_file(__file__))
    write_json(out / "report.json", result)
    return result


def verify(run):
    root = (WORKSPACE / run).resolve()
    if not root.is_relative_to((WORKSPACE / "data/raw").resolve()):
        raise ValueError("raw source cache required")
    report = read_json(root / "report.json")
    if report.get("schema") != "minimol_bigsol_source_v1" or [r["file"] for r in report["files"]] != FILES:
        raise ValueError("pinned measured source required")
    for row in report["files"]:
        if sha256_file(root / row["file"]) != row["sha256"]:
            raise ValueError("source payload changed")
    return root, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "verify"])
    parser.add_argument("input")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    if args.command == "fetch" and not args.out:
        parser.error("fetch requires --out")
    result = fetch(args.input, args.out) if args.command == "fetch" else verify(args.input)[1]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
