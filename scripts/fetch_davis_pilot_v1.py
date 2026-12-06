#!/usr/bin/env python3
"""Fetch only bounded pinned plain Davis data and public canonical references."""

import argparse
import csv
import hashlib
import io
import json
import urllib.request

from minimol.hub.core import cache_destination, read_json, write_json
from minimol.tracking import sha256_file


def checked_bytes(url, size, sha):
    with urllib.request.urlopen(url, timeout=30) as response:
        body = response.read(size + 1)
    if len(body) != size or hashlib.sha256(body).hexdigest() != sha:
        raise ValueError("pinned source size/SHA changed;review a new version")
    return body


def fetch(config, out):
    p = read_json(config)
    if p.get("schema") != "minimol_davis_source_config_v1" or p["rights"] != "LOCAL_USE":
        raise ValueError("reviewed Davis source required")
    expected = {
        "ligands_iso.txt",
        "proteins.txt",
        "drug-target_interaction_affinities_Kd__Davis_et_al.2011v1.txt",
    }
    if {x["name"] for x in p["files"]} != expected or p[
        "revision"
    ] != "a546a8433a6822e958f36171c4356ad6f414d623":
        raise ValueError("exact reviewed data allowlist/revision required")
    out = cache_destination(out, "data/raw")
    out.mkdir(parents=True)
    pins = {}
    for item in p["files"]:
        if not 0 < item["bytes"] <= 400000:
            raise ValueError("source byte budget exceeded")
        url = f"https://raw.githubusercontent.com/hkmztrk/DeepDTA/{p['revision']}/data/davis/{item['name']}"
        body = checked_bytes(url, item["bytes"], item["sha256"])
        (out / item["name"]).write_bytes(body)
        pins[item["name"]] = dict(sha256=sha256_file(out / item["name"]), bytes=len(body), url=url)
    ref = p["uniprot"]
    if (
        not ref["url"].startswith("https://rest.uniprot.org/uniprotkb/search?")
        or not 0 < ref["bytes"] <= 100000
    ):
        raise ValueError("reviewed bounded UniProt endpoint required")
    body = checked_bytes(ref["url"], ref["bytes"], ref["sha256"])
    rows = [
        r
        for r in csv.DictReader(io.StringIO(body.decode()), delimiter="\t")
        if r["Gene Names (primary)"] in p["canonical_genes"]
    ]
    if sorted(r["Gene Names (primary)"] for r in rows) != sorted(p["canonical_genes"]):
        raise ValueError("unique six canonical references required")
    write_json(out / "canonical_references.json", rows)
    pins["canonical_references.json"] = dict(
        sha256=sha256_file(out / "canonical_references.json"),
        bytes=(out / "canonical_references.json").stat().st_size,
        url=ref["url"],
        original_response_sha256=ref["sha256"],
    )
    report = dict(
        schema="minimol_davis_source_v1",
        revision=p["revision"],
        config_sha256=sha256_file(config),
        files=pins,
        canonical_reference_release=ref["headers"],
        code_sha256=sha256_file(__file__),
        rights="LOCAL_USE",
        publication=False,
        author_code_or_weights_acquired=False,
        pickle_acquired=False,
    )
    write_json(out / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    print(json.dumps(fetch(args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
